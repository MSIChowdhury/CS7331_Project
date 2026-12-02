// Y1 (STATUS 2026-12-02): packed INT8 implicit-GEMM convolution, the INT8 twin of nvfp4_implicit.cu.
// Same tiles (BM=128, BN=64, k64 per step, 3 stages, 256 threads), same im2col loads straight into shared memory and
// same quantize-on-store epilogue; only the number format differs. Activations: INT8 NHWC, one byte per channel,
// one per-tensor scale. Weights: INT8 rows [cout, kh*kw*c] in (kh, kw, c) order, one scale per output channel.
// mma.sync m16n8k32 s8 (two per k64 step), INT32 accumulate; epilogue y = acc * a_in * w_scale[col] + bias, ReLU,
// then either FP32 NCHW (chain output) or round-to-nearest-even INT8 at the next conv's scale. This is the function
// of the X2b fake-quant student and of int8_best's TensorRT engine (trt_chain.py).
#include <cuda_runtime.h>
#include <cstdint>

// round(v * (1/scale)) with the reciprocal rounded to FP32 first: PyTorch's tensor / scalar (the X2b reference)
__device__ __forceinline__ int8_t q8(float v, float scale) { return (int8_t)max(-127, min(127, __float2int_rn(v * __frcp_rn(scale)))); }

// FP32 NCHW -> INT8 NHWC pixel rows [n*h*w, c] (first convolution of a chain).
__global__ void quantize_nchw_i8(const float* x, int n, int c, int hw, float scale, int8_t* out) {
  long pix = (long)blockIdx.x * blockDim.x + threadIdx.x;
  int cb = blockIdx.y;  // 16 channels per thread
  if (pix >= (long)n * hw) return;
  long img = pix / hw, at = pix % hw;
  const float* base = x + (img * c + 16 * cb) * hw + at;
  alignas(16) int8_t v[16];
  for (int j = 0; j < 16; ++j) v[j] = q8(base[(long)j * hw], scale);
  *reinterpret_cast<int4*>(out + pix * c + 16 * cb) = *reinterpret_cast<int4*>(v);
}

struct ConvP8 {
  int n, h, w, c, hout, wout, kh, kw, sh, sw, ph, pw, dh, dw, cout, m;
  float a_in, out_scale;  // input activation scale; next conv's scale (0 = no packed output)
  int relu;
};

constexpr int BM = 128, BN = 64, STAGES = 3, THREADS = 256, ROW = 64;  // ROW: bytes per k64 row

__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void wait_groups() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void mma_s8(int* d, const unsigned* a, const unsigned* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// 16-byte chunk h (0..3) of a 64-byte row, XOR-swizzled so the 8 rows a warp reads hit distinct banks.
__device__ __forceinline__ int slot(int row, int h) { return row * ROW + ((h ^ ((row >> 1) & 3)) << 4); }

struct Smem {
  int8_t a[STAGES][BM * ROW];
  int8_t b[STAGES][BN * ROW];
};

__global__ void __launch_bounds__(THREADS) implicit_conv_i8(
    const int8_t* __restrict__ act, const int8_t* __restrict__ wq, const float* __restrict__ wscale,
    const float* __restrict__ bias, ConvP8 p, float* out_nchw, int8_t* out_q) {
  __shared__ __align__(128) Smem s;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, q = lane & 3;
  const int chunks = p.c / 64, steps = p.kh * p.kw * chunks, K = p.kh * p.kw * p.c;
  const int hw_out = p.hout * p.wout;
  const int ar = t >> 1, ah = t & 1, gm = blockIdx.x * BM + ar;  // two threads per A row, 32 bytes each
  int img = 0, iy0 = 0, ix0 = 0;
  const bool row_ok = gm < p.m;
  if (row_ok) {
    img = gm / hw_out; int rem = gm % hw_out;
    iy0 = (rem / p.wout) * p.sh - p.ph; ix0 = (rem % p.wout) * p.sw - p.pw;
  }
  const int bc = (t & 127) >> 1, bh = t & 1, gn_load = blockIdx.y * BN + bc;

  auto load = [&](int stage, int step) {
    int tap = step / chunks, cc = step % chunks, dy = tap / p.kw, dx = tap % p.kw;
    int iy = iy0 + dy * p.dh, ix = ix0 + dx * p.dw;
    bool ok = row_ok && iy >= 0 && iy < p.h && ix >= 0 && ix < p.w;
    long pix = ok ? ((long)img * p.h + iy) * p.w + ix : 0;
    const int8_t* src = act + pix * p.c + cc * 64 + ah * 32;
    cp16(&s.a[stage][slot(ar, 2 * ah)], src, ok);
    cp16(&s.a[stage][slot(ar, 2 * ah + 1)], src + 16, ok);
    if (t < 128) {
      const int8_t* w = wq + (long)gn_load * K + (long)tap * p.c + cc * 64 + bh * 32;
      cp16(&s.b[stage][slot(bc, 2 * bh)], w, true);
      cp16(&s.b[stage][slot(bc, 2 * bh + 1)], w + 16, true);
    }
  };

  int acc[2][4][4] = {};
  const int wm = warp & 3, wn = warp >> 2;
  for (int st = 0; st < STAGES - 1; ++st) { if (st < steps) load(st, st); commit(); }
  for (int step = 0; step < steps; ++step) {
    wait_groups<STAGES - 2>();
    __syncthreads();
    int next = step + STAGES - 1;
    if (next < steps) load(next % STAGES, next);
    commit();
    const int st = step % STAGES;
    const int8_t* A = s.a[st];
    const int8_t* B = s.b[st];
    for (int k = 0; k < 2; ++k) {  // two k32 halves of the k64 step: chunks 2k, 2k+1
      unsigned af[2][4], bf[4][2];
      for (int mt = 0; mt < 2; ++mt) {
        int r0 = wm * 32 + mt * 16 + g, r1 = r0 + 8;
        af[mt][0] = *reinterpret_cast<const unsigned*>(A + slot(r0, 2 * k) + q * 4);
        af[mt][1] = *reinterpret_cast<const unsigned*>(A + slot(r1, 2 * k) + q * 4);
        af[mt][2] = *reinterpret_cast<const unsigned*>(A + slot(r0, 2 * k + 1) + q * 4);
        af[mt][3] = *reinterpret_cast<const unsigned*>(A + slot(r1, 2 * k + 1) + q * 4);
      }
      for (int nt = 0; nt < 4; ++nt) {
        int col = wn * 32 + nt * 8 + g;
        bf[nt][0] = *reinterpret_cast<const unsigned*>(B + slot(col, 2 * k) + q * 4);
        bf[nt][1] = *reinterpret_cast<const unsigned*>(B + slot(col, 2 * k + 1) + q * 4);
      }
      for (int mt = 0; mt < 2; ++mt)
        for (int nt = 0; nt < 4; ++nt) mma_s8(acc[mt][nt], af[mt], bf[nt]);
    }
  }
  wait_groups<0>();

  // Epilogue. acc[mt][nt]: {0,1} row g, cols 2q, 2q+1; {2,3} row g+8.
  for (int mt = 0; mt < 2; ++mt) {
    for (int half = 0; half < 2; ++half) {
      int row = blockIdx.x * BM + wm * 32 + mt * 16 + g + 8 * half;
      if (row >= p.m) continue;
      int im = row / hw_out, rem = row % hw_out;
      for (int nt = 0; nt < 4; ++nt) {
        int col = blockIdx.y * BN + wn * 32 + nt * 8 + 2 * q;
        float v[2];
        for (int e = 0; e < 2; ++e) {
          float x = float(acc[mt][nt][2 * half + e]) * (p.a_in * wscale[col + e]);
          if (bias) x += bias[col + e];
          v[e] = p.relu ? fmaxf(x, 0.f) : x;
        }
        if (out_nchw)
          for (int e = 0; e < 2; ++e) out_nchw[((long)im * p.cout + col + e) * hw_out + rem] = v[e];
        if (out_q) {
          char2 pair = make_char2(q8(v[0], p.out_scale), q8(v[1], p.out_scale));
          *reinterpret_cast<char2*>(out_q + (long)row * p.cout + col) = pair;
        }
      }
    }
  }
}

int bmq_quantize_nchw_i8(const float* x, int n, int c, int hw, float scale, int8_t* out, cudaStream_t st) {
  quantize_nchw_i8<<<dim3((unsigned)(((long)n * hw + 127) / 128), c / 16), 128, 0, st>>>(x, n, c, hw, scale, out);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int bmq_implicit_conv_i8(const int8_t* act, const int8_t* wq, const float* wscale, const float* bias, ConvP8 p,
                         float* out_nchw, int8_t* out_q, cudaStream_t st) {
  dim3 grid((p.m + BM - 1) / BM, p.cout / BN);
  implicit_conv_i8<<<grid, THREADS, 0, st>>>(act, wq, wscale, bias, p, out_nchw, out_q);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
