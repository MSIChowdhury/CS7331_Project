// A6 (STATUS 2026-12-04): the packed INT8 twin (src/pipeline/native/int8_implicit.cu) with the tile and pipeline depth
// as template parameters. Same im2col loads, swizzle, mma.sync m16n8k32 s8 and quantize-on-store epilogue. 8 warps,
// 4 along M x 2 along N; each warp owns MT m16 tiles x NT n8 tiles, so BM = 64*MT and BN = 16*NT. MT=2, NT=4, S=3 is
// the original kernel. Dynamic shared memory, STAGES*(BM+BN)*64 bytes.
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ int8_t q8(float v, float scale) { return (int8_t)max(-127, min(127, __float2int_rn(v * __frcp_rn(scale)))); }

struct ConvP8 {
  int n, h, w, c, hout, wout, kh, kw, sh, sw, ph, pw, dh, dw, cout, m;
  float a_in, out_scale;
  int relu;
};

constexpr int THREADS = 256, ROW = 64;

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

__device__ __forceinline__ int slot(int row, int h) { return row * ROW + ((h ^ ((row >> 1) & 3)) << 4); }

template <int MT, int NT, int STAGES>
__global__ void __launch_bounds__(THREADS) conv_t(
    const int8_t* __restrict__ act, const int8_t* __restrict__ wq, const float* __restrict__ wscale,
    const float* __restrict__ bias, ConvP8 p, float* out_nchw, int8_t* out_q) {
  constexpr int BM = 64 * MT, BN = 16 * NT, NA = BM * 4 / THREADS, NB = BN * 4 / THREADS;
  extern __shared__ __align__(128) int8_t smem[];
  int8_t* sa = smem;                       // [STAGES][BM*ROW]
  int8_t* sb = smem + STAGES * BM * ROW;   // [STAGES][BN*ROW]
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, q = lane & 3;
  const int chunks = p.c / 64, steps = p.kh * p.kw * chunks, K = p.kh * p.kw * p.c;
  const int hw_out = p.hout * p.wout;
  int a_img[NA], a_iy[NA], a_ix[NA];
  bool a_ok[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) {
    int gm = blockIdx.x * BM + ((t + THREADS * i) >> 2);
    a_ok[i] = gm < p.m; a_img[i] = 0; a_iy[i] = 0; a_ix[i] = 0;
    if (a_ok[i]) {
      a_img[i] = gm / hw_out; int rem = gm % hw_out;
      a_iy[i] = (rem / p.wout) * p.sh - p.ph; a_ix[i] = (rem % p.wout) * p.sw - p.pw;
    }
  }

  auto load = [&](int stage, int step) {
    int tap = step / chunks, cc = step % chunks, dy = tap / p.kw, dx = tap % p.kw;
#pragma unroll
    for (int i = 0; i < NA; ++i) {
      int cidx = t + THREADS * i, r = cidx >> 2, hh = cidx & 3;
      int iy = a_iy[i] + dy * p.dh, ix = a_ix[i] + dx * p.dw;
      bool ok = a_ok[i] && iy >= 0 && iy < p.h && ix >= 0 && ix < p.w;
      long pix = ok ? ((long)a_img[i] * p.h + iy) * p.w + ix : 0;
      cp16(sa + stage * BM * ROW + slot(r, hh), act + pix * p.c + cc * 64 + hh * 16, ok);
    }
#pragma unroll
    for (int i = 0; i < NB; ++i) {
      int cidx = t + THREADS * i, r = cidx >> 2, hh = cidx & 3;
      const int8_t* w = wq + (long)(blockIdx.y * BN + r) * K + (long)tap * p.c + cc * 64 + hh * 16;
      cp16(sb + stage * BN * ROW + slot(r, hh), w, true);
    }
  };

  int acc[MT][NT][4] = {};
  const int wm = warp & 3, wn = warp >> 2;
  for (int st = 0; st < STAGES - 1; ++st) { if (st < steps) load(st, st); commit(); }
  for (int step = 0; step < steps; ++step) {
    wait_groups<STAGES - 2>();
    __syncthreads();
    int next = step + STAGES - 1;
    if (next < steps) load(next % STAGES, next);
    commit();
    const int st = step % STAGES;
    const int8_t* A = sa + st * BM * ROW;
    const int8_t* B = sb + st * BN * ROW;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      unsigned af[MT][4], bf[NT][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        int r0 = wm * MT * 16 + mt * 16 + g, r1 = r0 + 8;
        af[mt][0] = *reinterpret_cast<const unsigned*>(A + slot(r0, 2 * k) + q * 4);
        af[mt][1] = *reinterpret_cast<const unsigned*>(A + slot(r1, 2 * k) + q * 4);
        af[mt][2] = *reinterpret_cast<const unsigned*>(A + slot(r0, 2 * k + 1) + q * 4);
        af[mt][3] = *reinterpret_cast<const unsigned*>(A + slot(r1, 2 * k + 1) + q * 4);
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        int col = wn * NT * 8 + nt * 8 + g;
        bf[nt][0] = *reinterpret_cast<const unsigned*>(B + slot(col, 2 * k) + q * 4);
        bf[nt][1] = *reinterpret_cast<const unsigned*>(B + slot(col, 2 * k + 1) + q * 4);
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mma_s8(acc[mt][nt], af[mt], bf[nt]);
    }
  }
  wait_groups<0>();

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      int row = blockIdx.x * BM + wm * MT * 16 + mt * 16 + g + 8 * half;
      if (row >= p.m) continue;
      int im = row / hw_out, rem = row % hw_out;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        int col = blockIdx.y * BN + wn * NT * 8 + nt * 8 + 2 * q;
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

template <int MT, int NT, int S>
static int launch(const int8_t* act, const int8_t* wq, const float* ws, const float* b, ConvP8 p, float* o, int8_t* oq,
                  cudaStream_t st) {
  constexpr int BM = 64 * MT, BN = 16 * NT, SMEM = S * (BM + BN) * ROW;
  if (p.cout % BN) return -2;
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(conv_t<MT, NT, S>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); set = true; }
  conv_t<MT, NT, S><<<dim3((p.m + BM - 1) / BM, p.cout / BN), THREADS, SMEM, st>>>(act, wq, ws, b, p, o, oq);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Tile table: {BM, BN, STAGES}. Index 0 is the original kernel's configuration.
#define TILES(X) X(2, 4, 3) X(2, 4, 2) X(2, 4, 4) X(1, 4, 3) X(1, 4, 4) X(2, 8, 3) X(2, 8, 4) X(1, 8, 3) X(4, 4, 3) X(4, 4, 4)
int bmq_a6_count() { int n = 0;
#define COUNT(a, b, c) ++n;
  TILES(COUNT)
  return n; }
int bmq_a6_tile(int i, int* out) { int n = 0;
#define DESC(a, b, c) if (n++ == i) { out[0] = 64 * a; out[1] = 16 * b; out[2] = c; return 0; }
  TILES(DESC)
  return -1; }
int bmq_a6_conv(int i, const int8_t* act, const int8_t* wq, const float* ws, const float* b, ConvP8 p, float* o,
                int8_t* oq, cudaStream_t st) { int n = 0;
#define CALL(a, b_, c) if (n++ == i) return launch<a, b_, c>(act, wq, ws, b, p, o, oq, st);
  TILES(CALL)
  return -3; }
