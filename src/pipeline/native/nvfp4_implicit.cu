// A (STATUS 2026-11-22): NVFP4 implicit-GEMM convolution for sm_120 (RTX 5080).
// Activations live as packed NVFP4 NHWC: per pixel, c/16 blocks of 16 channels = 8 bytes of E2M1 (low nibble first)
// plus one UE4M3 scale byte. The convolution loads those blocks with im2col addressing straight into shared memory
// (no materialized A operand), runs mma.sync kind::mxf4nvf4 block_scale (m16n8k64, 4 scales per row per k64), and its
// epilogue applies alpha, BF16 rounding (as the CUTLASS GEMM's BF16 output), bias and ReLU, then either quantizes the
// result for the next convolution (quantize on store) or writes FP32 NCHW. K order is (kh, kw, c): channels innermost,
// so a 16-element scale block is 16 channels of one tap and one packed pixel serves all kh*kw taps.
// Quantization arithmetic is nvfp4_gather.cu quantize_rows_f4's, unchanged (checked byte for byte by the tests).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "cutlass/numeric_types.h"

using Scale = cutlass::float_ue4m3_t;

__device__ __forceinline__ unsigned cvt_pair(float lo, float hi) {  // lo -> low nibble, hi -> high nibble
  unsigned out;
  asm("{\n.reg .b8 b0, b1, b2, b3;\ncvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\nmov.b32 %0, {b0, b1, b2, b3};\n}"
      : "=r"(out) : "f"(lo), "f"(hi));
  return out & 0xFF;
}

__device__ __forceinline__ float block_scale(float maximum, float global, uint8_t* raw) {
  float desired = fmaxf(1.f / 512.f, fminf(maximum / (6.f * global), 448.f));  // quantize16's arithmetic
  Scale sf(desired);
  *raw = sf.raw();
  return float(sf) * global;
}

__device__ __forceinline__ unsigned q2(float a, float b, float scale) {
  return cvt_pair(fmaxf(-6.f, fminf(6.f, a / scale)), fmaxf(-6.f, fminf(6.f, b / scale)));
}

// Row-major FP32 [rows, c] -> packed rows (weights, tests).
__global__ void quantize_rows(const float* x, int rows, int c, float global, uint8_t* bits, uint8_t* scales) {
  int row = blockIdx.x * blockDim.x + threadIdx.x, cb = blockIdx.y, blocks = c / 16;
  if (row >= rows) return;
  float v[16], m = 0.f;
  for (int j = 0; j < 16; ++j) { v[j] = x[(long)row * c + 16 * cb + j]; m = fmaxf(m, fabsf(v[j])); }
  uint8_t s; float scale = block_scale(m, global, &s);
  unsigned long long b = 0;
  for (int j = 0; j < 16; j += 2) b |= (unsigned long long)q2(v[j], v[j + 1], scale) << (4 * j);
  reinterpret_cast<unsigned long long*>(bits)[(long)row * blocks + cb] = b;
  scales[(long)row * blocks + cb] = s;
}

// FP32 NCHW -> packed NHWC pixel rows (the first convolution of a chain).
__global__ void quantize_nchw(const float* x, int n, int c, int hw, float global, const float* inv_s, uint8_t* bits,
                              uint8_t* scales) {
  long pix = (long)blockIdx.x * blockDim.x + threadIdx.x;
  int cb = blockIdx.y, blocks = c / 16;
  if (pix >= (long)n * hw) return;
  long img = pix / hw, at = pix % hw;
  const float* base = x + (img * c + 16 * cb) * hw + at;
  float v[16], m = 0.f;
  for (int j = 0; j < 16; ++j) {
    v[j] = base[(long)j * hw];
    if (inv_s) v[j] *= inv_s[16 * cb + j];  // A4 equalization: x_c / s_c
    m = fmaxf(m, fabsf(v[j]));
  }
  uint8_t s; float scale = block_scale(m, global, &s);
  unsigned long long b = 0;
  for (int j = 0; j < 16; j += 2) b |= (unsigned long long)q2(v[j], v[j + 1], scale) << (4 * j);
  reinterpret_cast<unsigned long long*>(bits)[pix * blocks + cb] = b;
  scales[pix * blocks + cb] = s;
}

struct ConvP {
  int n, h, w, c, hout, wout, kh, kw, sh, sw, ph, pw, dh, dw, cout, m;
  float alpha, out_global;
  int relu;
};

#ifndef BMQ_STAGES  // pipeline depth; -DBMQ_STAGES=2|4 builds the 2026-11-24 ablation variants
#define BMQ_STAGES 3
#endif
constexpr int BM = 128, BN = 64, STAGES = BMQ_STAGES, THREADS = 256;

__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp4(void* dst, const void* src, bool ok) {
  unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(d), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void wait_groups() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void mma_fp4(float* d, const unsigned* a, const unsigned* b, unsigned sfa, unsigned sfb) {
  const uint16_t z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}

// 16-byte half h of a 32-byte k64 row, XOR-swizzled by row so the 8 rows a warp reads hit distinct banks.
__device__ __forceinline__ int slot(int row, int h) { return row * 32 + ((h ^ ((row >> 2) & 1)) << 4); }

struct Smem {
  uint8_t a[STAGES][BM * 32];
  uint8_t b[STAGES][BN * 32];
  uint32_t sa[STAGES][BM];
  uint32_t sb[STAGES][BN];
};

__global__ void __launch_bounds__(THREADS) implicit_conv(
    const uint8_t* __restrict__ abits, const uint8_t* __restrict__ ascales, const uint8_t* __restrict__ wbits,
    const uint8_t* __restrict__ wscales, const float* __restrict__ bias, ConvP p, float* out_nchw,
    uint8_t* obits, uint8_t* oscales, const float* __restrict__ out_inv_s) {
  __shared__ __align__(128) Smem s;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, q = lane & 3;
  const int chunks = p.c / 64, steps = p.kh * p.kw * chunks, K = p.kh * p.kw * p.c;
  const int hw_out = p.hout * p.wout;
  // This thread's A row (two threads per row, one 16-byte half each).
  const int ar = t >> 1, ah = t & 1, gm = blockIdx.x * BM + ar;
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
    cp16(&s.a[stage][slot(ar, ah)], abits + pix * (p.c / 2) + cc * 32 + ah * 16, ok);
    if (ah == 0) cp4(&s.sa[stage][ar], ascales + pix * (p.c / 16) + cc * 4, ok);
    if (t < 128) {
      long kofs = (long)tap * p.c + cc * 64;
      cp16(&s.b[stage][slot(bc, bh)], wbits + (long)gn_load * (K / 2) + kofs / 2 + bh * 16, true);
      if (bh == 0) cp4(&s.sb[stage][bc], wscales + (long)gn_load * (K / 16) + kofs / 16, true);
    }
  };

  float acc[2][4][4] = {};
  const int wm = warp & 3, wn = warp >> 2;
  for (int st = 0; st < STAGES - 1; ++st) { if (st < steps) load(st, st); commit(); }
  for (int step = 0; step < steps; ++step) {
    wait_groups<STAGES - 2>();
    __syncthreads();
    int next = step + STAGES - 1;
    if (next < steps) load(next % STAGES, next);
    commit();
    const int st = step % STAGES;
    const uint8_t* A = s.a[st];
    const uint8_t* B = s.b[st];
    unsigned af[2][4], bf[4][2], sfa[2], sfb[4];
    for (int mt = 0; mt < 2; ++mt) {
      int r0 = wm * 32 + mt * 16 + g, r1 = r0 + 8;
      af[mt][0] = *reinterpret_cast<const unsigned*>(A + slot(r0, 0) + q * 4);
      af[mt][1] = *reinterpret_cast<const unsigned*>(A + slot(r1, 0) + q * 4);
      af[mt][2] = *reinterpret_cast<const unsigned*>(A + slot(r0, 1) + q * 4);
      af[mt][3] = *reinterpret_cast<const unsigned*>(A + slot(r1, 1) + q * 4);
      sfa[mt] = s.sa[st][wm * 32 + mt * 16 + g + 8 * (lane & 1)];
    }
    for (int nt = 0; nt < 4; ++nt) {
      int col = wn * 32 + nt * 8 + g;
      bf[nt][0] = *reinterpret_cast<const unsigned*>(B + slot(col, 0) + q * 4);
      bf[nt][1] = *reinterpret_cast<const unsigned*>(B + slot(col, 1) + q * 4);
      sfb[nt] = s.sb[st][col];
    }
    for (int mt = 0; mt < 2; ++mt)
      for (int nt = 0; nt < 4; ++nt) mma_fp4(acc[mt][nt], af[mt], bf[nt], sfa[mt], sfb[nt]);
  }
  wait_groups<0>();

  // Epilogue. acc[mt][nt]: {0,1} row g, cols 2q, 2q+1; {2,3} row g+8.
  const int oblocks = p.cout / 16;
  for (int mt = 0; mt < 2; ++mt) {
    for (int half = 0; half < 2; ++half) {
      int row = blockIdx.x * BM + wm * 32 + mt * 16 + g + 8 * half;
      bool ok = row < p.m;
      float v[4][2];
      for (int nt = 0; nt < 4; ++nt) {
        for (int e = 0; e < 2; ++e) {
          int col = blockIdx.y * BN + wn * 32 + nt * 8 + 2 * q + e;
          float x = __bfloat162float(__float2bfloat16_rn(p.alpha * acc[mt][nt][2 * half + e]));
          if (bias) x += bias[col];
          if (p.relu) x = fmaxf(x, 0.f);
          v[nt][e] = x;
        }
      }
      if (out_nchw && ok) {
        int im = row / hw_out, rem = row % hw_out;
        for (int nt = 0; nt < 4; ++nt)
          for (int e = 0; e < 2; ++e) {
            int col = blockIdx.y * BN + wn * 32 + nt * 8 + 2 * q + e;
            out_nchw[((long)im * p.cout + col) * hw_out + rem] = v[nt][e];
          }
      }
      if (obits) {
        if (out_inv_s)  // A4: the next conv's equalization, applied to the quantized copy only
          for (int nt = 0; nt < 4; ++nt)
            for (int e = 0; e < 2; ++e) v[nt][e] *= out_inv_s[blockIdx.y * BN + wn * 32 + nt * 8 + 2 * q + e];
        for (int j = 0; j < 2; ++j) {  // output block j of this warp: tiles 2j (cols 0-7) and 2j+1 (cols 8-15)
          float m = fmaxf(fmaxf(fabsf(v[2 * j][0]), fabsf(v[2 * j][1])), fmaxf(fabsf(v[2 * j + 1][0]), fabsf(v[2 * j + 1][1])));
          m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
          m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
          uint8_t raw; float scale = block_scale(m, p.out_global, &raw);
          unsigned lo = q2(v[2 * j][0], v[2 * j][1], scale), hi = q2(v[2 * j + 1][0], v[2 * j + 1][1], scale);
          unsigned word_lo = 0, word_hi = 0;
          for (int i = 0; i < 4; ++i) {
            word_lo |= __shfl_sync(0xffffffff, lo, (lane & ~3) + i) << (8 * i);
            word_hi |= __shfl_sync(0xffffffff, hi, (lane & ~3) + i) << (8 * i);
          }
          if (q == 0 && ok) {
            int ob = (blockIdx.y * BN + wn * 32) / 16 + j;
            reinterpret_cast<unsigned long long*>(obits)[(long)row * oblocks + ob] =
                (unsigned long long)word_lo | ((unsigned long long)word_hi << 32);
            oscales[(long)row * oblocks + ob] = raw;
          }
        }
      }
    }
  }
}

int bmq_quantize_rows(const float* x, int rows, int c, float global, uint8_t* bits, uint8_t* scales, cudaStream_t st) {
  quantize_rows<<<dim3((rows + 127) / 128, c / 16), 128, 0, st>>>(x, rows, c, global, bits, scales);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int bmq_quantize_nchw(const float* x, int n, int c, int hw, float global, const float* inv_s, uint8_t* bits,
                      uint8_t* scales, cudaStream_t st) {
  quantize_nchw<<<dim3((unsigned)(((long)n * hw + 127) / 128), c / 16), 128, 0, st>>>(x, n, c, hw, global, inv_s, bits,
                                                                                    scales);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int bmq_implicit_conv(const uint8_t* abits, const uint8_t* ascales, const uint8_t* wbits, const uint8_t* wscales,
                      const float* bias, ConvP p, float* out_nchw, uint8_t* obits, uint8_t* oscales,
                      const float* out_inv_s, cudaStream_t st) {
  dim3 grid((p.m + BM - 1) / BM, p.cout / BN);
  implicit_conv<<<grid, THREADS, 0, st>>>(abits, ascales, wbits, wscales, bias, p, out_nchw, obits, oscales, out_inv_s);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
