#pragma once
// ============================================================
// precision_icp.cuh — FP4/FP8/FP16 Precision Abstractions
// ============================================================
// Provides templated precision wrappers and accumulator types
// for use in the voxel ICP Kabsch solve (matmul step).
//
// Key insight (arXiv 2507.10789): FP8 on GB203 (RTX 5080) is
// empirically slower than FP16 for some workloads. The bandit
// LEARNS which precision wins per geometry — never assume.
//
// sm_80 (A100): FP16 and FP8 via mma.sync (.f16 / .e4m3)
// sm_100 (RTX 5080): FP4 via mma.sync (.e2m1) — NEW on Blackwell
// ============================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// ── Precision tag types (used as template args) ──────────────
struct PrecisionFP16 {
    using StorageType = __half;
    using AccumType   = float;
    static constexpr int precision_id = 0;
    static constexpr const char* name = "FP16";
};

struct PrecisionFP8 {
    // Use uint8_t as storage; interpret as e4m3 in mma.sync
    using StorageType = uint8_t;
    using AccumType   = float;
    static constexpr int precision_id = 1;
    static constexpr const char* name = "FP8_E4M3";
};

struct PrecisionFP4 {
    // Two FP4 values packed into one uint8_t
    // sm_100 only: uses new Blackwell FP4 Tensor Core instructions
    using StorageType = uint8_t;
    using AccumType   = float;
    static constexpr int precision_id = 2;
    static constexpr const char* name = "FP4_E2M1";
};

// ── Convert float array → precision storage ──────────────────
// Used to downcast point coordinates before Tensor Core matmul

template<typename Prec>
__device__ __forceinline__
typename Prec::StorageType float_to_prec(float v);

template<>
__device__ __forceinline__
__half float_to_prec<PrecisionFP16>(float v) {
    return __float2half(v);
}

template<>
__device__ __forceinline__
uint8_t float_to_prec<PrecisionFP8>(float v) {
    // Phase B: proper FP8 e4m3 conversion
    // Placeholder: clamp and scale
    v = fmaxf(-448.0f, fminf(448.0f, v));  // e4m3 max = 448
    uint8_t sign = (v < 0) ? 0x80 : 0x00;
    v = fabsf(v);
    // TODO: implement proper e4m3 bit packing
    return sign | (uint8_t)(v * 1.0f);  // stub
}

template<>
__device__ __forceinline__
uint8_t float_to_prec<PrecisionFP4>(float v) {
    // Phase B: FP4 e2m1 packing (two values per byte)
    // Max representable: 6.0 in e2m1 format
    v = fmaxf(-6.0f, fminf(6.0f, v));
    uint8_t sign = (v < 0) ? 0x08 : 0x00;
    // TODO: implement proper e2m1 bit packing (3-bit: 1 sign, 2 exp, 1 mantissa)
    return sign | (uint8_t)(fabsf(v));  // stub
}

// ── 3x3 matrix multiply-accumulate helpers ──────────────────
// Used for the Kabsch covariance matrix: H = src^T * tgt
// Phase B: replace with mma.sync Tensor Core instructions

template<typename Prec>
__device__ void matmul3x3_accum(
    const typename Prec::StorageType* A,  // [3x3] row-major
    const typename Prec::StorageType* B,  // [3x3] row-major
    typename Prec::AccumType*         C   // [3x3] output (float)
) {
    // Naive fallback — Phase B replaces with Tensor Core path
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < 3; ++k) {
                // Convert storage type back to float for accumulation
                float a_val = (float)A[i * 3 + k];
                float b_val = (float)B[k * 3 + j];
                acc += a_val * b_val;
            }
            C[i * 3 + j] = acc;
        }
    }
}

// Specialization for FP16 using warp-level intrinsics
// Phase B: promote to __mma_sync with .f16 fragments
template<>
__device__ void matmul3x3_accum<PrecisionFP16>(
    const __half* A,
    const __half* B,
    float*        C
) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < 3; ++k)
                acc += __half2float(A[i*3+k]) * __half2float(B[k*3+j]);
            C[i*3+j] = acc;
        }
    }
}

// ── Precision capability check (runtime) ─────────────────────
__host__ bool isFP8Supported();   // checks CC >= 8.9 (Ada+) or >= 10.0 (Blackwell)
__host__ bool isFP4Supported();   // checks CC >= 10.0 (Blackwell only)
