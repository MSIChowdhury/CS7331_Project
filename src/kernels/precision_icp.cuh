#pragma once
// Precision tags for FP16, FP8, and FP4 characterization on GB203.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

struct PrecisionFP16 {
    using StorageType = __half;
    using AccumType = float;
    static constexpr int id = 0;
};

struct PrecisionFP8 {
    using StorageType = uint8_t;
    using AccumType = float;
    static constexpr int id = 1;
};

struct PrecisionFP4 {
    using StorageType = uint8_t;
    using AccumType = float;
    static constexpr int id = 2;
};

template <typename Precision>
__device__ __forceinline__ typename Precision::StorageType float_to_storage(float value);

template <>
__device__ __forceinline__ __half float_to_storage<PrecisionFP16>(float value) {
    return __float2half(value);
}

template <>
__device__ __forceinline__ uint8_t float_to_storage<PrecisionFP8>(float value) {
    value = fmaxf(-448.0f, fminf(448.0f, value));
    const uint8_t sign = value < 0.0f ? 0x80 : 0x00;
    return sign | static_cast<uint8_t>(fabsf(value));
}

template <>
__device__ __forceinline__ uint8_t float_to_storage<PrecisionFP4>(float value) {
    value = fmaxf(-6.0f, fminf(6.0f, value));
    const uint8_t sign = value < 0.0f ? 0x08 : 0x00;
    return sign | static_cast<uint8_t>(fabsf(value));
}
