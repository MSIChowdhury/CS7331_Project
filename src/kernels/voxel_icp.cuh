#pragma once
// Cluster-aware voxel ICP scaffold for the Blackwell LiDAR study.

#include <cuda_runtime.h>
#include <cstdint>

static constexpr int MAX_PORTABLE_CLUSTER_SIZE = 8;

enum PrecisionTier : int {
    PRECISION_FP16 = 0,
    PRECISION_FP8 = 1,
    PRECISION_FP4 = 2,
};

struct KernelConfig {
    int cluster_size;    // 1, 2, 4, 8
    int thread_block;    // 128, 256, 512
    int precision;       // PrecisionTier
    int tile_size;       // 16, 32, 64 entries
    int max_iters;
};

struct PointCloud {
    float* x;
    float* y;
    float* z;
    int n;
};

struct VoxelGrid {
    float* centroids_x;
    float* centroids_y;
    float* centroids_z;
    int* counts;
    int vx;
    int vy;
    int vz;
    float voxel_size;
    float origin_x;
    float origin_y;
    float origin_z;
    int total_voxels;
};

struct ICPResult {
    float rotation[9];
    float translation[3];
    float fitness;
    float rmse;
    int iterations;
    bool converged;
};

struct KernelTiming {
    float total_ms;
};

template <typename T, int CLUSTER_SIZE, int TILE_SIZE>
__global__ void voxelICPKernel(
    PointCloud source,
    VoxelGrid target,
    float* residuals,
    int max_iters
);

cudaError_t runVoxelICP(
    const PointCloud& source,
    const VoxelGrid& target_grid,
    const KernelConfig& config,
    ICPResult* result_out,
    KernelTiming* timing_out,
    cudaStream_t stream = 0
);
