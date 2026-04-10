#pragma once
// ============================================================
// voxel_icp.cuh — Cluster-Aware Voxel ICP Kernel Header
// ============================================================
// Architecture targets: sm_80 (A100), sm_100 (RTX 5080 GB203)
// Key design constraints:
//   - CLUSTER_SIZE must be <= 8 (portable Blackwell cluster limit)
//   - All DSMEM tile sizes must be 32-byte aligned (coalescing requirement)
//   - Kernels are templated on precision type T and CLUSTER_SIZE
// ============================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// ── Compile-time constants ───────────────────────────────────
// Maximum portable cluster size per CUDA spec (GB203 = 8)
static constexpr int MAX_PORTABLE_CLUSTER_SIZE = 8;

// Voxel tile dimensions (must be multiples of 32 bytes)
// Default: 4x4x4 voxels, each holding a float3 centroid = 12 bytes
// Pad to 16 bytes per entry for 32-byte alignment across 2 entries
static constexpr int VOXEL_TILE_X = 4;
static constexpr int VOXEL_TILE_Y = 4;
static constexpr int VOXEL_TILE_Z = 4;
static constexpr int VOXEL_TILE_ENTRIES = VOXEL_TILE_X * VOXEL_TILE_Y * VOXEL_TILE_Z;  // 64

// ── Kernel config struct (matches search_space.yaml) ────────
struct KernelConfig {
    int   cluster_size;     // 1–8
    int   block_dim_x;      // thread block x (typically 128 or 256)
    int   block_dim_y;      // thread block y (typically 1)
    int   voxel_tile_log2;  // log2 of voxel tile size (2=4, 3=8, 4=16)
    int   precision;        // 0=FP16, 1=FP8, 2=FP4
    float voxel_size;       // meters (e.g., 0.1, 0.25, 0.5)
    int   max_iters;        // ICP iteration limit (default: 50)
};

// ── Point cloud device representation ────────────────────────
struct PointCloud {
    float* x;       // [N] x-coordinates
    float* y;       // [N] y-coordinates
    float* z;       // [N] z-coordinates
    int    n;       // number of points
};

// ── Voxel grid device representation ─────────────────────────
struct VoxelGrid {
    // Centroid of points in each voxel (stored as float3 for alignment)
    float* centroids_x;   // [V] per-voxel centroid x
    float* centroids_y;   // [V] per-voxel centroid y
    float* centroids_z;   // [V] per-voxel centroid z
    int*   counts;        // [V] points per voxel
    int    vx, vy, vz;   // grid dimensions
    float  voxel_size;    // meters
    float  origin_x, origin_y, origin_z;  // grid origin
    int    total_voxels;  // vx * vy * vz
};

// ── ICP result struct ─────────────────────────────────────────
struct ICPResult {
    float rotation[9];       // 3x3 row-major rotation matrix
    float translation[3];    // translation vector
    float fitness;           // fraction of correspondences found
    float rmse;              // root-mean-square correspondence error
    int   iterations;        // actual iterations taken
    bool  converged;
};

// ── Kernel launch timing ──────────────────────────────────────
struct KernelTiming {
    float voxel_build_ms;    // time to build voxel grid
    float nn_search_ms;      // nearest-neighbor search time
    float svd_ms;            // SVD / Kabsch solve time
    float total_ms;          // total ICP kernel time
};

// ── Forward declarations ──────────────────────────────────────

// Build voxel grid from point cloud (device pointers)
cudaError_t buildVoxelGrid(
    const PointCloud& src,
    VoxelGrid*        grid_out,
    float             voxel_size,
    cudaStream_t      stream = 0
);

// Main ICP kernel dispatcher — selects precision at runtime
cudaError_t runVoxelICP(
    const PointCloud& source,
    const VoxelGrid&  target_grid,
    const KernelConfig& config,
    ICPResult*        result_out,
    KernelTiming*     timing_out,
    cudaStream_t      stream = 0
);

// FP16 specialization
template<int CLUSTER_SIZE>
__global__ void voxelICPKernelFP16(
    const PointCloud  source,
    const VoxelGrid   target,
    float* __restrict__ transform,  // [12] 3x4 output transform
    float* __restrict__ residuals,  // [N] per-point residuals
    int    max_iters
);

// FP8 specialization (uses __nv_fp8_e4m3 if available, else falls back to FP16)
template<int CLUSTER_SIZE>
__global__ void voxelICPKernelFP8(
    const PointCloud  source,
    const VoxelGrid   target,
    float* __restrict__ transform,
    float* __restrict__ residuals,
    int    max_iters
);

// FP4 specialization (Blackwell Tensor Core FP4, sm_100 only)
template<int CLUSTER_SIZE>
__global__ void voxelICPKernelFP4(
    const PointCloud  source,
    const VoxelGrid   target,
    float* __restrict__ transform,
    float* __restrict__ residuals,
    int    max_iters
);

// ── Cluster launch helper ─────────────────────────────────────
// Wraps cudaLaunchKernelEx with cluster dimension attribute
template<typename KernelFn, typename... Args>
cudaError_t launchWithCluster(
    KernelFn kernel,
    dim3 grid, dim3 block,
    int  cluster_size,
    size_t shared_mem_bytes,
    cudaStream_t stream,
    Args&&... args
);
