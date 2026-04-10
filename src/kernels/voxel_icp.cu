// ============================================================
// voxel_icp.cu — Cluster-Aware Voxel ICP Kernel Implementation
// ============================================================
// COMPILE WITH:
//   nvcc -O3 --generate-code arch=compute_80,code=sm_80
//             --generate-code arch=compute_100,code=sm_100
//        -std=c++17 voxel_icp.cu -o voxel_icp.o
//
// DESIGN NOTES:
//   1. Each thread block CLUSTER owns a 3D spatial partition of the voxel grid.
//   2. Neighbor voxels are exchanged via DSMEM (distributed shared memory)
//      rather than global memory — eliminates pointer-chasing of kd-trees.
//   3. DSMEM tile must be 32-byte aligned (Blackwell Tuning Guide requirement).
//   4. CLUSTER_SIZE is a template param; static_assert enforces <= 8.
//   5. Precision is selected by dispatcher (runVoxelICP) at runtime.
// ============================================================

#include "voxel_icp.cuh"
#include "precision_icp.cuh"
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>

namespace cg = cooperative_groups;

// ── Compile-time assertions ───────────────────────────────────
// DSMEM tile entry: float3 padded to 16 bytes for 32-byte alignment per pair
struct alignas(16) VoxelEntry {
    float cx, cy, cz;
    int   count;
};
static_assert(sizeof(VoxelEntry) == 16, "VoxelEntry must be 16 bytes");
static_assert(VOXEL_TILE_ENTRIES * sizeof(VoxelEntry) % 32 == 0,
              "DSMEM tile must be 32-byte aligned");

// ── Per-block DSMEM tile (declared extern, sized at launch) ──
extern __shared__ VoxelEntry s_voxel_tile[];

// ── Warp-level reduction helpers ─────────────────────────────
__device__ __forceinline__
float warpReduceSum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

// ── Main FP16 kernel ──────────────────────────────────────────
template<int CLUSTER_SIZE>
__global__ void __launch_bounds__(256)
voxelICPKernelFP16(
    const PointCloud  source,
    const VoxelGrid   target,
    float* __restrict__ transform,
    float* __restrict__ residuals,
    int    max_iters
) {
    static_assert(CLUSTER_SIZE >= 1 && CLUSTER_SIZE <= MAX_PORTABLE_CLUSTER_SIZE,
                  "CLUSTER_SIZE must be in [1, 8] for portable Blackwell clusters");

    // Cooperative group handles
    auto block   = cg::this_thread_block();
    auto cluster = cg::this_cluster();
    auto warp    = cg::tiled_partition<32>(block);

    const int tid      = block.thread_rank();
    const int gid      = blockIdx.x * blockDim.x + tid;
    const int n        = source.n;

    // ── Phase 1: Load voxel tile into DSMEM ──────────────────
    // Each block loads its spatial partition into shared memory.
    // Neighboring blocks exchange via DSMEM using cluster.map_shared_rank()
    // TODO(Phase B): implement full DSMEM exchange with cluster sync
    if (tid < VOXEL_TILE_ENTRIES) {
        // Placeholder: load from global memory for now
        // Replace with DSMEM cross-block exchange in Phase B
        int vox_idx = blockIdx.x * VOXEL_TILE_ENTRIES + tid;
        if (vox_idx < target.total_voxels) {
            s_voxel_tile[tid].cx    = target.centroids_x[vox_idx];
            s_voxel_tile[tid].cy    = target.centroids_y[vox_idx];
            s_voxel_tile[tid].cz    = target.centroids_z[vox_idx];
            s_voxel_tile[tid].count = target.counts[vox_idx];
        }
    }
    block.sync();

    // ── Phase 2: Nearest-neighbor search ─────────────────────
    // Each thread processes one source point, finds closest voxel centroid.
    if (gid >= n) return;

    float px = source.x[gid];
    float py = source.y[gid];
    float pz = source.z[gid];

    // Voxel index lookup (O(1) for regular grid)
    int vx = (int)((px - target.origin_x) / target.voxel_size);
    int vy = (int)((py - target.origin_y) / target.voxel_size);
    int vz = (int)((pz - target.origin_z) / target.voxel_size);

    float best_dist = 1e10f;
    float best_cx = 0, best_cy = 0, best_cz = 0;

    // Search 3x3x3 neighborhood — reads from DSMEM tile
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = vx + dx, ny = vy + dy, nz = vz + dz;
                if (nx < 0 || nx >= target.vx ||
                    ny < 0 || ny >= target.vy ||
                    nz < 0 || nz >= target.vz) continue;

                // TODO: use DSMEM exchange for blocks in same cluster
                int idx = nz * target.vy * target.vx + ny * target.vx + nx;
                if (idx < target.total_voxels && target.counts[idx] > 0) {
                    float dx_ = target.centroids_x[idx] - px;
                    float dy_ = target.centroids_y[idx] - py;
                    float dz_ = target.centroids_z[idx] - pz;
                    float d   = dx_*dx_ + dy_*dy_ + dz_*dz_;
                    if (d < best_dist) {
                        best_dist = d;
                        best_cx = target.centroids_x[idx];
                        best_cy = target.centroids_y[idx];
                        best_cz = target.centroids_z[idx];
                    }
                }
            }
        }
    }

    // Store residual (Euclidean distance to nearest centroid)
    residuals[gid] = (best_dist < 1e9f) ? sqrtf(best_dist) : -1.0f;

    // ── Phase 3: SVD / Kabsch solve (one warp per block, Phase B) ──
    // TODO(Phase B): implement parallel Kabsch algorithm in register/SMEM
}

// ── FP8 kernel stub (falls back to FP16 until Phase B) ────────
template<int CLUSTER_SIZE>
__global__ void voxelICPKernelFP8(
    const PointCloud  source,
    const VoxelGrid   target,
    float* __restrict__ transform,
    float* __restrict__ residuals,
    int    max_iters
) {
    static_assert(CLUSTER_SIZE <= MAX_PORTABLE_CLUSTER_SIZE,
                  "CLUSTER_SIZE must be <= 8");
    // STUB: delegate to FP16 for now
    // Phase B: use __nv_fp8_e4m3 accumulators for matmul (Kabsch step)
    // NOTE: per arXiv 2507.10789, FP8 on GB203 may be slower than FP16 —
    //       the bandit LEARNS whether to use FP8, we do not force it.
    voxelICPKernelFP16<CLUSTER_SIZE>(source, target, transform, residuals, max_iters);
}

// ── FP4 kernel stub (sm_100 Tensor Core path, Phase B) ────────
template<int CLUSTER_SIZE>
__global__ void voxelICPKernelFP4(
    const PointCloud  source,
    const VoxelGrid   target,
    float* __restrict__ transform,
    float* __restrict__ residuals,
    int    max_iters
) {
    static_assert(CLUSTER_SIZE <= MAX_PORTABLE_CLUSTER_SIZE,
                  "CLUSTER_SIZE must be <= 8");
#if __CUDA_ARCH__ >= 1000
    // Phase B: implement mma.sync with FP4 (sm_100 Tensor Cores)
    // Placeholder: fall back to FP16 until Phase B
#endif
    voxelICPKernelFP16<CLUSTER_SIZE>(source, target, transform, residuals, max_iters);
}

// ── Explicit template instantiations ─────────────────────────
// Must instantiate all CLUSTER_SIZE values we might dispatch at runtime
#define INSTANTIATE_ICP(CS) \
    template __global__ void voxelICPKernelFP16<CS>(const PointCloud, const VoxelGrid, float*, float*, int); \
    template __global__ void voxelICPKernelFP8<CS>(const PointCloud, const VoxelGrid, float*, float*, int);  \
    template __global__ void voxelICPKernelFP4<CS>(const PointCloud, const VoxelGrid, float*, float*, int);

INSTANTIATE_ICP(1)
INSTANTIATE_ICP(2)
INSTANTIATE_ICP(4)
INSTANTIATE_ICP(8)

// ── Runtime dispatcher ────────────────────────────────────────
cudaError_t runVoxelICP(
    const PointCloud&   source,
    const VoxelGrid&    target_grid,
    const KernelConfig& config,
    ICPResult*          result_out,
    KernelTiming*       timing_out,
    cudaStream_t        stream
) {
    // Validate config
    if (config.cluster_size < 1 || config.cluster_size > MAX_PORTABLE_CLUSTER_SIZE)
        return cudaErrorInvalidValue;

    const int threads  = config.block_dim_x;
    const int n        = source.n;
    const int blocks   = (n + threads - 1) / threads;
    const size_t smem  = VOXEL_TILE_ENTRIES * sizeof(VoxelEntry);

    // Allocate residuals
    float* d_residuals = nullptr;
    float* d_transform = nullptr;
    cudaMalloc(&d_residuals, n * sizeof(float));
    cudaMalloc(&d_transform, 12 * sizeof(float));

    // Time via cudaEvent
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, stream);

    // ── Cluster launch ────────────────────────────────────────
    // Uses cudaLaunchKernelEx to set cluster dimensions
    cudaLaunchConfig_t cfg = {0};
    cfg.gridDim   = dim3(blocks);
    cfg.blockDim  = dim3(threads);
    cfg.sharedMem = smem;
    cfg.stream    = stream;

    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = config.cluster_size;
    attr.val.clusterDim.y = 1;
    attr.val.clusterDim.z = 1;
    cfg.attrs    = &attr;
    cfg.numAttrs = 1;

    cudaError_t err;
#define LAUNCH_CLUSTER(CS, KERNEL) \
    err = cudaLaunchKernelEx(&cfg, KERNEL<CS>, source, target_grid, d_transform, d_residuals, config.max_iters);

    // Dispatch on (cluster_size, precision)
    // Phase B will expand this to full matrix
    if (config.precision == 0) {  // FP16
        switch (config.cluster_size) {
            case 1: LAUNCH_CLUSTER(1, voxelICPKernelFP16); break;
            case 2: LAUNCH_CLUSTER(2, voxelICPKernelFP16); break;
            case 4: LAUNCH_CLUSTER(4, voxelICPKernelFP16); break;
            case 8: LAUNCH_CLUSTER(8, voxelICPKernelFP16); break;
            default: err = cudaErrorInvalidValue;
        }
    } else if (config.precision == 1) {  // FP8
        switch (config.cluster_size) {
            case 1: LAUNCH_CLUSTER(1, voxelICPKernelFP8); break;
            case 2: LAUNCH_CLUSTER(2, voxelICPKernelFP8); break;
            case 4: LAUNCH_CLUSTER(4, voxelICPKernelFP8); break;
            case 8: LAUNCH_CLUSTER(8, voxelICPKernelFP8); break;
            default: err = cudaErrorInvalidValue;
        }
    } else {  // FP4
        switch (config.cluster_size) {
            case 1: LAUNCH_CLUSTER(1, voxelICPKernelFP4); break;
            case 2: LAUNCH_CLUSTER(2, voxelICPKernelFP4); break;
            case 4: LAUNCH_CLUSTER(4, voxelICPKernelFP4); break;
            case 8: LAUNCH_CLUSTER(8, voxelICPKernelFP4); break;
            default: err = cudaErrorInvalidValue;
        }
    }
#undef LAUNCH_CLUSTER

    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);

    float elapsed_ms = 0;
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    if (timing_out) {
        timing_out->total_ms = elapsed_ms;
        // Fine-grained breakdown added in Phase B
    }

    // Placeholder result (Phase B fills in real transform via Kabsch)
    if (result_out) {
        result_out->converged  = (err == cudaSuccess);
        result_out->iterations = config.max_iters;
        // Identity rotation placeholder
        for (int i = 0; i < 9; ++i) result_out->rotation[i] = (i % 4 == 0) ? 1.0f : 0.0f;
        for (int i = 0; i < 3; ++i) result_out->translation[i] = 0.0f;
    }

    cudaFree(d_residuals);
    cudaFree(d_transform);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return err;
}
