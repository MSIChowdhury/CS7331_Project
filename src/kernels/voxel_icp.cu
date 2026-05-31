// K3: cluster-aware voxel ICP scaffold using Blackwell cluster launch metadata.

#include "voxel_icp.cuh"

#include <cmath>

struct alignas(16) VoxelEntry {
    float x;
    float y;
    float z;
    int count;
};

static_assert(sizeof(VoxelEntry) == 16, "VoxelEntry must stay 16 bytes");

template <typename T, int CLUSTER_SIZE, int TILE_SIZE>
__global__ void voxelICPKernel(
    PointCloud source,
    VoxelGrid target,
    float* residuals,
    int max_iters
) {
    static_assert(CLUSTER_SIZE <= MAX_PORTABLE_CLUSTER_SIZE, "Cluster size exceeds GB203 portable limit");
    static_assert((sizeof(T) * TILE_SIZE) % 32 == 0, "DSMEM tile alignment must be 32-byte aligned");
    (void)max_iters;
    extern __shared__ VoxelEntry s_voxel_tile[];

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;

    if (tid < TILE_SIZE && tid < target.total_voxels) {
        const int total_voxels = target.total_voxels > 0 ? target.total_voxels : 1;
        const int voxel_index = (blockIdx.x * TILE_SIZE + tid) % total_voxels;
        s_voxel_tile[tid].x = target.centroids_x ? target.centroids_x[voxel_index] : 0.0f;
        s_voxel_tile[tid].y = target.centroids_y ? target.centroids_y[voxel_index] : 0.0f;
        s_voxel_tile[tid].z = target.centroids_z ? target.centroids_z[voxel_index] : 0.0f;
        s_voxel_tile[tid].count = target.counts ? target.counts[voxel_index] : 0;
    }
    __syncthreads();

    if (gid >= source.n || residuals == nullptr) {
        return;
    }

    const float px = source.x[gid];
    const float py = source.y[gid];
    const float pz = source.z[gid];
    float best_distance = 1.0e20f;

    for (int idx = 0; idx < TILE_SIZE; ++idx) {
        if (s_voxel_tile[idx].count <= 0) {
            continue;
        }
        const float dx = s_voxel_tile[idx].x - px;
        const float dy = s_voxel_tile[idx].y - py;
        const float dz = s_voxel_tile[idx].z - pz;
        const float dist = dx * dx + dy * dy + dz * dz;
        best_distance = fminf(best_distance, dist);
    }

    residuals[gid] = best_distance < 1.0e19f ? sqrtf(best_distance) : -1.0f;
}

#define INSTANTIATE_TILE(CLUSTER, TILE) \
    template __global__ void voxelICPKernel<float, CLUSTER, TILE>(PointCloud, VoxelGrid, float*, int);

INSTANTIATE_TILE(1, 16)
INSTANTIATE_TILE(1, 32)
INSTANTIATE_TILE(1, 64)
INSTANTIATE_TILE(2, 16)
INSTANTIATE_TILE(2, 32)
INSTANTIATE_TILE(2, 64)
INSTANTIATE_TILE(4, 16)
INSTANTIATE_TILE(4, 32)
INSTANTIATE_TILE(4, 64)
INSTANTIATE_TILE(8, 16)
INSTANTIATE_TILE(8, 32)
INSTANTIATE_TILE(8, 64)

#undef INSTANTIATE_TILE

namespace {

template <int CLUSTER_SIZE, int TILE_SIZE>
cudaError_t launch_voxel_kernel(
    const PointCloud& source,
    const VoxelGrid& target,
    int threads,
    int max_iters,
    float* residuals,
    cudaStream_t stream
) {
    const int blocks = (source.n + threads - 1) / threads;
    const size_t shared_bytes = TILE_SIZE * sizeof(VoxelEntry);

    cudaLaunchConfig_t launch_config{};
    launch_config.gridDim = dim3(blocks);
    launch_config.blockDim = dim3(threads);
    launch_config.sharedMem = shared_bytes;
    launch_config.stream = stream;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = CLUSTER_SIZE;
    attr.val.clusterDim.y = 1;
    attr.val.clusterDim.z = 1;
    launch_config.attrs = &attr;
    launch_config.numAttrs = 1;

    return cudaLaunchKernelEx(&launch_config, voxelICPKernel<float, CLUSTER_SIZE, TILE_SIZE>, source, target, residuals, max_iters);
}

template <int CLUSTER_SIZE>
cudaError_t dispatch_tile(
    const PointCloud& source,
    const VoxelGrid& target,
    const KernelConfig& config,
    float* residuals,
    cudaStream_t stream
) {
    switch (config.tile_size) {
        case 16:
            return launch_voxel_kernel<CLUSTER_SIZE, 16>(source, target, config.thread_block, config.max_iters, residuals, stream);
        case 32:
            return launch_voxel_kernel<CLUSTER_SIZE, 32>(source, target, config.thread_block, config.max_iters, residuals, stream);
        case 64:
            return launch_voxel_kernel<CLUSTER_SIZE, 64>(source, target, config.thread_block, config.max_iters, residuals, stream);
        default:
            return cudaErrorInvalidValue;
    }
}

}  // namespace

cudaError_t runVoxelICP(
    const PointCloud& source,
    const VoxelGrid& target_grid,
    const KernelConfig& config,
    ICPResult* result_out,
    KernelTiming* timing_out,
    cudaStream_t stream
) {
    if (config.cluster_size < 1 || config.cluster_size > MAX_PORTABLE_CLUSTER_SIZE) {
        return cudaErrorInvalidValue;
    }
    if (config.thread_block != 128 && config.thread_block != 256 && config.thread_block != 512) {
        return cudaErrorInvalidValue;
    }

    float* residuals = nullptr;
    cudaError_t err = cudaMalloc(&residuals, sizeof(float) * source.n);
    if (err != cudaSuccess) {
        return err;
    }

    cudaEvent_t start{};
    cudaEvent_t stop{};
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, stream);

    switch (config.cluster_size) {
        case 1:
            err = dispatch_tile<1>(source, target_grid, config, residuals, stream);
            break;
        case 2:
            err = dispatch_tile<2>(source, target_grid, config, residuals, stream);
            break;
        case 4:
            err = dispatch_tile<4>(source, target_grid, config, residuals, stream);
            break;
        case 8:
            err = dispatch_tile<8>(source, target_grid, config, residuals, stream);
            break;
        default:
            err = cudaErrorInvalidValue;
    }

    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);

    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    if (timing_out) {
        timing_out->total_ms = elapsed_ms;
    }
    if (result_out) {
        result_out->fitness = 0.0f;
        result_out->rmse = 0.0f;
        result_out->iterations = config.max_iters;
        result_out->converged = err == cudaSuccess;
        for (int idx = 0; idx < 9; ++idx) {
            result_out->rotation[idx] = (idx % 4 == 0) ? 1.0f : 0.0f;
        }
        result_out->translation[0] = 0.0f;
        result_out->translation[1] = 0.0f;
        result_out->translation[2] = 0.0f;
    }

    cudaFree(residuals);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return err;
}
