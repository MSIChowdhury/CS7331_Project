// ============================================================
// fingerprint.cu — GPU-Accelerated Geometric Fingerprint Extractor
// ============================================================
// Computes 8-dimensional fingerprint of a point cloud on GPU.
// Used for large clouds (N > 100K) where CPU extraction exceeds 0.5ms.
// For normal KITTI clouds (~120K pts), CPU on 9800X3D is preferred
// (V-Cache advantage for irregular spatial queries).
//
// Output fingerprint (8 dims, normalized to [0,1]):
//   [0] density_mean       — mean points per voxel cell
//   [1] density_std        — std of per-voxel density
//   [2] local_entropy      — Shannon entropy of voxel occupancy
//   [3] centroid_spread_x  — normalized centroid variance, x-axis
//   [4] centroid_spread_y  — normalized centroid variance, y-axis
//   [5] centroid_spread_z  — normalized centroid variance, z-axis
//   [6] cluster_ratio      — fraction of voxels above density threshold
//   [7] bbox_volume        — log10 of bounding box volume (normalized)
// ============================================================

#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <cmath>
#include <cstdio>

// ── Constants ─────────────────────────────────────────────────
static constexpr float  FINGERPRINT_VOXEL_SIZE    = 0.5f;   // meters
static constexpr float  CLUSTER_DENSITY_THRESHOLD = 5.0f;   // pts/voxel to be "dense"
static constexpr int    FINGERPRINT_DIM           = 8;

// ── Kernel: compute per-voxel occupancy ───────────────────────
__global__ void computeVoxelOccupancy(
    const float* __restrict__ px,
    const float* __restrict__ py,
    const float* __restrict__ pz,
    int   n,
    int*  __restrict__ voxel_counts,
    int   vx, int vy, int vz,
    float ox, float oy, float oz,
    float voxel_size
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    int ix = (int)((px[tid] - ox) / voxel_size);
    int iy = (int)((py[tid] - oy) / voxel_size);
    int iz = (int)((pz[tid] - oz) / voxel_size);

    if (ix < 0 || ix >= vx || iy < 0 || iy >= vy || iz < 0 || iz >= vz) return;

    int vox_idx = iz * vy * vx + iy * vx + ix;
    atomicAdd(&voxel_counts[vox_idx], 1);
}

// ── Kernel: compute fingerprint statistics ────────────────────
__global__ void computeFingerprintStats(
    const int*   __restrict__ voxel_counts,
    int   total_voxels,
    int   n,
    float density_threshold,
    // Outputs (atomic accumulation into scalar)
    float* __restrict__ out_density_sum,
    float* __restrict__ out_density_sq_sum,
    int*   __restrict__ out_occupied_count,
    int*   __restrict__ out_cluster_count,
    float* __restrict__ out_entropy_sum
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_voxels) return;

    int cnt = voxel_counts[tid];
    if (cnt == 0) return;

    float fcount = (float)cnt;

    atomicAdd(out_density_sum,    fcount);
    atomicAdd(out_density_sq_sum, fcount * fcount);
    atomicAdd(out_occupied_count, 1);
    if (fcount >= density_threshold) atomicAdd(out_cluster_count, 1);

    // Entropy contribution: -p * log2(p) where p = cnt/n
    float p = fcount / (float)n;
    float entropy = -p * log2f(p + 1e-10f);
    atomicAdd(out_entropy_sum, entropy);
}

// ── Host-side fingerprint extraction ─────────────────────────
extern "C"
cudaError_t extractFingerprintGPU(
    const float* d_px, const float* d_py, const float* d_pz,
    int n,
    float bbox_xmin, float bbox_xmax,
    float bbox_ymin, float bbox_ymax,
    float bbox_zmin, float bbox_zmax,
    float* fingerprint_out,  // host buffer, FINGERPRINT_DIM floats
    float  voxel_size
) {
    // Grid dimensions
    int vx = (int)ceilf((bbox_xmax - bbox_xmin) / voxel_size) + 1;
    int vy = (int)ceilf((bbox_ymax - bbox_ymin) / voxel_size) + 1;
    int vz = (int)ceilf((bbox_zmax - bbox_zmin) / voxel_size) + 1;
    int total_voxels = vx * vy * vz;

    // Allocate GPU temporaries
    int*   d_voxel_counts     = nullptr;
    float* d_density_sum      = nullptr;
    float* d_density_sq_sum   = nullptr;
    int*   d_occupied_count   = nullptr;
    int*   d_cluster_count    = nullptr;
    float* d_entropy_sum      = nullptr;

    cudaMalloc(&d_voxel_counts,   total_voxels * sizeof(int));
    cudaMalloc(&d_density_sum,    sizeof(float));
    cudaMalloc(&d_density_sq_sum, sizeof(float));
    cudaMalloc(&d_occupied_count, sizeof(int));
    cudaMalloc(&d_cluster_count,  sizeof(int));
    cudaMalloc(&d_entropy_sum,    sizeof(float));

    cudaMemset(d_voxel_counts,   0, total_voxels * sizeof(int));
    cudaMemset(d_density_sum,    0, sizeof(float));
    cudaMemset(d_density_sq_sum, 0, sizeof(float));
    cudaMemset(d_occupied_count, 0, sizeof(int));
    cudaMemset(d_cluster_count,  0, sizeof(int));
    cudaMemset(d_entropy_sum,    0, sizeof(float));

    // Step 1: occupancy
    const int tpb = 256;
    computeVoxelOccupancy<<<(n + tpb - 1) / tpb, tpb>>>(
        d_px, d_py, d_pz, n,
        d_voxel_counts, vx, vy, vz,
        bbox_xmin, bbox_ymin, bbox_zmin, voxel_size
    );

    // Step 2: statistics
    computeFingerprintStats<<<(total_voxels + tpb - 1) / tpb, tpb>>>(
        d_voxel_counts, total_voxels, n,
        CLUSTER_DENSITY_THRESHOLD,
        d_density_sum, d_density_sq_sum,
        d_occupied_count, d_cluster_count, d_entropy_sum
    );

    cudaDeviceSynchronize();

    // Copy results to host
    float density_sum, density_sq_sum, entropy_sum;
    int   occupied_count, cluster_count;

    cudaMemcpy(&density_sum,    d_density_sum,    sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&density_sq_sum, d_density_sq_sum, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&occupied_count, d_occupied_count, sizeof(int),   cudaMemcpyDeviceToHost);
    cudaMemcpy(&cluster_count,  d_cluster_count,  sizeof(int),   cudaMemcpyDeviceToHost);
    cudaMemcpy(&entropy_sum,    d_entropy_sum,    sizeof(float), cudaMemcpyDeviceToHost);

    // Compute fingerprint
    float occ_f    = (float)(occupied_count > 0 ? occupied_count : 1);
    float mean_den = density_sum / occ_f;
    float var_den  = density_sq_sum / occ_f - mean_den * mean_den;
    float std_den  = sqrtf(fmaxf(var_den, 0.0f));

    float bbox_vol = (bbox_xmax - bbox_xmin) * (bbox_ymax - bbox_ymin) * (bbox_zmax - bbox_zmin);
    float log_vol  = log10f(fmaxf(bbox_vol, 1e-6f));

    // Centroid spread: placeholder (Phase A will compute from per-voxel centroids)
    float spread_x = (bbox_xmax - bbox_xmin);
    float spread_y = (bbox_ymax - bbox_ymin);
    float spread_z = (bbox_zmax - bbox_zmin);
    float max_dim  = fmaxf(fmaxf(spread_x, spread_y), fmaxf(spread_z, 1e-6f));

    fingerprint_out[0] = mean_den / (float)n;                    // density_mean (normalized)
    fingerprint_out[1] = std_den  / (fmaxf(mean_den, 1e-6f));   // density_std  (CV)
    fingerprint_out[2] = entropy_sum / log2f((float)total_voxels + 1.0f);  // normalized entropy
    fingerprint_out[3] = spread_x / max_dim;                     // centroid_spread_x
    fingerprint_out[4] = spread_y / max_dim;                     // centroid_spread_y
    fingerprint_out[5] = spread_z / max_dim;                     // centroid_spread_z
    fingerprint_out[6] = (float)cluster_count / occ_f;           // cluster_ratio
    fingerprint_out[7] = (log_vol + 3.0f) / 9.0f;               // bbox_volume (rough normalize)

    // Cleanup
    cudaFree(d_voxel_counts);
    cudaFree(d_density_sum);
    cudaFree(d_density_sq_sum);
    cudaFree(d_occupied_count);
    cudaFree(d_cluster_count);
    cudaFree(d_entropy_sum);

    return cudaGetLastError();
}
