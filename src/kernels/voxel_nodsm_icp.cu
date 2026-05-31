// K1/K2: voxel ICP ablation placeholders without DSMEM exchange.

#include <cuda_runtime.h>

extern "C" cudaError_t runVoxelNoDsmICPBaseline() {
    return cudaSuccess;
}
