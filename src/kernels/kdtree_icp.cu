// K0: kd-tree ICP ablation placeholder.
//
// The study keeps this baseline separate because kd-tree nearest-neighbor
// search is pointer-heavy and does not expose the coalesced access pattern
// needed for Blackwell DSMEM.

#include <cuda_runtime.h>

extern "C" cudaError_t runKdtreeICPBaseline() {
    return cudaSuccess;
}
