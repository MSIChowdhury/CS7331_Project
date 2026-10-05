# Sparse padding and combined dense prototype

This intermediate training-only prototype passes all 12 sparse INT8 layers, but its combined TensorRT INT8 dense engine retains two FP16 transposed-convolution fallbacks (24/26 weighted operators). It is superseded by the complete split-block/GEMM INT8 candidate in ../2026-10-05-second-backend-review. No AP, latency or study-ready full INT8 claim is made for this intermediate path.
