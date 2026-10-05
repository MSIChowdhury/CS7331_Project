# Six-tier backend engineering authorization

The user selected option A: continue backend engineering for the original four configurations and six native precision tiers. No scope narrowing, new detector/configuration, retraining, Phase B gate bypass or job longer than four hours is authorized by this choice.

This resolves the previously pending unavailable-native-FP4 scope decision. Full Phase B still needs complete implementations, actual arithmetic/accumulator evidence, matched baselines, full native accuracy and the reviewed 24-cell precision contract/A5 gate.

Existing backend adaptation is the authorized work. Zero-padding sparse channels and lowering non-overlapping transposed convolution to existing GEMM kernels are implementation techniques, not claimed research innovations. The falsifiable implementation check is that native outputs preserve the frozen quantized reference (coordinate sets included), while the declared requested weighted arithmetic executes.

Primary sources: [spconv 2.3.8 INT8 restrictions](https://github.com/traveller59/spconv/blob/v2.3.8/docs/INT8_GUIDE.md), [PyTorch 2.7.1 CUDA matrix multiplication implementation](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.1/aten/src/ATen/native/cuda/Blas.cpp). These are established backend techniques; no new quantization method or experimental axis is added.
