# Required FP4 feasibility review
Six setup engines built and executed on the RTX 5080 using TensorRT 10.9.0.34: Conv2d/GEMM at FP16, FP8 and static block-FP4 Q/DQ. All outputs were finite. Four FP16/FP8 positive controls showed requested-type weighted kernel inputs. Both FP4 probes used Half weighted inputs and FP16 tactics after Q/DQ.

The Conv2d uses the actual pinned PointPillars checkpoint's first 64x64x3x3 backbone weights, with synthetic cropped features. The GEMM is a synthetic control. This is neither a full-model sweep nor a complete NVFP4 double-scale GEMM recipe. It proves what these compiled graphs actually execute, not the absence of every possible native FP4 implementation.

[NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/torch_onnx/README.md) documents FP8/INT8 Conv2d support and FP8/INT8 overrides for other low-bit formats. [TensorRT quantization documentation](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html) describes INT4 as weight-only GEMM with higher-precision computation; it cannot be called native INT4 activation arithmetic.

Native FP4 Conv2d is unavailable in the selected TensorRT backbone path. AGENTS.md's explicit review gate therefore applies. No Phase B measurement or E1–E4 finding was produced, and no native precision evidence was promoted from these setup controls. Engines stay ignored under cache/.

## Proposed continuation for review
Keep the four configurations and frozen inputs. Measure supported native paths, identify each actual backend/type/fallback, and report unavailable native cells as unavailable. Use the existing methodology's fake-quant fallback only as explicitly labeled quantization controls. Do not interpret their timing as native low-bit hardware acceleration. Native-FP4 E1/E2 claims remain untestable wherever the real kernel is absent; this limits the original aggressive-precision cross-config claim. Do not silently replace the missing path with FP16 or declare the original six-native-tier Phase B complete.

An alternative is to retain the native-FP4 requirement and investigate a different backend/custom kernel before the study. That changes the integration effort and cannot be assumed to work.

Reproduce: python -m scripts.check_low_precision_feasibility --output <new-directory>.
Evidence: feasibility.json (full inspector/tactics/logs), coverage.csv (setup-only summary).
