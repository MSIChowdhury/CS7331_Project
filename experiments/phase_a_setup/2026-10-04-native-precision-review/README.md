# Native precision implementation review

Native FP4 executed on one real DSVT projection. This does not establish a complete FP4 detector or pipeline speedup.

NVIDIA CUTLASS 3.9.2 example 79a is pinned and reused. Packing, scale construction, conversions and bias are inside the projection callable.

## Native PointPillars engine coverage

| Dataset | Tier | Native weighted layers | Training calibration role |
|---|---|---:|---|
| kitti | fp16 | 19/19 | 100 frozen training frames |
| kitti | bf16 | 16/19 | 100 frozen training frames |
| kitti | fp8 | 16/19 | 100 frozen training frames |
| kitti | int8 | 16/19 | 100 frozen training frames |
| nuscenes | fp16 | 19/19 | 100 frozen training frames |
| nuscenes | bf16 | 17/19 | 100 frozen training frames |
| nuscenes | fp8 | 17/19 | 100 frozen training frames |
| nuscenes | int8 | 17/19 | 100 frozen training frames |

Transposed-convolution fallbacks stay FP16 and are explicitly listed in each engine record. Encoder/head remain FP32. All tiers use the same TensorRT version and fixed checkpoint within a dataset.

## Full native validation accuracy

Status passed means evaluation completed; it does not certify accuracy preservation.

| Dataset | Tier | Accuracy (%) | Change from matched FP16 (pp) | Status |
|---|---|---:|---:|---|
| kitti | fp16 | 77.2934 | +0.0000 | passed |
| kitti | bf16 | 77.2739 | -0.0195 | passed |
| kitti | fp8 | 76.9380 | -0.3554 | passed |
| kitti | int8 | 62.5550 | -14.7384 | passed |
| nuscenes | fp16 | 44.6728 / 58.2738 | +0.0000 / +0.0000 | passed |
| nuscenes | bf16 | 44.6954 / 58.2682 | +0.0226 / -0.0056 | passed |
| nuscenes | fp8 | 43.3328 / 57.5638 | -1.3400 / -0.7100 | passed |
| nuscenes | int8 | 23.9004 / 43.7981 | -20.7723 / -14.4757 | passed |

KITTI: all 3,769 official validation frames, Car moderate strict IoU AP_R11; AP_R40 for every class/difficulty remains in the native ResultRows. nuScenes: all 6,019 official validation keyframes, native center-distance mAP/NDS. These dataset metrics use different definitions.

DSVT BF16 also passed full KITTI validation: Car moderate AP_R11 77.2547%, change from its FP16 baseline +0.0385 pp. The self-training BatchNorm recipe limitation remains.

Across all nine KITTI class/difficulty strict 3D AP_R40 entries, the largest losses are 0.1180 pp for BF16, 0.8159 pp for FP8, and 46.3739 pp for INT8. Car alone does not summarize the full accuracy impact.

The large KITTI INT8 accuracy loss is retained as a measured failure of this entropy-calibration recipe. A native engine is not automatically suitable for deployment. No controller exploration or safety lookup was trained from these held-out results.

## Remaining issues

- SECOND INT8: installed cumm-cu126 bundles NVRTC 12.6, which rejects the RTX 5080 target. The probe is saved as blocked; no INT8 backbone support is claimed.
- FP4 projection: all three real DSVT inputs matched the reference computed from the same quantized values, with about 5.1–5.2% drift versus the original FP32 layer. This is feature drift, not detection AP loss.
- TensorRT PointPillars FP4 convolution fallback remains unresolved. Native INT4 and the other unverified backbone paths remain unresolved.
- Full Phase B remains gated. No partial result is substituted for its four-configuration, six-tier study.

## Reproduce

Build `bmq:latest` from Dockerfile. Mount this repository at `/workspace` and run all commands in Docker with GPU access.

1. `python -m scripts.prepare_native_pointpillars --dataset kitti --output NEW_KITTI_DIR` (repeat with nuscenes).
2. `python -m scripts.check_dsvt_native_fp4 --output NEW_FP4_DIR`.
3. `python -m scripts.validate_native_precisions --output NEW_ACCURACY_DIR` (expects the frozen engine locations above). Each validation job is bounded below four hours; completed jobs can be resumed only with matching hashes.
4. `python -m pytest -q` with GPU access.

Primary sources: [NVIDIA SM120 CUTLASS example](https://github.com/NVIDIA/cutlass/blob/v3.9.2/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu), [spconv INT8 guide](https://github.com/traveller59/spconv/blob/v2.3.8/docs/INT8_GUIDE.md). These are established implementations; this project claims measurement/application, not invention of quantization kernels.
