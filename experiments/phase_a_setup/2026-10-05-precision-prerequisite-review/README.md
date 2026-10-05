# Precision prerequisite investigation

The INT8 calibration alternatives did not improve training feature drift. CUDA 12.8 NVRTC enables native SECOND sparse INT8 execution. Full Phase B remains incomplete.

## Training-only calibration comparison

Each run regenerated exactly 100 frozen training calibration tensors and byte-compared them with the original caches. Candidate selection used the same 32 separate controller-training frames, with no held-out labels or validation feedback. Final evidence fingerprints the committed implementations.

Mean backbone output relative L2 versus original FP32 (%). These are **feature errors, not detection accuracy**:

| Dataset | FP16 reference | INT8 entropy | INT8 min/max | Explicit INT8 Q/DQ |
|---|---:|---:|---:|---:|
| kitti | 7.82 | 60.89 | 84.40 | 80.19 |
| nuscenes | 4.68 | 80.96 | 86.81 | 86.65 |

Both alternatives were rejected by the declared training-only selection rule. Existing engines and full-validation results remain intact: KITTI INT8 Car moderate AP_R11 **62.5550%**; nuScenes INT8 mAP **23.9004%**. Their previously measured losses remain **14.7384** and **20.7723 percentage points**.

Calibration inputs averaged 98.67% zeros on KITTI and 95.98% on nuScenes. This does not establish the cause of the accuracy loss. Feature drift is a diagnostic proxy. We do not claim accuracy preservation or a proven causal explanation.

## SECOND native INT8

The audited opt-in runtime uses CUDA 12.8 NVRTC in place of Cumm’s bundled 12.6 compiler. Its active compiler symbol, library hashes and sm_120 target support are recorded. The ordinary image retains its original loader policy.

Nsight captured signed INT8 IMMA.16816.S8.S8 execution on one real layer after ten unprofiled warmups and completed kernel selection: **16 instruction sites, all with nonzero execution counts**. This establishes native weighted arithmetic for the captured kernel, not speedup.

All **9 eligible sparse layers out of 12** ran together inside the detector on three training frames. Each passed an independent quantized-input/weight reference check within the predeclared two-step tolerance. Sparse row order can vary; the audit aligns rows by voxel coordinates and rejects changed coordinate sets. The first ordering-check failure is retained as historical evidence.

Three sparse layers and the dense backbone remain FP32 in this prototype. Encoder/head stay FP32. The complete-backbone gate is unchanged. Full SECOND INT8 accuracy and performance remain unmeasured. The audited forward includes numerical reference computations and must not be used as a production timing path.

## Remaining gate and concrete options

Native study-ready tiers remain:

| Configuration | Verified tiers |
|---|---|
| pointpillars_kitti | fp16, bf16, fp8, int8 |
| second_kitti | fp16 |
| pointpillars_nuscenes | fp16, bf16, fp8, int8 |
| dsvt_kitti | fp16, bf16 |

The frozen study still requires all four configurations and all six tiers. Complete native FP4/INT4 paths and SECOND/DSVT precision integration remain unresolved. No Phase B observations, autotuner evaluation or replay results were generated.

1. **Bound the study to verified native paths:** preserve all four configurations, disclose unsupported cells, and mark unavailable native FP4 E1/E2 tests untestable. This narrows the original claims and requires an explicit scope decision. SECOND/DSVT still need integration for meaningful quantized transfer controls.
2. **Retain the six-tier requirement:** continue backend/kernel integration with a separately reviewed time/compute budget. The present evidence does not establish that every cell can be completed.

Until that decision, the full Phase B gate remains closed. No fallback is promoted to native four-bit performance.

## Reproduce in Docker

Build the ordinary image with docker build -t bmq:latest .
Build the compiler compatibility image with docker build --build-arg BMQ_NVRTC_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -t bmq:sparse-int8 .

Mount this repository at /workspace, set that working directory, and use GPU access. Each experiment is bounded below four hours.

- Ordinary image: timeout 14040s python -m scripts.diagnose_int8_calibration --dataset kitti --method minmax --output NEW_DIR. Repeat for nuScenes and explicit_absmax.
- Opt-in image: timeout 14040s python -m scripts.check_second_int8_backbone --output NEW_DIR.
- Hardware capture requires Docker --cap-add SYS_ADMIN: timeout 900s ncu --target-processes all --nvtx --nvtx-include bmq_second_int8_probe/ --kernel-name-base function --kernel-name regex:.*conv_kernel.* --launch-count 1 --section InstructionStats --export NEW_REPORT --force-overwrite python -m scripts.check_second_int8 --output NEW_DIR.
- Review: python -m scripts.review_precision_prerequisites --output NEW_REVIEW_DIR (requires the frozen local evidence/cache artifacts).
- Tests: python -m pytest -q.

**Validation:** 75 tests passed in Docker, with GPU access; four final calibration diagnosis runs passed; all 27 integrated sparse layer/frame checks passed. Setup diagnostics ran concurrently, so no execution times are used as performance claims. No detector retraining or held-out selection occurred.

Primary sources: [NVIDIA calibration guidance](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html), [spconv INT8 guide](https://github.com/traveller59/spconv/blob/v2.3.8/docs/INT8_GUIDE.md), [CUDA 12.8 NVRTC](https://docs.nvidia.com/cuda/archive/12.8.0/nvrtc/index.html). No new quantization algorithm is claimed.
