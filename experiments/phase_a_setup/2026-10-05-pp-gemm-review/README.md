# Matched PointPillars INT8 backend review

Both frozen candidates execute the requested arithmetic at all 19 weighted backbone operators, with zero weighted FP16 fallback in INT8. Numerical, production/stage, instruction and full native accuracy prerequisites pass. Accuracy preservation remains poor; this review does not accept a Phase B measurement contract. Under PRECISION_CONTRACT.md, poor accuracy does not invalidate the native implementation or authorize validation-based recipe tuning.

| Dataset / native metric (%) | Matched FP16 | Native INT8 | Delta (pp) |
|---|---:|---:|---:|
| KITTI Car moderate strict 3D AP_R11 | 77.3253 | 45.2737 | -32.0516 |
| nuScenes center-distance mAP | 44.6699 | 3.0318 | -41.6380 |
| nuScenes NDS | 58.2732 | 14.3655 | -43.9076 |

KITTI evaluates all 3,769 official validation frames and retains all nine strict 3D class/difficulty results for R11 and R40. nuScenes evaluates all 6,019 validation keyframes, ten sweeps each, with complete native per-class AP/error summaries. The protocols differ and accuracy values are not compared across datasets.

Each dataset uses exactly the original 100 frozen training calibration identities, disjoint from validation. Original producer tensor hashes are rechecked; three training frames independently reproduce those inputs exactly. Each later block is calibrated on the deployed INT8 upstream outputs, with all resulting tensor hashes retained. Convolution calibration uses the existing fixed entropy recipe; deconvolutions use signed symmetric W8A8 with training input absmax/127 and per-matrix-column weight absmax/127. No validation-based recipe selection or retraining occurred.

The established non-overlapping GEMM lowering is reused for the existing ConvTranspose2d layers; detector topology is preserved. KITTI has 16 ordinary convolutions plus three GEMM deconvolutions. nuScenes has 16 block convolutions, one separately compiled downsampling convolution and two GEMM deconvolutions. Both compared tiers use the same partitions, branch topology and normalization policy. Changing block partitioning and deployed-path calibration means differences from historical mixed-precision results are not a deconvolution-only causal comparison.

| Captured candidate | Weighted operators | Observed accumulators / integer execution |
|---|---:|---|
| KITTI FP16 | 19 | 16 FP16 convolution accumulators; three FP32 GEMM accumulators |
| KITTI INT8 | 19 | All INT32; 18 Tensor Core MMA operators and one signed SIMT dot-product operator |
| nuScenes FP16 | 19 | 17 FP16 convolution accumulators; two FP32 GEMM accumulators |
| nuScenes INT8 | 19 | All INT32; 19 Tensor Core MMA operators |

PC-correlated Nsight counters prove executed arithmetic on one real frozen training frame after ten warmups for each candidate. KITTI deblocks.0.0 uses IDP.4A.S8.S8; the initial MMA-only reader rejected it. The final narrow reader accepts this executed signed INT8 dot-product instruction and rejects unsigned, mixed-sign, unknown and static-only variants. Production arithmetic was unchanged. NVIDIA documents [integer dot-product instructions](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-binary-utilities/index.html#instruction-set-reference) and [dp4a signed-byte operands with 32-bit accumulation](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#integer-arithmetic-instructions-dp4a). No all-Tensor-Core claim is made for KITTI INT8.

FP32 VFE/head and explicit GEMM deblock BatchNorm preserve the pinned checkpoint. Inference BatchNorm in TRT convolutions is folded in both tiers. Casts, padding, layouts, quantization/dequantization, scales, bias, concatenation, stream coordination and normalization remain inside production forward for future timing. Independent quantized-reference checks pass on 15 real training branch/frame pairs. Actual OpenPCDet forward, all cached-stage ablations and isolated NMS agree on two training frames per dataset/tier; diagnostics are removed.

All 175 regression tests passed in Docker/GPU. Complete 19-entry per-operator accumulator records pass the existing version-2 metadata validator; acceptance and shape/tactic policy review remain pending.

Artifacts: [review](review.json), [merged accuracy ResultRows](../../../results/csvs/phase_a_matched_pointpillars_gemm_accuracy.csv), [regression output](../2026-10-05-pp-gemm-instructions/full-tests.txt), [instruction captures](../2026-10-05-pp-gemm-instructions/run.json), [KITTI full native accuracy](../2026-10-05-pp-kitti-gemm-accuracy/accuracy.json), [nuScenes full native accuracy](../2026-10-05-pp-nuscenes-gemm-accuracy/accuracy.json). Raw datasets, weights, calibration arrays, engines and profiler binaries remain local/ignored.

Phase B remains gated. The current twelve-path registry is preserved; these candidate families are not integrated into the study dispatcher yet. PointPillars BF16/FP8 deblock fallbacks, twelve unavailable precision cells, formal acceptance of all 24 contracts and A5 remain. The next engineering diagnostic should use frozen training frames to locate quantization drift; held-out AP must not select the remedy. No latency/energy, E1-E4 or replay result is claimed.

Reproduce with the pinned bmq:sparse-int8 image and repository mounted at /workspace. Use a fresh output directory for each command:

    python -m scripts.prepare_pointpillars_gemm_backend --dataset kitti --output NEW_KITTI_SETUP
    python -m scripts.prepare_pointpillars_gemm_backend --dataset nuscenes --output NEW_NUSCENES_SETUP
    python -m scripts.evaluate_pointpillars_gemm_backend --setup NEW_SETUP/setup.json --output NEW_ACCURACY
    ncu --profile-from-start off --nvtx --nvtx-include 'regex:bmq_pointpillars_.*/' \
      --kernel-name-base function --kernel-name 'regex:(conv_kernel|gemm|xmma|Kernel2)' \
      --section InstructionStats --target-processes all -o NEW_PROOF/cache/native_TIER \
      python -m scripts.capture_pointpillars_gemm_backend --setup NEW_SETUP/setup.json --precision TIER --output NEW_PROOF/capture
    python -m scripts.summarize_pointpillars_gemm_instructions --root NEW_PROOF --setup NEW_SETUP/setup.json
    LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so python -m pytest -q tests

Nsight access requires SYS_ADMIN and seccomp=unconfined. The review assembler uses the canonical dataset snapshots shown above and refuses to overwrite its output or the merged ResultRow CSV.
