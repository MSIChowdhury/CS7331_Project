# SECOND native INT8 backend engineering

The user selected A: preserve all four configurations and six tiers. This completes the first backend implementation step; Phase B remains gated.

The new candidate executes all 26 weighted SECOND backbone operators with native integer-8 arithmetic: 12 sparse convolutions, 12 dense convolutions and two non-overlapping transposed convolutions lowered to GEMM. No weighted FP16 fallback remains in the INT8 path. Sparse/deblock normalization, VFE and detection head remain FP32; TRT block inference BatchNorm is folded. FP16 uses the same checkpoint, logical topology and spconv/TRT-block/GEMM backend family with restored checkpoint FP32 normalization.

| Full KITTI validation (3,769 frames each) | Matched FP16 | INT8 | Difference |
|---|---:|---:|---:|
| Car moderate strict 3D AP_R11 (%) | 78.6112 | 68.3327 | -10.2785 pp |
| Pedestrian easy strict 3D AP_R40 (%) | 55.9264 | 13.3674 | -42.5590 pp |

All nine strict 3D R40 class/difficulty metrics and complete native evaluator text are retained. INT8 is not accuracy preserving. Exactly the frozen 100 training identities supplied calibration; held-out labels did not select scales, recipe, fallback policy or checkpoint. No detector training/QAT was started.

Validation: 36 sparse layer/frame checks, six deconvolution reference checks, 26 captured weighted kernels with executed native integer matrix instructions, 109 regression tests, four actual OpenPCDet/staged/ablation/isolated-NMS checks. Diagnostic wrappers are absent from production; casts, quantization, channel/row padding, layout conversions, dequantization and concatenation remain inside forward. Fixed weights are prepared once.

The provisional baseline's half-precision sparse BatchNorm was caught and superseded. The accepted pair restores original FP32 checkpoint normalization for both tiers; tests check runtime normalization inputs and exact checkpoint state. Initial profiler filter/auxiliary-only reports remain marked unaccepted in ignored cache.

Execution evidence is 11 previously registered paths plus this new candidate. Full Phase B still requires registration/contract review, all remaining 12 complete precision implementations, accumulator/normalization/fallback policy acceptance and A5. No E1-E4, latency, energy, autotuner or new publication figure is claimed. FP16 arithmetic/accumulator acceptance and tier-specific sparse padding/algorithm costs remain explicit contract work.

Artifacts: [frozen review](review.json), [full accuracy](../2026-10-05-second-matched-full-validation/accuracy.json), [native instructions](../2026-10-05-second-gemm-instruction-proof/proof.json), [stage checks](../2026-10-05-second-gemm-stages/stages.json). Regenerable weights/engines/tensors/profiler binaries stay local in ignored caches.
