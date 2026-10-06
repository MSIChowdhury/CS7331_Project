# Prepared SECOND comparison contract

Completed the next prerequisite: arithmetic and deployment evidence for the actual matched FP16/INT8 pair. [Frozen review](review.json) associates all 26 logical weighted operators across both tiers, their executed matrix instructions, matrix accumulators, runtime geometry, available engine metadata, scaling recipes, production costs, and existing full KITTI accuracy.

| Evidence | Matched FP16 | INT8 |
|---|---:|---:|
| Weighted operators with executed native matrix instructions | 26/26 | 26/26 |
| Weighted precision fallbacks | 0 | 0 |
| Matrix accumulator types on captured training frame | 23 FP16, 3 FP32 | 26 INT32 |
| Full native KITTI validation frames | 3,769 | 3,769 |
| Car moderate strict 3D AP_R11 (%) | 78.6112 | 68.3327 |
| Pedestrian easy strict 3D AP_R40 (%) | 55.9264 | 13.3674 |

The six runtime geometry checks pass, the earlier four actual-forward/staged/ablation/NMS checks remain intact, and all 120 current regression tests pass with eight upstream warnings. This session did not rerun or select the full validation recipe; it verified and linked the previously completed pair. Calibration remains exactly 100 frozen training identities. No held-out tuning, QAT or detector training occurred. Sparse/deblock normalization remains identical checkpoint FP32; TRT block inference BatchNorm is folded.

Both sparse paths use MaskImplicitGemm. INT8 requires channel padding, and native tactics and accumulators can differ with precision/shape. Report the deployment comparison as its actual backend implementation, including input/output conversions, channel/row padding, tensor layouts, streams, scales, bias, concatenation and normalization. Fixed weights and engines are prepared once outside inference.

The current global measurement-contract schema accepts only one accumulator value per cell. This baseline requires a per-operator representation; claiming homogeneous FP32 accumulation would be incorrect. The prepared review carries the correct operator map, but schema integration, factory/inventory registration and formal acceptance remain pending. Captured accumulation is bounded to one steady training shape, not all future selected tactics.

Phase B remains gated: eleven earlier registered execution paths plus one complete SECOND INT8 candidate, twelve other complete precision paths still missing/unverified, and zero reviewed full-study contract cells. No speedup, energy result, E1-E4 observation, publication figure or Phase C result is claimed. The four-configuration, six-tier scope is retained.

Next required work, in order:

1. Add per-operator/tactic-dependent accumulation to the measurement contract and register this frozen matched family.
2. Complete the other twelve native precision implementations with matched baseline, numerical/instruction, full accuracy and production checks.
3. Review all 24 measurement contracts and A5, then execute the fixed-frame Phase B study.

Reproduce the prepared review after the two linked captures/audits and regression run:

    python -m scripts.review_second_gemm_backend --output NEW_INT8_RECHECK_DIR
    python -m pytest -q
    python -m scripts.review_second_matched_family --output NEW_PAIRED_REVIEW_DIR

The final command reads the canonical frozen input paths specified in its source. Regenerating those inputs into different directories requires an explicit new source/evidence freeze; the historical records are not overwritten.
