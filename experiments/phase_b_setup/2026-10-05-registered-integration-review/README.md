# SECOND registry and per-operator contract integration

Completed both next required steps: the precision contract represents actual per-operator accumulation, and the validated matched SECOND family is integrated into the job runner.

| Check | Result |
|---|---|
| Contract schema | Version 2; complete, unique operator maps linked to executed instruction evidence |
| SECOND matched FP16/INT8 | Registered and loaded through verified deployment factory |
| Registered execution availability | 12/24 cells |
| Current real-data stage smoke | 24 checks, two frames for each registered path |
| Current reference operator audit | Three training frames in each of four configurations |
| Full regression suite | 147 passed, eight upstream warnings |
| Actual measurement command with incomplete prerequisites | Refused before inference/timing |
| Reviewed full-study measurement contracts | 0/24 |

[Integration review](review.json) links the new [inventory](../../phase_a_setup/2026-10-05-second-registered-family/inventory.json), [v2 contract](../2026-10-05-registered-contract-v2/contract.json), [current smoke](../2026-10-05-registered-family-smoke/run.json), [operator census](../2026-10-05-registered-operator-audit/operators.json) and [negative measurement-gate check](../2026-10-05-registered-measurement-gate/run.json). The 24-cell matrix is also saved in results/csvs/phase_b_precision_readiness.csv; this is setup readiness, not a latency ResultRow or E1-E4 result.

Per-operator accumulation is independent of feature output dtype. The matched FP16 capture has 23 FP16 and three FP32 matrix accumulators; INT8 has 26 INT32. Both use the already evaluated baseline/checkpoint and identical explicit FP32 normalization. The policy records captured training shapes and backend-tactic selection; generalization to every runtime shape is not claimed. Formal bounded-policy review remains pending.

A scalar uniform accumulator now requires a complete evidence map agreeing with that scalar. Unknown, missing/duplicated, stale, unexecuted and wrong-configuration/precision evidence is rejected. Changing a ready flag cannot bypass missing maps, unreviewed shape policies, the complete 24-cell grid or A5. Old v1 frozen records are retained as historical evidence; the current evidence above is authoritative for integration.

No additional training or validation-based recipe selection was performed. Existing matched KITTI accuracy is retained: Car moderate strict 3D R11 78.6112% FP16 versus 68.3327% INT8; the large Pedestrian/Cyclist losses remain in the linked evaluator records. This registration does not imply accuracy preservation.

Remaining backend work is explicit: twelve unavailable execution cells and six existing PointPillars non-FP16 paths with weighted FP16 fallbacks. For the full-native target, close those fallbacks rather than describe mixed paths as homogeneous. Then associate full native/accumulator/normalization/comparison/production evidence for every cell and review A5 before running the fixed-frame Phase B study. The next concrete backend task is the PointPillars transposed-convolution gap, reusing the verified non-overlapping GEMM lowering and generating its own matched FP16 baseline and native accuracy.

No latency, energy, speedup, E1-E4 observation, new publication figure, autotuner result or Phase C result is claimed. Regenerable tensors, weights, engines and raw profiler reports stay local in ignored paths.

Reproduce the final integration verification after generating the linked current artifacts:

    python -m scripts.review_registered_backends --output NEW_REVIEW_DIR
