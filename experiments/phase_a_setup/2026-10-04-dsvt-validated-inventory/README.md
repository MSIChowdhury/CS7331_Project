# Phase A configuration inventory

Current artifact verification and precision setup evidence; Phase B remains gated.

| Configuration | Pinned artifacts | Verified native precision paths |
|---|---|---|
| pointpillars_kitti | Pass | FP16, BF16, FP8, INT8 |
| second_kitti | Pass | FP16 |
| pointpillars_nuscenes | Pass | None |
| dsvt_kitti | Pass | FP16 |

Remaining prerequisites:

- pointpillars_kitti: remaining precision checks fp4, int4
- second_kitti: remaining precision checks bf16, fp8, int8, fp4, int4
- pointpillars_nuscenes: remaining precision checks fp16, bf16, fp8, int8, fp4, int4
- dsvt_kitti: remaining precision checks bf16, fp8, int8, fp4, int4
- nuScenes authenticated dataset and inference unresolved
- Full-validation FP16 baselines pending: second_kitti, pointpillars_nuscenes
- Phase A review required before Phase B

Full details: [inventory.json](inventory.json).

Published DSVT-Pillar comparator: [LION, NeurIPS 2024, appendix Table 8](https://papers.nips.cc/paper_files/paper/2024/file/189699197ead7a012c7fa4cdc4cc413d-Paper-Conference.pdf).
The paper uses 11-recall KITTI 3D AP and the same 3,712/3,769 split. All three
local FP16 moderate scores are within 0.86 percentage points of its published
reproduction. This is a LION-author reproduction, with rounded values and
local BatchNorm/batch differences, rather than an exact original-author
replication. [Reference review](published_reference_review.json) records all
nine class/difficulty comparisons for FP32 and FP16. Phase B remains gated.
