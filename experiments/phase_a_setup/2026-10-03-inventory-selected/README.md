# Phase A configuration inventory

Current artifact verification and precision setup evidence; Phase B remains gated.

| Configuration | Pinned artifacts | Verified native precision paths |
|---|---|---|
| pointpillars_kitti | Pass | FP16, BF16, FP8, INT8 |
| second_kitti | Pass | FP16 |
| pointpillars_nuscenes | Pass | None |
| dsvt_kitti | Blocked | None |

Remaining prerequisites:

- pointpillars_kitti: remaining precision checks fp4, int4
- second_kitti: remaining precision checks bf16, fp8, int8, fp4, int4
- pointpillars_nuscenes: remaining precision checks fp16, bf16, fp8, int8, fp4, int4
- dsvt_kitti: pinned model artifacts incomplete
- dsvt_kitti: remaining precision checks fp16, bf16, fp8, int8, fp4, int4
- KITTI controller_train: 25 missing files
- KITTI controller_validation: 67 missing files
- KITTI controller_test: 72 missing files
- KITTI full_validation: 850 missing files
- nuScenes authenticated dataset and inference unresolved
- Full-validation baseline accuracy reproduction outstanding
- Phase A review required before Phase B

Full details: [inventory.json](inventory.json).
