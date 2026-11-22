# Tuned PointPillars INT8 review (re-registration 2026-11-22)

Same checks as review_pointpillars_gemm_backend.py on the tuned-INT8 setups: all 19 weighted operators execute the requested arithmetic (Nsight instruction proofs), production/stage checks pass, full native accuracy is complete.

| Tier | KITTI Car moderate AP_R11 | nuScenes mAP / NDS | KITTI INT8 execution | nuScenes INT8 execution |
|---|---|---|---|---|
| fp16 | 77.33 | 44.67 / 58.27 | None | None |
| int8 | 76.24 | 40.89 / 55.95 | {'SIMT signed dp4a': 14, 'Tensor Core MMA': 5} | {'SIMT signed dp4a': 13, 'Tensor Core MMA': 6} |
