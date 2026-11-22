# W3a — which PointPillars block causes the INT8 collapse (STATUS 2026-11-21, commit 403c463)

`python -m scripts.diagnose_pp_int8_blocks --setup experiments/phase_a_setup/2026-10-05-pp-{kitti,nuscenes}-gemm-int8/setup.json`
(bmq:latest). Frozen INT8 family (TRT blocks / GEMM deblocks) with the same family's FP16 TensorRT engine swapped in
for chosen blocks; full validation, native metric. Diagnostic only, never a study tier; no scale or recipe chosen here.

| Variant | KITTI Car mod. AP_R11 | recovered | nuScenes mAP / NDS | recovered |
|---|---|---|---|---|
| FP16 | 77.33 | 100% | 44.67 / 58.27 | 100% |
| INT8 | 45.27 | 0% | 3.03 / 14.37 | 0% |
| INT8, FP16 block 0 | 44.63 | -2% | 4.75 / 19.19 | 4% |
| INT8, FP16 block 1 | 63.62 | 57% | 17.47 / 39.37 | 35% |
| INT8, FP16 block 2 | 48.94 | 11% | 3.64 / 14.82 | 1% |
| INT8, FP16 blocks 0-2 | 77.25 | 100% | 34.66 / 51.89 | 76% |

W3a-1 falsified: block 0 recovers nothing on KITTI; block 1 carries most of the loss on both datasets. W3a-2 holds
(block 0 < 50%, all blocks >= 50% on nuScenes). Errors compound: single blocks sum to far less than all three. On
nuScenes 24% of the loss stays with all blocks in FP16, i.e. in the INT8 downsampling engine and GEMM deblocks.
The October training-frame drift diagnosis (largest feature-error reduction from block 0) pointed at the wrong
block: feature error is not a good proxy for detection AP here. Detections: INT8 emits 22k boxes on KITTI vs 64k at
FP16 (scores collapse below the threshold), which is also why INT8 NMS is fast in Phase B.
results_nusc.json files (raw nuScenes predictions, up to 262 MB) are kept locally, not committed; regenerate with the command above.
