# Phase C calibration profiling — PP KITTI, 5 tiers (2026-11-15/16 UTC)

`scripts/calibrate_controller.py`, frozen calibration role (100 train-split frames), all 7 settings per frame in
shuffled order, full frame + isolated post-processing, 10 warmups / 100 repeats, core-pinned, 1 thread, TF32 off.
All five tiers passed (driver.log, ~56 min total). `summary.py` (run in bmq:latest) -> `summary.txt`, `summary.json`:
mean paired per-frame % change in full-frame median latency vs the floor (cpu@0.5), 95% frame-bootstrap CI.

Findings
- Placement never changes accuracy (identical mAP at every threshold and tier), as the smoke showed.
- CPU NMS is faster than GPU NMS at every tier except INT8 (tie): GPU costs 0.8–1.7% of the frame. The rule's
  FP4 "head_nms -> GPU" move is therefore counterproductive on PP KITTI.
- Measured ceiling at FP4 within the 5 actions: cpu@0.7 is 0.39% [0.19, 0.61] faster than the floor and costs
  15.2 mAP. No action reaches the pre-declared ">=10% with <1.0 mAP drop"; the best action with <1.0 mAP loss is the
  floor itself. The predicted 7.2% ceiling (predeclaration README) was the whole head+NMS stage; the knobs move only
  ~0.3 ms of post-processing.
- Floor vs OpenPCDet default (gpu@0.1) at FP4: floor is 2.33% [2.11, 2.55] faster and 6.1 mAP lower.
- Switch cost 0.84–0.89 us per configure() call.
- INT8 mAP is collapsed (6.45 at 0.5), the known PointPillars INT8 accuracy loss, not a calibration fault.
- mAP here is over 100 calibration frames: the quality lookup source, not a reported accuracy number.
