# Phase C pre-declaration (2026-11-15, before any controller comparison)

Targets are frozen exactly as in METHODOLOGY.md "Targets — Pre-Declared Before Running the Comparison":

| Comparison | Target |
|---|---|
| Rule-based vs. no-autotuner, at FP4 | >=10% latency reduction, mAP drop <1.0 |
| Kernel TQL vs. rule-based | Lower oracle-gap % |
| Kernel TQL vs. plain-EMA (discrete-table) TQL | Faster convergence and/or lower oracle-gap |
| Any autotuner vs. OpenPCDet/TensorRT default | Meaningful latency recovery at aggressive precision without proportional accuracy loss |

Settings carried from approved decisions: deadline 100 ms/10 Hz plus a stress budget of 1.10 x the mean FP16 p95 of
each cell's own family (2026-11-04); development on PointPillars/KITTI; frozen KITTI roles (calibration 100,
controller_train 250, controller_validation 250, controller_test 500) from
experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json.

Knobs (src/pipeline/nms_control.py): NMS placement gpu (OpenPCDet nms_gpu) or cpu (greedy over OpenPCDet's
boxes_bev_iou_cpu, same suppression rule), score threshold in {0.3, 0.5, 0.7}. No-autotuner floor: cpu, 0.5.
OpenPCDet default: gpu, 0.1 (outside the action set).

## Prediction recorded before running

Ceiling on latency recovered by any NMS knob = isolated post-processing time / full frame (Phase B summaries,
measured at OpenPCDet's 0.1 threshold): FP4 PP KITTI 7.2%, SECOND 3.2%, PP nuScenes 8.8%, DSVT 1.6%
(FP16: 11.8%, 6.9%, 9.6%, 3.8%). The first target (>=10% at FP4) therefore cannot be met in any configuration.
The rule's 35% NMS-share cutoff never triggers (largest share 9.6%), so per-configuration recalibration of that
cutoff has no effect on these data.

Smoke (experiments/phase_c/2026-11-15-nms-knob-smoke/smoke.json, 10 calibration frames, PP KITTI FP16 and FP4,
diagnostic timing): CPU NMS output is identical to GPU NMS at 0.3/0.5/0.7 on every frame; CPU post-processing is
faster (0.31–0.44 ms) than GPU (0.50–0.69 ms) because 4–8 boxes survive the threshold. The rule's only placement move
(to GPU when head_nms is the FP4 bottleneck) is slower on PP KITTI; it would fire only on PP nuScenes.
