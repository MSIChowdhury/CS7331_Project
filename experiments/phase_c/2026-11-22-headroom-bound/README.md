# C1 — controller headroom bound across all configurations (STATUS 2026-11-22; descriptive)

`bound.py` → `bound.txt`, `bound.json` (CPU, existing controller_test traces: PP KITTI 5 tiers x 500 frames with the
R6 INT8 traces and F3 FP4; SECOND / PP nuScenes / DSVT FP16 and F3 FP4 x 100 frames). Headroom = best static setting
vs per-frame hindsight best, among accuracy-eligible settings; frame-bootstrap 95% CI.

Measured BEFORE its claim was registered (process slip), so it is reported as descriptive, not as a pre-registered
test. The plan's wording "at most 1% everywhere" fails on DSVT FP4: 1.33% [0.88, 1.67]. What holds in all 11 cells:
headroom < the NMS/postprocess share at the fixed setting (largest ratio DSVT FP4, 1.33 of 1.5%). Max elsewhere 0.62%.
Caveat: the hindsight oracle takes a per-frame minimum over separately measured settings, so measurement noise biases
headroom upward; the numbers are upper bounds on what a controller could recover.
