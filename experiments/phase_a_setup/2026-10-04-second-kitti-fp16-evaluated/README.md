# SECOND/KITTI native FP16 baseline

All 3,769 official KITTI validation frames completed. Labels never enter
inference; both sparse 3D and dense 2D backbones are CUDA FP16, VFE/head FP32.
Weights/configs and all 15,076 input files are verified. Upstream spconv
checkpoint layout conversion loads every state entry strictly. TF32 is off.

Car moderate strict 3D AP_R11: **78.6033%**, versus published **78.62%**.
Difference: **-0.0167 percentage points**. Car/Pedestrian/Cyclist moderate
strict AP_R40: 81.5882 / 51.1506 / 66.7391%.

The pinned published checkpoint is used; no training, validation tuning,
latency/energy benchmark or E1-E4 Observation is claimed. All 18 per-class/
difficulty ResultRows and native evaluator text are preserved. Prediction and
ground-truth caches stay ignored; accuracy.json stores their SHA-256.

Reproduce in Docker:

    python -m scripts.evaluate_second_kitti --backbone-precision fp16 --output <new-directory>
