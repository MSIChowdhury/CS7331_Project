# T — zero-shot transfer of the PP KITTI controllers, 2026-11-19

Claims pre-declared in STATUS.md (commit b18a5ee). Traces: `experiments/phase_c/2026-11-19-transfer-traces/`
(`scripts/run_transfer_traces.sh`; 100 controller_test frames per target and tier, all six runs exit 0).
`transfer/`: `python -m scripts.run_transfer` (results.csv, policy_settings.json, run.json) and
`python -m scripts.score_transfer_accuracy` (accuracy.csv, score.log). 5 seeds.

T1 (safety) holds: 0 accuracy violations in 120 policy groups.

T2 (latency within 1% of the best of the six statics, overhead included), seed-mean:

| Config/tier | best static | fixed | rule | table Q | kernel Q |
|---|---|---|---|---|---|
| SECOND FP16 | cpu@0.7 | +0.54% | +0.57% | **+1.32%** | **+4.62%** |
| SECOND FP4 | cpu@0.5 | +0.00% | +0.01% | +0.38% | **+1.40%** |
| PP nuScenes FP16 | gpu@0.7 | +0.73% | +0.74% | **+1.32%** | **+1.24%** |
| PP nuScenes FP4 | gpu@0.7 | +0.66% | +0.67% | **+1.24%** | **+1.07%** |
| DSVT FP16 | cpu@0.7 | +0.34% | +0.35% | +0.82% | +0.98% |
| DSVT FP4 | cpu@0.7 | +0.08% | +0.09% | +0.29% | +0.35% |

Fixed and rule pass everywhere; table Q fails 3 cells against its prediction; kernel Q fails 4 (allowed for frames
under ~30 ms, but PP nuScenes FP4 at ~35 ms also fails). Not pre-declared, context only: the best static is usually a
threshold-0.7 setting that itself violates accuracy (−5 to −14 mAP); against the best accuracy-admissible static,
fixed/rule are within 0.32%, table Q within 0.90% and kernel Q fails only SECOND (FP16 +4.06%, FP4 +1.40%). The rule
never switches on any target (its PP KITTI faster placement, CPU, is already the fixed setting).

T3 (descriptive), mAP of fixed cpu@0.5 vs OpenPCDet default gpu@0.1: DSVT 55.24 vs 56.22 (FP16), 53.24 vs 55.39 (FP4);
SECOND 54.12 vs 57.06, 43.55 vs 50.41; PP nuScenes 17.60 vs 45.80 (NDS 28.97 vs 57.31), 13.94 vs 38.93. The
KITTI-calibrated threshold 0.5 is a poor operating point on nuScenes, so T1's "no worse than fixed" is a weak bar
there; table Q's exploration lands above fixed (24.1 / 19.5 mAP). 100 frames per target; KITTI AP_R40 moderate.
