# R2-R4 — transfer on F3 FP4 traces (STATUS 2026-11-20, commit aeace94)

Source: R1 (`../2026-11-21-f3-controller-evaluation`, its inputs). Targets: `../2026-11-21-f3-transfer-targets/`
(SECOND, PP nuScenes, DSVT; same 100 test frames as T). `after_phase_b.sh` ran the GPU steps (logs `*.log`);
`latency.py`, `scorecard.py` → `scorecard.txt` (seed-mean mAP and latency vs the best static and the best
accuracy-admissible static). nuScenes calibration accuracy: `scripts/score_calibration_nuscenes.py`.

- `zero_shot/` (R2, FP4): T1 holds, 0 accuracy / lookup / deadline violations in 60 runs. Fixed +0.33/+0.86/+0.40%
  and rule +0.34/+0.87/+0.44% vs the best static (DSVT/nuScenes/SECOND): holds.
- `target_calibrated/` (R3, FP16 and FP4): references chosen on each target's calibration split: cpu@0.3 (SECOND,
  DSVT), gpu@0.3 (PP nuScenes). PP nuScenes fixed held-out mAP 36.08 vs 17.60 for KITTI-calibrated cpu@0.5 at FP16
  (+18.5) and 27.50 vs 13.94 at FP4 (+13.6): >= 10 holds. 0 accuracy violations in 120 groups: holds. SECOND also
  gains +2.95 (FP16) / +5.41 (FP4) mAP, DSVT +0.18 / +0.98.
- `target_tuned/` (R4, FP4): table Q within 1% of the best admissible static on all three (+0.48/+0.16/+0.65%), but
  kernel Q is not (DSVT +1.04%, SECOND +2.53%; nuScenes +0.59%): R4 falsified as stated (kernel Q). 0 violations.
  Tuning on 100 target frames did not help kernel Q (target-calibrated untuned: +0.64% / +2.18%).
