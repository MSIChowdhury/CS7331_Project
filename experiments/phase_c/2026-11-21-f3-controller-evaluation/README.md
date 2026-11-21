# R1 — PP KITTI controller evaluation with F3 FP4 traces (STATUS 2026-11-20, commit aeace94)

`python -m scripts.run_controllers --traces ../2026-11-21-f3-controller-inputs/traces --calibration
../2026-11-21-f3-controller-inputs/calibration --phase-b ../2026-11-21-f3-controller-inputs/phase_b_summary.json`
(2026-11-17 protocol, 5 seeds); accuracy `scripts/score_policy_accuracy.py` → `accuracy.csv`, `score.log`
(the first scoring attempt ran without a GPU; rerun with `--gpus all`).

R1 holds: 0 accuracy violations in 175 labeled groups, 0 lookup and 0 deadline violations; FP4 per-frame hindsight
headroom 0.20% (500 test frames, `../2026-11-21-f3-cotenant/headroom.txt`). FP4 policy means: fixed 7.68 ms, rule
+0.03%, table Q +1.19%, kernel Q +4.92% (were 12.08 ms / +0.02 / +0.96 / +3.01 on the pinned glue).
Protocol note: the validation grid now picks kernel sigma 0.5 (was 1.0) and table epsilon 0.02 (was 0.05), since
validation sees the faster FP4 tier; FP16-row policy numbers move slightly with it (table Q +1.58% → +1.39%).
