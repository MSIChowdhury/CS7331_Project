# R6 controller — PP KITTI controllers with re-measured tuned-INT8 traces (STATUS 2026-11-22)

`python -m scripts.run_controllers --traces ../2026-11-22-int8-controller-inputs/traces --calibration
../2026-11-22-int8-controller-inputs/calibration --phase-b ../2026-11-22-int8-controller-inputs/phase_b_summary.json`
(R1 protocol, 5 seeds); then `scripts/score_policy_accuracy.py --traces ../2026-11-22-int8-controller-inputs/traces`
(GPU) → `accuracy.csv`, `score.log`. Inputs are R1's except INT8 (all roles and calibration re-traced).

Claim holds: 0 accuracy violations in 175 labeled groups, 0 lookup and 0 deadline violations. INT8 fixed CPU@0.5:
6.755 ms (was 6.490; more boxes reach NMS). INT8 policy means vs fixed: rule +0.03%, table Q +1.46%, kernel Q +4.55%
(R1: +0.04 / +1.11 / +5.34). Validation grid now picks kernel sigma 1.0, k 10 (R1: 0.5, 25); table epsilon 0.02.
Ranking unchanged. T3 is not re-rendered (it stays the pinned 2026-11-17 evaluation; caption says so).
