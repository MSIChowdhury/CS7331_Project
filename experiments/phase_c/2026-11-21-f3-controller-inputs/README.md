# R1 inputs (STATUS 2026-11-20, F3 trace reruns)

Symlinks only, so `scripts/run_controllers.py --traces traces --calibration calibration` runs unchanged: FP4 roles and
calibration point at the F3-glue reruns (`../2026-11-21-f3-traces/pointpillars_kitti/`); FP16/BF16/FP8/INT8 point at
the original runs (production engines or tiers the F3 glue does not touch). `phase_b_summary.json` (written after the
Phase B F3 rerun) is the November PP KITTI summary with the FP4 bottleneck taken from the F3 rerun, for the rule.
