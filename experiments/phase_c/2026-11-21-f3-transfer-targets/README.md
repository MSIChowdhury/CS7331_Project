# Transfer targets for R2-R4 (STATUS 2026-11-20 pre-registration)

Symlinks only. One directory per target so `scripts/run_transfer.py --target-traces/--target-calibration/--target-tuning`
can point here without picking up the PP KITTI source (`2026-11-21-f3-traces/pointpillars_kitti` would otherwise be
read as a target). FP4 test, calibration and tuning runs: F3 glue (`../2026-11-21-f3-traces/`). FP16 test: the original
production-engine traces (`../2026-11-19-transfer-traces/`, untouched by the glue); FP16 calibration: new (item 6).
