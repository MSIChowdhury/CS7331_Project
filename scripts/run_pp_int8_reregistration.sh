#!/usr/bin/env bash
# Tuned PP INT8 re-registration and re-measurement (STATUS 2026-11-22, Sameer approved). Stops at the first failure.
set -u
A=experiments/phase_a_setup; R=$A/2026-11-22-pp-int8-tuned-registration; LOG=$A/2026-11-22-pp-int8-reregistration.log
step() { echo "$(date -u +%FT%TZ) start $1" >> $LOG; shift; "$@"; s=$?; echo "$(date -u +%FT%TZ) end exit=$s" >> $LOG; [ $s -eq 0 ] || exit $s; }
dock() { docker run --gpus all --rm -e PYTHONPATH=/workspace --shm-size 8g -v "$(pwd)":/workspace -w /workspace bmq:latest \
  bash -c "$1; s=\$?; chown -R 1000:1000 experiments results; exit \$s"; }
[ -f $A/2026-11-22-pp-gemm-tuned-instructions/nuscenes_int8/proof.json ] || step proofs scripts/run_pp_int8_tuned_proofs.sh  # resumable
step proofs-check bash -c "! grep -v 'exit=0' $A/2026-11-22-pp-gemm-tuned-instructions/driver.log | grep -q exit"
grep -q " passed" $A/2026-11-22-pp-gemm-tuned-instructions/full-tests.txt && ! grep -q failed $A/2026-11-22-pp-gemm-tuned-instructions/full-tests.txt || step tests docker run --gpus all --rm -e PYTHONPATH=/workspace -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so --shm-size 8g -v "$(pwd)":/workspace -w /workspace bmq:sparse-int8 bash -c "python -m pytest -q tests > $A/2026-11-22-pp-gemm-tuned-instructions/full-tests.txt 2>&1; s=\$?; chown -R 1000:1000 experiments; exit \$s"
[ -f $A/2026-11-22-pp-gemm-tuned-review/review.json ] || step review dock "python -m scripts.review_pointpillars_gemm_tuned --tests $A/2026-11-22-pp-gemm-tuned-instructions/full-tests.txt \
  --setup-pattern '$A/2026-11-22-pp-{dataset}-gemm-int8-tuned/setup.json' \
  --accuracy-pattern '$A/2026-11-22-pp-{dataset}-gemm-tuned-accuracy/accuracy.json' \
  --proof-root $A/2026-11-22-pp-gemm-tuned-instructions --merged results/csvs/phase_a_tuned_pointpillars_int8_accuracy.csv \
  --output $A/2026-11-22-pp-gemm-tuned-review > $A/2026-11-22-pp-gemm-tuned-review.log 2>&1"
step register dock "python -m scripts.register_pp_int8_tuned --review $A/2026-11-22-pp-gemm-tuned-review/review.json --output $R > $R.log 2>&1"
step phase-b experiments/phase_b/2026-11-22-pp-int8-rerun/run.sh
step traces env INVENTORY=$R/inventory.json scripts/run_trace_jobs.sh experiments/phase_c/2026-11-22-int8-traces/jobs.txt experiments/phase_c/2026-11-22-int8-traces
echo "$(date -u +%FT%TZ) all done" >> $LOG
