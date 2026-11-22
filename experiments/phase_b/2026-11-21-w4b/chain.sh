#!/usr/bin/env bash
# GPU chain 2026-11-22: W3b-ext (both datasets), W4b step A checks, W4c accuracy. Sequential; logs beside outputs.
set -u
S=experiments/phase_a_setup/2026-11-21-pp-int8-scale-search
run() { docker run --gpus all --rm -e PYTHONPATH=/workspace -e LD_PRELOAD=${PRELOAD:-} --shm-size 8g \
  -v "$(pwd)":/workspace -w /workspace "$1" bash -c "$2; s=\$?; chown -R 1000:1000 experiments; exit \$s"; echo "$(date -u +%FT%TZ) $3 exit=$?"; }
for d in kitti nuscenes; do
  run bmq:latest "python -m scripts.tune_pp_int8_scales --dataset $d --init $S/$d/search.json --alphas 2.0 2.8 4.0 5.6 8.0 --output $S/$d-ext > $S/$d-ext.log 2>&1" "w3b-ext search $d"
  run bmq:latest "python -m scripts.diagnose_pp_int8_blocks --setup experiments/phase_a_setup/2026-10-05-pp-$d-gemm-int8/setup.json --tuned $S/$d-ext/search.json --variants int8 --output $S/$d-ext-fullval > $S/$d-ext-fullval.log 2>&1" "w3b-ext fullval $d"
done
W=experiments/phase_b/2026-11-21-w4b
export PRELOAD=/usr/local/cuda/lib64/libnvrtc.so
run bmq:sparse-int8 "python $W/check_operands.py > $W/check_operands.txt 2>&1" "w4b operands"
run bmq:sparse-int8 "python -m scripts.fused_e2e check --packer f4 --epilogue --output $W/check > $W/check.log 2>&1" "w4b detections"
C=experiments/phase_b/2026-11-22-dsvt-production-fp4
run bmq:sparse-int8 "python -m scripts.dsvt_production_fp4 accuracy --limit 20 --output $C/smoke > $C-smoke.log 2>&1" "w4c smoke"
