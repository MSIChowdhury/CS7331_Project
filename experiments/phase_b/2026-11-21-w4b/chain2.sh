#!/usr/bin/env bash
# GPU chain 2 (2026-11-22): W4b checks and timing, W4c accuracy and timing. Sequential.
set -u
run() { docker run --gpus all --rm -e PYTHONPATH=/workspace -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so --shm-size 8g \
  -v "$(pwd)":/workspace -w /workspace bmq:sparse-int8 bash -c "$1; s=\$?; chown -R 1000:1000 experiments; exit \$s"; echo "$(date -u +%FT%TZ) $2 exit=$?"; }
W=experiments/phase_b/2026-11-21-w4b; C=experiments/phase_b/2026-11-22-dsvt-production-fp4
rm -rf $W/check
run "python -m scripts.fused_e2e check --packer f4 --epilogue --output $W/check > $W/check.log 2>&1" "w4b detections"
run "python $W/prof.py > $W/prof.txt 2>&1" "w4b profile"
run "python -m scripts.fused_e2e measure --f4 --configs second_kitti --output $W/measure > $W/measure.log 2>&1" "w4b measure"
run "python -m scripts.dsvt_production_fp4 accuracy --output $C/accuracy > $C/accuracy.log 2>&1" "w4c accuracy"
run "python -m scripts.dsvt_production_fp4 measure --output $C/measure > $C/measure.log 2>&1" "w4c measure"
