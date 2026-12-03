#!/bin/bash
# B traces (STATUS 2026-12-03, pre-registered): PP KITTI point budgets, 3 tiers x 3 controller roles, GPU alone.
# Resumable: a run whose run.json says "passed" is skipped. Log: run_b.log.
cd "$(dirname "$0")/../../.."
B=experiments/phase_c/2026-12-03-point-budget
for TIER in fp16 int8 fp4; do
  GLUE=pinned; [ $TIER = fp4 ] && GLUE=f3
  for ROLE in controller_train controller_validation controller_test; do
    OUT=$B/traces/$TIER-$ROLE
    grep -qs '"status": "passed"' $OUT/run.json && continue
    [ -e $OUT ] && { echo "$(date -u +%FT%TZ) $OUT exists unfinished" >> $B/run_b.log; exit 2; }
    echo "$(date -u +%FT%TZ) start $TIER $ROLE" >> $B/run_b.log
    docker run --gpus all --rm -v "$(pwd)":/workspace -e PYTHONPATH=/workspace -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so \
      -w /workspace --shm-size 8g bmq:sparse-int8 bash -c \
      "python $B/record_budget.py --tier $TIER --role $ROLE --glue $GLUE --output $OUT > $B/log-$TIER-$ROLE.txt 2>&1; s=\$?; chown -R 1000:1000 $B; exit \$s"
    s=$?; echo "$(date -u +%FT%TZ) end $TIER $ROLE exit=$s" >> $B/run_b.log
    [ $s -ne 0 ] && exit 1
  done
done
echo "$(date -u +%FT%TZ) all done" >> $B/run_b.log
