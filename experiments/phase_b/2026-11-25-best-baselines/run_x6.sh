#!/bin/bash
# X6 sweeps on an idle GPU: waits until run_x.sh reaches its day-B wait, then 3 runs 10 min apart and the check.
cd "$(dirname "$0")/../../.."
B=experiments/phase_b/2026-11-25-best-baselines
RUN="docker run --rm --gpus all -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
until grep -q "waiting .* for day B\|start x3-dayB" $B/run_x.log 2>/dev/null; do sleep 300; done
grep -q "start x3-dayB" $B/run_x.log && { echo "day B already started; not timing X6 concurrently" >> $B/run_x.log; exit 1; }
left=$(( $(cat $B/x3-dayA.start) + 86400 - $(date -u +%s) ))
[ $left -lt 7200 ] && { echo "$(date -u +%FT%TZ) x6 skipped: only $left s before day B" >> $B/run_x.log; exit 1; }
for i in 1 2 3; do
  [ -e $B/x6-run$i.json ] || { echo "$(date -u +%FT%TZ) start x6-run$i" >> $B/run_x.log
    $RUN bmq:sparse-int8 python $B/x6.py sweep --output $B/x6-run$i.json > $B/log-x6-run$i.txt 2>&1
    echo "$(date -u +%FT%TZ) end x6-run$i exit=$?" >> $B/run_x.log; }
  sleep 600
done
docker run --rm -v "$(pwd)":/w -w /w -e PYTHONPATH=/w bmq:latest bash -c "python $B/x6.py check --runs $B/x6-run1.json $B/x6-run2.json $B/x6-run3.json; chown -R $(id -u):$(id -g) /w/$B" > $B/log-x6-check.txt 2>&1
echo "$(date -u +%FT%TZ) x6 checked" >> $B/run_x.log
