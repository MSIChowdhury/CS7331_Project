#!/bin/bash
# Clean rerun (STATUS 2026-12-07, pre-registered): the B point-budget traces (9 runs) and the N2 traces (4 runs) of
# 2026-12-03, which ran with rustdesk on the GPU. Same recorders, flags and frames; new folders; each run waits until
# rustdesk is off the GPU and is flagged CONTAMINATED if it is on afterwards. Then the original scorers, unchanged
# apart from their folder. Resumable (passed runs are skipped). Log: run_clean.log.
cd "$(dirname "$0")/../../.."
B=experiments/phase_c/2026-12-07-point-budget-clean
N=experiments/phase_c/2026-12-07-precision-invariance-clean
LOG=$B/run_clean.log
log() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
ondesk() { docker run --rm --gpus all --pid=host --entrypoint nvidia-smi bmq:sparse-int8 2>/dev/null | grep -q rustdesk; }
waitdesk() { while ondesk; do log "rustdesk on the GPU; waiting"; sleep 60; done; }
gpu() { log "gpu processes: $(docker run --rm --gpus all --pid=host --entrypoint nvidia-smi bmq:sparse-int8 2>/dev/null | sed -n '/=====/,$p' | grep -E ' (G|C|C\+G) ' | awk '{print $5, $7, $8}' | tr '\n' ';')"; }
after() { gpu; ondesk && log "CONTAMINATED $1: rustdesk on the GPU after the run"; }
for TIER in fp16 int8 fp4; do
  GLUE=pinned; [ $TIER = fp4 ] && GLUE=f3
  for ROLE in controller_train controller_validation controller_test; do
    OUT=$B/traces/$TIER-$ROLE
    grep -qs '"status": "passed"' $OUT/run.json && continue
    [ -e $OUT ] && { log "$OUT exists unfinished"; exit 2; }
    waitdesk; gpu; log "start B $TIER $ROLE"
    docker run --gpus all --rm -v "$(pwd)":/workspace -e PYTHONPATH=/workspace -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so \
      -w /workspace --shm-size 8g bmq:sparse-int8 bash -c \
      "python $B/record_budget.py --tier $TIER --role $ROLE --glue $GLUE --output $OUT > $B/log-$TIER-$ROLE.txt 2>&1; s=\$?; chown -R 1000:1000 $B; exit \$s"
    s=$?; log "end B $TIER $ROLE exit=$s"; after "B $TIER $ROLE"; [ $s -ne 0 ] && exit 1
  done
done
while read -r line; do
  [ -z "$line" ] || [ "${line:0:1}" = "#" ] && continue
  echo "$line" > $N/job_one.txt
  waitdesk; gpu; log "start N2 $line"
  scripts/run_trace_jobs.sh $N/job_one.txt $N/n2_traces; s=$?
  log "end N2 $line exit=$s"; after "N2 $line"; [ $s -ne 0 ] && exit 1
done < $N/jobs_n2.txt
cp $N/jobs_n2.txt $N/n2_traces/jobs.txt; rm -f $N/job_one.txt
# scoring, as on 2026-12-03
CPU="docker run --rm -v $(pwd):/workspace -w /workspace -e PYTHONPATH=/workspace"
$CPU --gpus all bmq:sparse-int8 python $B/b_accuracy.py tp > $B/b_accuracy.log 2>&1 || { log "b_accuracy tp failed"; exit 1; }
$CPU bmq:sparse-int8 python $B/b_eval.py > $B/b_eval.log 2>&1 && $CPU bmq:sparse-int8 python $B/b_eval.py 5 10 > $B/b_eval_explore.log 2>&1 || { log "b_eval failed"; exit 1; }
$CPU --gpus all bmq:sparse-int8 python $B/b_accuracy.py policies > $B/b_policies.log 2>&1 && \
  $CPU --gpus all bmq:sparse-int8 python $B/b_accuracy.py policies _explore >> $B/b_policies.log 2>&1 || { log "b_accuracy policies failed"; exit 1; }
$CPU bmq:sparse-int8 python $N/n2_analysis.py > $N/n2_analysis.log 2>&1 || { log "n2_analysis failed"; exit 1; }
docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$B /w/$N >/dev/null 2>&1
log "all done"
