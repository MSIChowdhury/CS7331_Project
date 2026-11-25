#!/bin/bash
# Top-venue rigor campaign (STATUS 2026-11-25): X2b + X4 training (concurrent; no timing), X3 day A (GPU alone,
# clocks locked), accuracies, E4 per seed, X7, then X3 day B >= 24 h after day A's first session. Log: run_x.log.
# Each step is skipped if its output exists.
cd "$(dirname "$0")/../../.."
B=experiments/phase_b/2026-11-25-best-baselines
I=experiments/phase_b/2026-11-22-implicit-conv
R=experiments/phase_b/2026-11-24-reviewer-revision
C="pointpillars_kitti second_kitti pointpillars_nuscenes dsvt_kitti"
RUN="docker run --rm --gpus all -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
LOCK="--privileged"
log() { echo "$(date -u +%FT%TZ) $*" >> $B/run_x.log; }
own() { docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$B /w/$I /w/$R >/dev/null 2>&1; }
step() {  # name, done-marker, command [extra docker flags]
  [ -e "$2" ] && { log "skip $1"; return 0; }
  local s; log "start $1"; $RUN $4 bmq:sparse-int8 bash -c "$3" > $B/log-$1.txt 2>&1; s=$?; own; log "end $1 exit=$s"; return $s
}
locked() {  # lock the graphics clock for the session, always reset
  echo "nvidia-smi -lgc 2715,2715 >/dev/null && { $1; }; r=\$?; nvidia-smi -rgc >/dev/null; exit \$r"
}
session() {  # day, n, seed
  step x3-day$1-s$2 $B/x3-day$1-s$2/summary.json "$(locked "python $I/e2e.py measure --qat --monitor --frames 100 --seed $3 \
    --variants production_fp16 fp16_best int8_best fp4_f3 fp4_implicit fp4_trt_chain --output $B/x3-day$1-s$2")" "$LOCK" || exit 1
}
# 1. training (concurrent): X2b INT8 fine-tuning, X4 FP4 fine-tuning seeds
( for c in $C; do step x2b-$c $B/int8/$c-ft.pt "python $B/int8_qat.py --config $c" || exit 1; done ) &
( for s in 7332 7333 7334; do for c in $C; do
    step x4-qat-$s-$c $I/qat-seed$s/$c/chain.pt "python $I/qat.py --config $c --seed $s" || exit 1; done; done ) &
wait
for c in $C; do [ -e $B/int8/$c-ft.pt ] || { log "missing x2b $c"; exit 1; }; done
for s in 7332 7333 7334; do for c in $C; do [ -e $I/qat-seed$s/$c/chain.pt ] || { log "missing x4 $s $c"; exit 1; }; done; done
# 2. X3 day A
[ -e $B/x3-dayA.start ] || date -u +%s > $B/x3-dayA.start
for n in 1 2 3; do session A $n $((1000 + 101 * n)); log "idle 600"; sleep 600; done
# 3. accuracies (full validation), E4 per seed, X7
for c in $C; do
  step acc-fp16_best-$c $B/accuracy-fp16_best/$c/accuracy.json "python $I/e2e.py accuracy --variant fp16_best --config $c --output $B/accuracy-fp16_best/$c"
  step acc-int8_ptq-$c $B/accuracy-int8_ptq/$c/accuracy.json "python $I/e2e.py accuracy --variant int8_best --int8-ptq --config $c --output $B/accuracy-int8_ptq/$c"
  step acc-int8_best-$c $B/accuracy-int8_best/$c/accuracy.json "python $I/e2e.py accuracy --variant int8_best --config $c --output $B/accuracy-int8_best/$c"
  for s in 7332 7333 7334; do
    step acc-qat-$s-$c $I/accuracy-qat-seed$s/$c/accuracy.json "python $I/e2e.py accuracy --qat --qat-dir qat-seed$s --config $c --output $I/accuracy-qat-seed$s/$c"
  done
done
for s in 7332 7333 7334; do
  step e4-seed$s $R/e4_select-seed$s.json "python $R/e4_select.py --qat-dir qat-seed$s --output e4_select-seed$s.json"
done
step x7 $B/x7/kernels.json "python $R/profile_kernels.py --best --output $B/x7"
# 4. X3 day B, >= 24 h after day A's first session
wait_s=$(( $(cat $B/x3-dayA.start) + 86400 - $(date -u +%s) ))
[ $wait_s -gt 0 ] && { log "waiting $wait_s s for day B"; sleep $wait_s; }
for n in 1 2 3; do session B $n $((1303 + 101 * n)); [ $n -lt 3 ] && { log "idle 600"; sleep 600; }; done
log "all done"
