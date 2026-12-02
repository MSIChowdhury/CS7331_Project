#!/bin/bash
# Y campaign (STATUS 2026-12-02, pre-registered): untimed work first (Y5 widened-grid fine-tuning, Y1d and Y3
# accuracies, concurrent), then Y5 accuracy re-scores, then timed work with the GPU alone and the clock locked
# (Y1b chain bench x3, Y1c frame sessions x3, Y2 kernel profile x3 and energy x3). Each step is skipped if its output
# exists. Log: run_y.log.
cd "$(dirname "$0")/../../.."
Y=experiments/phase_b/2026-12-02-controlled
B=experiments/phase_b/2026-11-25-best-baselines
I=experiments/phase_b/2026-11-22-implicit-conv
R=experiments/phase_b/2026-11-24-reviewer-revision
C="pointpillars_kitti second_kitti pointpillars_nuscenes dsvt_kitti"
RUN="docker run --rm --gpus all -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
LOCK="--privileged"
log() { echo "$(date -u +%FT%TZ) $*" >> $Y/run_y.log; }
own() { docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$Y /w/$B /w/$I >/dev/null 2>&1; }
step() {  # name, done-marker, command [extra docker flags]
  [ -e "$2" ] && { log "skip $1"; return 0; }
  local s; log "start $1"; $RUN $4 bmq:sparse-int8 bash -c "$3" > $Y/log-$1.txt 2>&1; s=$?; own; log "end $1 exit=$s"; return $s
}
locked() { echo "nvidia-smi -lgc 2715,2715 >/dev/null && { $1; }; r=\$?; nvidia-smi -rgc >/dev/null; exit \$r"; }
D3="backbone_3d"; S1="backbone_3d.conv_input backbone_3d.conv1"; S4="backbone_3d.conv4 backbone_3d.conv_out"
# 1. untimed, three concurrent lanes
( for s in 7331 7332 7333 7334; do for c in $C; do
    step y5-fp4-$s-$c $I/qat-hi-s$s/$c/chain.pt "python $I/qat.py --config $c --seed $s --lrs 1e-3 3e-3 --output $I/qat-hi-s$s/$c" || exit 1
  done; done ) &
( for c in $C; do step y5-int8-$c $B/int8/$c-ft-y5hi.pt "python $B/int8_qat.py --config $c --lrs 1e-3 3e-3 --tag=-y5hi"  # was "--tag -y5hi" (argparse exit 2); the INT8 lane was rerun via run_y5_int8.sh || exit 1; done ) &
( step y1-check $Y/y1-check/check.json "python $Y/y1_check.py --output $Y/y1-check"
  for c in $C; do step y1d-$c $Y/accuracy-int8_packed/$c/accuracy.json "python $I/e2e.py accuracy --variant int8_packed --config $c --output $Y/accuracy-int8_packed/$c"; done
  for g in "$D3" "$S1" backbone_3d.conv2 backbone_3d.conv3 "$S4" backbone_2d.blocks backbone_2d.deblocks "backbone_3d backbone_2d.blocks backbone_2d.deblocks"; do
    n=$(echo $g | tr ' ' '+'); step y3-$n $Y/y3/$n/accuracy.json "python $I/e2e.py accuracy --qat --config second_kitti --fp16-groups $g --output $Y/y3/$n"
  done ) &
wait
# 2. Y5 re-scores where the widened grid changed the pick
docker run --rm -v "$(pwd)":/w -w /w -e PYTHONPATH=/w bmq:latest python $Y/y5_select.py | grep -E "^(fp4|int8) " > $Y/y5_jobs.txt 2>> $Y/run_y.log || { log "y5 select failed"; exit 1; }
own; log "y5 jobs: $(wc -l < $Y/y5_jobs.txt)"
while read kind a b; do
  if [ "$kind" = fp4 ]; then step y5acc-$a-$b $I/accuracy-$a/$b/accuracy.json "python $I/e2e.py accuracy --qat --qat-dir $a --config $b --output $I/accuracy-$a/$b"
  else step y5acc-int8-$a $Y/accuracy-int8_y5hi/$a/accuracy.json "python $I/e2e.py accuracy --variant int8_best --int8-tag -y5hi --config $a --output $Y/accuracy-int8_y5hi/$a"; fi
done < $Y/y5_jobs.txt
# 3. timed, GPU alone, clock locked
for n in 1 2 3; do step y1b-run$n $Y/y1b-run$n/bench.json "$(locked "python $Y/y1_bench.py --seed $((2000 + n)) --output $Y/y1b-run$n")" "$LOCK" || exit 1; done
for n in 1 2 3; do
  step y1c-s$n $Y/y1c-s$n/summary.json "$(locked "python $I/e2e.py measure --qat --monitor --frames 100 --seed $((3000 + 101 * n)) \
    --variants fp16_best int8_best int8_packed fp4_implicit --output $Y/y1c-s$n")" "$LOCK" || exit 1
  log "idle 600"; sleep 600
done
for n in 1 2 3; do
  step y2-x7-s$n $Y/y2-x7-s$n/kernels.json "$(locked "python $R/profile_kernels.py --best --output $Y/y2-x7-s$n")" "$LOCK" || exit 1
  step y2-energy-s$n $Y/y2-energy-s$n/summary.json "$(locked "python $I/energy.py --qat --frames 50 --output $Y/y2-energy-s$n")" \
    "$LOCK -v /sys/devices/virtual/powercap:/host-powercap:ro" || exit 1
done
log "all done"
