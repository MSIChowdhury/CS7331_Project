#!/bin/bash
# A4 (STATUS 2026-12-04, pre-registered): reruns with rustdesk stopped. Usage: run_a4.sh dayA | mid | dayB
# dayA/dayB: X3h sessions. mid: Y1b x3, Y1c x3, A2 (y1b + CUTLASS), G1, G2. Each step skipped if its output exists.
# Clock locked per step, GPU process list logged before and after. Log: run_a4.log.
cd "$(dirname "$0")/../../../.."
H=experiments/phase_b/2026-12-03-iiswc/a4-headless
I=experiments/phase_b/2026-11-22-implicit-conv
Y=experiments/phase_b/2026-12-02-controlled
A=experiments/phase_b/2026-12-03-iiswc/a2-cutlass
RUN="docker run --rm --gpus all --privileged -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
V6="production_fp16 fp16_best int8_best fp4_f3 fp4_implicit fp4_trt_chain"
V4="production_fp16 fp16_best int8_best fp4_implicit"
log() { echo "$(date -u +%FT%TZ) $*" >> $H/run_a4.log; }
gpu() { log "gpu processes: $(docker run --rm --gpus all --pid=host --entrypoint nvidia-smi bmq:sparse-int8 2>/dev/null | sed -n '/=====/,$p' | grep -E ' (G|C|C\+G) ' | awk '{print $5, $7, $8}' | tr '\n' ';')"; }
own() { docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$H >/dev/null 2>&1; }
locked() { echo "nvidia-smi -lgc $1,$1 >/dev/null && { $2; }; r=\$?; nvidia-smi -rgc >/dev/null; exit \$r"; }
step() {  # name, done-marker, command [image]
  [ -e "$2" ] && { log "skip $1"; return 0; }
  local s; gpu; log "start $1"; $RUN ${4:-bmq:sparse-int8} bash -c "$3" > $H/log-$1.txt 2>&1; s=$?; own; log "end $1 exit=$s"; gpu; return $s
}
ondesk() { docker run --rm --gpus all --pid=host --entrypoint nvidia-smi bmq:sparse-int8 2>/dev/null | grep -q rustdesk; }
session() {  # day, n, seed. Day-B rerun (2026-12-06): wait until rustdesk is off the GPU; flag a session if it appears
  [ "$1" = C ] || while ondesk; do log "rustdesk on the GPU; waiting"; sleep 60; done  # no gate on day C (user 2026-12-07)
  step x3h-day$1-s$2 $H/x3h-day$1-s$2/summary.json "$(locked 2715 "python $I/e2e.py measure --qat --monitor --frames 100 --seed $3 \
    --variants $V6 --output $H/x3h-day$1-s$2")" || exit 1
  [ "$1" = C ] || { ondesk && log "CONTAMINATED x3h-day$1-s$2: rustdesk on the GPU after the session"; }
}
case "$1" in
dayA)
  [ -e $H/x3h-dayA.start ] || date -u +%s > $H/x3h-dayA.start
  for n in 1 2 3; do session A $n $((5000 + 101 * n)); [ $n -lt 3 ] && { log "idle 600"; sleep 600; }; done ;;
dayB)
  wait_s=$(( $(cat $H/x3h-dayA.start) + 86400 - $(date -u +%s) ))
  [ $wait_s -gt 0 ] && { log "waiting $wait_s s for day B"; sleep $wait_s; }
  for n in 1 2 3; do session B $n $((5303 + 101 * n)); [ $n -lt 3 ] && { log "idle 600"; sleep 600; }; done ;;
dayC)  # review response (2026-12-07): a third day, seeds 5707/5808/5909, same gate as the day-B rerun was dropped by the user
  for n in 1 2 3; do session C $n $((5606 + 101 * n)); [ $n -lt 3 ] && { log "idle 600"; sleep 600; }; done ;;
mid)
  for n in 1 2 3; do step y1b-run$n $H/y1b-run$n/bench.json "$(locked 2715 "python $Y/y1_bench.py --seed $((6000 + n)) --output $H/y1b-run$n")" || exit 1; done
  step a2-y1b $H/a2/y1b-same/bench.json "mkdir -p $H/a2 && $(locked 2715 "python $Y/y1_bench.py --seed 7331 --output $H/a2/y1b-same")" || exit 1
  step a2-cutlass $H/a2/cutlass.json "export PYTHONPATH=/workspace:/opt/cutlass49/examples/python/CuTeDSL:/opt/cutlass49/examples/python/CuTeDSL/cute; \
    $(locked 2715 "python $A/a2_cutlass.py $A/shapes.json $H/a2/cutlass.json")" bmq:cutlass49 || exit 1
  step a2-pack $H/a2/pack.json "$(locked 2715 "python $A/a2_pack.py $A/shapes.json $H/a2/pack.json")" || exit 1
  for n in 1 2 3; do
    step y1c-s$n $H/y1c-s$n/summary.json "$(locked 2715 "python $I/e2e.py measure --qat --monitor --frames 100 --seed $((6100 + 101 * n)) \
      --variants fp16_best int8_best int8_packed fp4_implicit --output $H/y1c-s$n")" || exit 1
    log "idle 600"; sleep 600
  done
  step g1-cold $H/g1-cold/summary.json "$(locked 2715 "python $I/e2e.py measure --qat --monitor --frames 100 --seed 6026 --cold 20 --variants $V4 --output $H/g1-cold")" || exit 1
  log "idle 300"; sleep 300
  step g2-1500mhz $H/g2-1500mhz/summary.json "$(locked 1500 "python $I/e2e.py measure --qat --monitor --frames 100 --seed 6027 --variants $V4 --output $H/g2-1500mhz")" || exit 1 ;;
*) echo "usage: $0 dayA|mid|dayB|dayC"; exit 2 ;;
esac
log "$1 done"
