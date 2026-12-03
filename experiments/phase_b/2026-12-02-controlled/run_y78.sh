#!/bin/bash
# Y7/Y8 (STATUS 2026-12-02, pre-registered): SECOND mixed-precision latency x3 and INT8 energy x3, GPU alone, clock
# locked. Each step skipped if its output exists. Log: run_y78.log.
cd "$(dirname "$0")/../../.."
Y=experiments/phase_b/2026-12-02-controlled
I=experiments/phase_b/2026-11-22-implicit-conv
RUN="docker run --rm --gpus all --privileged -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
log() { echo "$(date -u +%FT%TZ) $*" >> $Y/run_y78.log; }
own() { docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$Y >/dev/null 2>&1; }
locked() { echo "nvidia-smi -lgc 2715,2715 >/dev/null && { $1; }; r=\$?; nvidia-smi -rgc >/dev/null; exit \$r"; }
step() {  # name, done-marker, command, extra docker flags
  [ -e "$2" ] && { log "skip $1"; return 0; }
  local s; log "start $1"; $RUN $4 bmq:sparse-int8 bash -c "$(locked "$3")" > $Y/log-$1.txt 2>&1; s=$?; own; log "end $1 exit=$s"; return $s
}
for n in 1 2 3; do
  step y7-s$n $Y/y7-s$n/summary.json "python $I/e2e.py measure --qat --monitor --configs second_kitti --frames 100 \
    --seed $((4000 + 101 * n)) --variants fp16_best int8_best fp4_implicit fp4_mixed --output $Y/y7-s$n" || exit 1
done
for n in 1 2 3; do
  step y8-s$n $Y/y8-s$n/summary.json "python $I/energy.py --qat --int8 --frames 50 --output $Y/y8-s$n" \
    "-v /sys/devices/virtual/powercap:/host-powercap:ro" || exit 1
done
log "all done"
