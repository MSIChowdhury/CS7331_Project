#!/bin/bash
# Second-review measurements E1, E2, E1b, E4 (registered in STATUS 2026-11-24), sequential on an otherwise idle GPU.
# Each step is skipped if its output exists. Log: run_e.log
cd "$(dirname "$0")/../../.."
D=experiments/phase_b/2026-11-24-reviewer-revision
I=experiments/phase_b/2026-11-22-implicit-conv
RUN="docker run --rm --gpus all -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
log() { echo "$(date -u +%FT%TZ) $*" >> $D/run_e.log; }
own() { docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$D /w/$I >/dev/null 2>&1; }
step() {  # name, done-marker, command
  [ -e "$2" ] && { log "skip $1"; return 0; }
  log "start $1"; $RUN bmq:sparse-int8 bash -c "$3" > $D/log-$1.txt 2>&1; s=$?; own; log "end $1 exit=$s"; return $s
}
step e4 $D/e4_select.json "python $D/e4_select.py" || exit 1
step e1b $D/e1b/kernels.json "python $D/profile_kernels.py --output $D/e1b" || exit 1
for s in 1 2 3; do
  step e1-session$s $D/e1-session$s/summary.json \
    "python $I/e2e.py measure --qat --monitor --frames 50 --seed $((s * 101 + 404)) --variants production_fp16 fp4_implicit fp4_trt_chain --output $D/e1-session$s" || exit 1
  log "idle 600"; sleep 600
done
step e2 $D/e2/summary.json \
  "python $I/e2e.py measure --qat --monitor --frames 50 --seed 808 --variants production_fp16 fp4_implicit --stages --output $D/e2" || exit 1
log "all done"
