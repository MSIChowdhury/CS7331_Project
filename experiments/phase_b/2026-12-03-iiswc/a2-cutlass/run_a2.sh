#!/bin/bash
# A2 (STATUS 2026-12-03, pre-registered): same session, clock locked at 2715 MHz: our packed FP4 chains (y1_bench.py,
# seed 7331), then CUTLASS 4.9 per layer. Log: run_a2.log (with the GPU process list before and after).
cd "$(dirname "$0")/../../../.."
A=experiments/phase_b/2026-12-03-iiswc/a2-cutlass
RUN="docker run --rm --gpus all -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
log() { echo "$(date -u +%FT%TZ) $*" >> $A/run_a2.log; }
gpu() { log "gpu processes: $(docker run --rm --gpus all --pid=host --entrypoint nvidia-smi bmq:sparse-int8 2>/dev/null | sed -n '/=====/,$p' | grep -E ' (G|C|C\+G) ' | awk '{print $5, $7, $8}' | tr '\n' ';')"; }
own() { docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$A >/dev/null 2>&1; }
docker run --rm --gpus all --privileged bmq:sparse-int8 nvidia-smi -lgc 2715,2715 >/dev/null && log "clock locked" || { log "lock failed"; exit 1; }
gpu
[ -e $A/y1b-same/bench.json ] || { log "start y1b"; $RUN bmq:sparse-int8 python experiments/phase_b/2026-12-02-controlled/y1_bench.py --seed 7331 --output $A/y1b-same > $A/log-y1b.txt 2>&1; log "end y1b exit=$?"; }
[ -e $A/cutlass.json ] || { log "start cutlass"; $RUN -e PYTHONPATH=/opt/cutlass49/examples/python/CuTeDSL:/opt/cutlass49/examples/python/CuTeDSL/cute bmq:cutlass49 python $A/a2_cutlass.py $A/shapes.json $A/cutlass.json > $A/log-cutlass.txt 2>&1; log "end cutlass exit=$?"; }
gpu
docker run --rm --gpus all --privileged bmq:sparse-int8 nvidia-smi -rgc >/dev/null; log "clock reset"
own
