#!/bin/bash
# A5 (STATUS 2026-12-03, pre-registered): Nsight Compute --set full on one call of every chain, 4 kernels x 4 configs,
# then the CUTLASS conv per unique layer. Clock locked at 2715 MHz (ncu also locks to base by default; we pass
# --clock-control none so the locked clock holds). Log: run_a5.log.
# Headless rerun (2026-12-07): same commands into headless/, waits until rustdesk is off the GPU before each profile.
cd "$(dirname "$0")/../../../.."
S=experiments/phase_b/2026-12-03-iiswc/a5-kernel
K=$S/headless; mkdir -p $K
RUN="docker run --rm --gpus all --privileged -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
NCU="ncu --profile-from-start off --set full --clock-control none --page raw --csv"
log() { echo "$(date -u +%FT%TZ) $*" >> $K/run_a5.log; }
ondesk() { docker run --rm --gpus all --pid=host --entrypoint nvidia-smi bmq:sparse-int8 2>/dev/null | grep -q rustdesk; }
waitdesk() { while ondesk; do log "rustdesk on the GPU; waiting"; sleep 60; done; }
own() { docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$K >/dev/null 2>&1; }
docker run --rm --gpus all --privileged bmq:sparse-int8 nvidia-smi -lgc 2715,2715 >/dev/null && log "clock locked" || exit 1
for c in pointpillars_kitti second_kitti pointpillars_nuscenes dsvt_kitti; do for k in packed_fp4 trt_int8 trt_fp16 packed_int8; do
  [ -e $K/$c-$k.csv ] && { log "skip $c-$k"; continue; }
  waitdesk; log "start $c-$k"; $RUN bmq:sparse-int8 $NCU --log-file $K/$c-$k.csv python $S/a5_chain.py --config $c --kernel $k > $K/log-$c-$k.txt 2>&1; log "end $c-$k exit=$?"
done; done
[ -e $K/cutlass.csv ] || { waitdesk; log "start cutlass"; $RUN -e PYTHONPATH=/opt/cutlass49/examples/python/CuTeDSL:/opt/cutlass49/examples/python/CuTeDSL/cute bmq:cutlass49 $NCU --log-file $K/cutlass.csv python $S/a5_cutlass.py $K/cutlass_layers.json > $K/log-cutlass.txt 2>&1; log "end cutlass exit=$?"; }
docker run --rm --gpus all --privileged bmq:sparse-int8 nvidia-smi -rgc >/dev/null; log "clock reset"; ondesk && log "CONTAMINATED: rustdesk on the GPU at the end"; own
