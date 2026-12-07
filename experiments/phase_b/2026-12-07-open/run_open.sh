#!/bin/bash
# Review response (STATUS 2026-12-07, pre-registered): the allowed open items, one Docker process at a time, clock locked.
#  1. xcheck: direct per-stage timing next to the cached-output ablation (4 variants x 4 configs, 30 frames)
#  2. frontier-s1/-s2: B2 mixes in the main protocol (100 frames per session, 2 sessions, production, best FP16/INT8,
#     packed FP4 and the single-group FP16 mixes; DSVT backbone_3d excluded as in B2)
#  3. X3h day C (run_a4.sh dayC), between the two frontier sessions
# GPU process list logged around each step (no gate). Each step skipped if its output exists. Log: run_open.log.
cd "$(dirname "$0")/../../.."
O=experiments/phase_b/2026-12-07-open
I=experiments/phase_b/2026-11-22-implicit-conv
RUN="docker run --rm --gpus all --privileged -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
log() { echo "$(date -u +%FT%TZ) $*" >> $O/run_open.log; }
gpu() { log "gpu processes: $(docker run --rm --gpus all --pid=host --entrypoint nvidia-smi bmq:sparse-int8 2>/dev/null | sed -n '/=====/,$p' | grep -E ' (G|C|C\+G) ' | awk '{print $5, $7, $8}' | tr '\n' ';')"; }
own() { docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$O >/dev/null 2>&1; }
locked() { echo "nvidia-smi -lgc 2715,2715 >/dev/null && { $1; }; r=\$?; nvidia-smi -rgc >/dev/null; exit \$r"; }
step() {  # name, done-marker, command
  [ -e "$2" ] && { log "skip $1"; return 0; }
  local s; gpu; log "start $1"; $RUN bmq:sparse-int8 bash -c "$3" > $O/log-$1.txt 2>&1; s=$?; own; log "end $1 exit=$s"; gpu; return $s
}
groups() { case $1 in
  pointpillars_kitti|pointpillars_nuscenes) echo backbone_2d.blocks.0 backbone_2d.blocks.1 backbone_2d.blocks.2 backbone_2d.deblocks ;;
  second_kitti) echo backbone_3d.conv_input+backbone_3d.conv1 backbone_2d.blocks.0 backbone_2d.blocks.1 backbone_2d.deblocks ;;
  dsvt_kitti) echo backbone_2d.blocks.0 backbone_2d.blocks.1 backbone_2d.deblocks ;; esac; }
frontier() {  # session n, seed
  for c in pointpillars_kitti second_kitti pointpillars_nuscenes dsvt_kitti; do
    step frontier-s$1-$c $O/frontier-s$1-$c/summary.json "$(locked "python $I/e2e.py measure --qat --monitor --configs $c --frames 100 \
      --seed $2 --variants production_fp16 fp4_implicit int8_best fp16_best --mixed $(groups $c) --output $O/frontier-s$1-$c")" || exit 1
  done
}
step xcheck $O/xcheck/summary.json "$(locked "python $I/e2e.py measure --qat --monitor --stages --direct-stages --frames 30 --seed 7101 \
  --variants production_fp16 fp16_best int8_best fp4_implicit --output $O/xcheck")" || exit 1
frontier 1 7201
log "idle 600"; sleep 600
experiments/phase_b/2026-12-03-iiswc/a4-headless/run_a4.sh dayC || { log "day C failed"; exit 1; }
log "idle 600"; sleep 600
frontier 2 7202
log "all done"
