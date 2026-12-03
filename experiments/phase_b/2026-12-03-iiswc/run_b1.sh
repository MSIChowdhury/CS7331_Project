#!/bin/bash
# B1 (STATUS 2026-12-03, pre-registered): FP4 (4 seeds) and INT8 fine-tuning on the full KITTI training split, then
# full-validation accuracy. Not a timing run. Each step is skipped if its output exists. Log: run_b1.log.
cd "$(dirname "$0")/../../.."
H=experiments/phase_b/2026-12-03-iiswc
I=experiments/phase_b/2026-11-22-implicit-conv
B=experiments/phase_b/2026-11-25-best-baselines
D=$(pwd)/data
RUN="docker run --rm --gpus all -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace
  -v $D/kitti_full:/workspace/data/kitti:ro -v $D/kitti:/kitti_orig:ro -v $D/dsvt_training:/kitti_train:ro -w /workspace"
log() { echo "$(date -u +%FT%TZ) $*" >> $H/run_b1.log; }
own() { docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$H /w/$I /w/$B >/dev/null 2>&1; }
step() {  # name, done-marker, command
  [ -e "$2" ] && { log "skip $1"; return 0; }
  local s; log "start $1"; $RUN bmq:sparse-int8 bash -c "$3" > $H/log-$1.txt 2>&1; s=$?; own; log "end $1 exit=$s"; return $s
}
for c in pointpillars_kitti second_kitti dsvt_kitti; do
  step int8ft-$c $B/int8/$c-ft-full.pt "python $B/int8_qat.py --config $c --tag=-full" || exit 1
  step acc-int8-$c $H/accuracy-int8-full/$c/accuracy.json \
    "python $I/e2e.py accuracy --variant int8_best --int8-tag=-full --config $c --output $H/accuracy-int8-full/$c" || exit 1
  for s in 7331 7332 7333 7334; do
    step qat-$s-$c $I/qat-full-seed$s/$c/chain.pt "python $I/qat.py --config $c --seed $s --output $I/qat-full-seed$s/$c" || exit 1
    step acc-qat-$s-$c $H/accuracy-qat-full-seed$s/$c/accuracy.json \
      "python $I/e2e.py accuracy --qat --qat-dir qat-full-seed$s --config $c --output $H/accuracy-qat-full-seed$s/$c" || exit 1
  done
done
log "all done"
