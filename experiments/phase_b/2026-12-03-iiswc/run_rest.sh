#!/bin/bash
# STATUS 2026-12-04 (pre-registered): everything after X3h day A, one Docker process at a time. Untimed first (B2 and
# A3 accuracy, PP KITTI INT8 seeds 7332-7334), then timed with the clock locked: A4 mid block, A6, A7, A3 (step 1,
# prediction, step 3), B2 latency, then X3h day B (run_a4.sh dayB, >= 24 h after day A). GPU process list logged
# around every step. Each step skipped if its output exists. Log: run_rest.log.
cd "$(dirname "$0")/../../.."
H=experiments/phase_b/2026-12-03-iiswc
I=experiments/phase_b/2026-11-22-implicit-conv
B=experiments/phase_b/2026-11-25-best-baselines
A=$H/a2-cutlass
D=$(pwd)/data
RUN="docker run --rm --gpus all --privileged -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
KFULL="-v $D/kitti_full:/workspace/data/kitti:ro -v $D/kitti:/kitti_orig:ro -v $D/dsvt_training:/kitti_train:ro"
CUTE="export PYTHONPATH=/workspace:/opt/cutlass49/examples/python/CuTeDSL:/opt/cutlass49/examples/python/CuTeDSL/cute;"
log() { echo "$(date -u +%FT%TZ) $*" >> $H/run_rest.log; }
gpu() { log "gpu processes: $(docker run --rm --gpus all --pid=host --entrypoint nvidia-smi bmq:sparse-int8 2>/dev/null | sed -n '/=====/,$p' | grep -E ' (G|C|C\+G) ' | awk '{print $5, $7, $8}' | tr '\n' ';')"; }
own() { docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$H /w/$B /w/$I >/dev/null 2>&1; }
locked() { echo "nvidia-smi -lgc 2715,2715 >/dev/null && { $1; }; r=\$?; nvidia-smi -rgc >/dev/null; exit \$r"; }
step() {  # name, done-marker, command [image] [extra docker flags]
  [ -e "$2" ] && { log "skip $1"; return 0; }
  local s; gpu; log "start $1"; $RUN $5 ${4:-bmq:sparse-int8} bash -c "$3" > $H/log-$1.txt 2>&1; s=$?; own; log "end $1 exit=$s"; gpu; return $s
}
qdir() { [ $1 = pointpillars_nuscenes ] && echo qat || echo qat-full-seed7331; }
itag() { [ $1 = pointpillars_nuscenes ] && echo "" || echo "-full"; }
groups() { case $1 in
  pointpillars_kitti|pointpillars_nuscenes) echo backbone_2d.blocks.0 backbone_2d.blocks.1 backbone_2d.blocks.2 backbone_2d.deblocks ;;
  second_kitti) echo backbone_3d.conv_input+backbone_3d.conv1 backbone_2d.blocks.0 backbone_2d.blocks.1 backbone_2d.deblocks ;;
  dsvt_kitti) echo backbone_3d backbone_2d.blocks.0 backbone_2d.blocks.1 backbone_2d.deblocks ;; esac; }
# B2 latency drops DSVT backbone_3d: FP16 transformer in the FP4 harness fails the equivalence gate (smoke 2026-12-04)
C="pointpillars_kitti second_kitti pointpillars_nuscenes dsvt_kitti"

# 1. untimed
for c in $C; do
  for g in $(groups $c); do
    step b2acc-$c-$g $H/b2-mixed/acc/$c/$g/accuracy.json "python $I/e2e.py accuracy --qat --qat-dir $(qdir $c) --config $c \
      --fp16-groups $(echo $g | tr '+' ' ') --output $H/b2-mixed/acc/$c/$g" bmq:sparse-int8 "$KFULL" || exit 1
  done
  step a3acc-fp4-$c $H/a3-fp16/acc/$c/fp4_implicit/accuracy.json "python $I/e2e.py accuracy --qat --qat-dir $(qdir $c) --config $c \
    --fp16-encoder-head --output $H/a3-fp16/acc/$c/fp4_implicit" bmq:sparse-int8 "$KFULL" || exit 1
  step a3acc-int8-$c $H/a3-fp16/acc/$c/int8_best/accuracy.json "python $I/e2e.py accuracy --variant int8_best --int8-tag=$(itag $c) \
    --config $c --fp16-encoder-head --output $H/a3-fp16/acc/$c/int8_best" bmq:sparse-int8 "$KFULL" || exit 1
done
for s in 7332 7333 7334; do
  step int8ft-$s $B/int8/pointpillars_kitti-ft-full-seed$s.pt "python $B/int8_qat.py --config pointpillars_kitti --seed $s --tag=-full-seed$s" \
    bmq:sparse-int8 "$KFULL" || exit 1
  step acc-int8-$s $H/accuracy-int8-full-seed$s/pointpillars_kitti/accuracy.json "python $I/e2e.py accuracy --variant int8_best \
    --int8-tag=-full-seed$s --config pointpillars_kitti --output $H/accuracy-int8-full-seed$s/pointpillars_kitti" bmq:sparse-int8 "$KFULL" || exit 1
done
# 2. timed
$H/a4-headless/run_a4.sh mid || { log "a4 mid failed"; exit 1; }
step a6-bench $H/a6-int8/run1/a6.json "$(locked "python $H/a6-int8/a6_bench.py --seed 6601 --output $H/a6-int8/run1")" || exit 1
step a6-fp8 $H/a6-int8/cutlass_fp8.json "$CUTE $(locked "python $H/a6-int8/a6_cutlass_fp8.py $A/shapes.json $H/a6-int8/cutlass_fp8.json")" bmq:cutlass49 || exit 1
step a7-batch $H/a7-batch/run1/a7.json "$(locked "python $H/a7-batch/a7_batch.py --seed 6701 --output $H/a7-batch/run1")" || exit 1
for m in fp32 fp16; do
  f=""; [ $m = fp16 ] && f="--fp16-encoder-head"
  step a3-s1-$m $H/a3-fp16/s1-$m/summary.json "$(locked "python $I/e2e.py measure --qat --monitor --stages --frames 10 --frame-offset 100 \
    --seed 6801 --variants production_fp16 $f --output $H/a3-fp16/s1-$m")" || exit 1
done
[ -e $H/a3-fp16/a3_prediction.json ] || { docker run --rm -v "$(pwd)":/w -w /w bmq:latest python $H/a3-fp16/a3_predict.py > $H/log-a3-predict.txt 2>&1 \
  || { log "a3 predict failed"; exit 1; }; own; log "a3 prediction sha256 $(sha256sum $H/a3-fp16/a3_prediction.json | cut -c1-64)"; }
step a3-s3 $H/a3-fp16/s3/summary.json "$(locked "python $I/e2e.py measure --qat --monitor --stages --frames 30 --seed 6802 --fp16-encoder-head \
  --variants production_fp16 fp16_best int8_best fp4_implicit --output $H/a3-fp16/s3")" || exit 1
for c in $C; do
  step b2-lat-$c $H/b2-mixed/lat-$c/summary.json "$(locked "python $I/e2e.py measure --qat --monitor --configs $c --frames 20 --seed 6901 \
    --variants fp4_implicit int8_best fp16_best --mixed $(groups $c | sed "s/^backbone_3d //") --output $H/b2-mixed/lat-$c")" || exit 1
done
log "rest done; starting day B"
$H/a4-headless/run_a4.sh dayB || { log "day B failed"; exit 1; }
log "all done"
