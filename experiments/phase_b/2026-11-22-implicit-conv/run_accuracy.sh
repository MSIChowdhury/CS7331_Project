#!/bin/bash
# Full-validation accuracy of the implicit FP4 recipe (A4: --equalize; the unequalized run is in accuracy-unequalized/), one config per container, sequential. Log: accuracy.log
cd "$(dirname "$0")/../../.."
D=experiments/phase_b/2026-11-22-implicit-conv
for c in pointpillars_kitti second_kitti dsvt_kitti pointpillars_nuscenes; do
  [ -f $D/accuracy/$c/accuracy.json ] && continue
  rm -rf $D/accuracy/$c; mkdir -p $D/accuracy
  echo "$(date -u +%FT%TZ) start $c" >> $D/accuracy.log
  docker run --rm --gpus all -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -v $(pwd):/workspace -w /workspace bmq:sparse-int8 \
    bash -c "python $D/e2e.py accuracy --equalize --config $c --output $D/accuracy/$c > $D/accuracy-$c.log 2>&1; s=\$?; chown -R $(id -u):$(id -g) $D; exit \$s"
  echo "$(date -u +%FT%TZ) end $c exit=$?" >> $D/accuracy.log
done
