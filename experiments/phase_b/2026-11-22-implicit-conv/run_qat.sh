#!/bin/bash
# A7: distillation QAT then full-validation accuracy, one config per container, sequential. Log: qat.log
cd "$(dirname "$0")/../../.."
D=experiments/phase_b/2026-11-22-implicit-conv
for c in pointpillars_kitti second_kitti dsvt_kitti pointpillars_nuscenes; do
  for step in train accuracy; do
    if [ $step = train ]; then [ -f $D/qat/$c/summary.json ] && continue; rm -rf $D/qat/$c; cmd="python $D/qat.py --config $c"
    else [ -f $D/accuracy-qat/$c/accuracy.json ] && continue; rm -rf $D/accuracy-qat/$c; mkdir -p $D/accuracy-qat
      cmd="python $D/e2e.py accuracy --qat --config $c --output $D/accuracy-qat/$c"; fi
    echo "$(date -u +%FT%TZ) start $step $c" >> $D/qat.log
    docker run --rm --gpus all -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -v $(pwd):/workspace -w /workspace bmq:sparse-int8 \
      bash -c "$cmd > $D/qat-$step-$c.log 2>&1; s=\$?; chown -R $(id -u):$(id -g) $D; exit \$s"
    s=$?; echo "$(date -u +%FT%TZ) end $step $c exit=$s" >> $D/qat.log; [ $s = 0 ] || exit $s
  done
done
