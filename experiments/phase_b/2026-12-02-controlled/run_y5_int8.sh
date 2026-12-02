#!/bin/bash
# Y5 INT8 lane, rerun by hand: run_y.sh passed "--tag -y5hi", which argparse reads as an option (exit 2).
cd "$(dirname "$0")/../../.."
Y=experiments/phase_b/2026-12-02-controlled; B=experiments/phase_b/2026-11-25-best-baselines
RUN="docker run --rm --gpus all -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
for c in pointpillars_kitti second_kitti pointpillars_nuscenes dsvt_kitti; do
  [ -e $B/int8/$c-ft-y5hi.pt ] && continue
  echo "$(date -u +%FT%TZ) start y5-int8-$c (rerun, --tag=-y5hi)" >> $Y/run_y.log
  $RUN bmq:sparse-int8 python $B/int8_qat.py --config $c --lrs 1e-3 3e-3 --tag=-y5hi > $Y/log-y5-int8-$c.txt 2>&1; s=$?
  docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$Y /w/$B >/dev/null 2>&1
  echo "$(date -u +%FT%TZ) end y5-int8-$c exit=$s" >> $Y/run_y.log; [ $s -eq 0 ] || exit 1
done
