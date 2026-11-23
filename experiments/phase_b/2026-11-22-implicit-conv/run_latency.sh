#!/bin/bash
# A2/A3 end-to-end latency (equalized implicit FP4 vs production FP16 vs F3 FP4), then B latency. Log: latency.log
cd "$(dirname "$0")/../../.."
run() { echo "$(date -u +%FT%TZ) start $1" >> experiments/phase_b/2026-11-22-implicit-conv/latency.log
  docker run --rm --gpus all -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -v $(pwd):/workspace -w /workspace bmq:sparse-int8 \
    bash -c "$2 > $3 2>&1; s=\$?; chown -R 1000:1000 experiments/phase_b/2026-11-22-implicit-conv experiments/phase_b/2026-11-22-selective-fp4; exit \$s"
  echo "$(date -u +%FT%TZ) end $1 exit=$?" >> experiments/phase_b/2026-11-22-implicit-conv/latency.log; }
[ -f experiments/phase_b/2026-11-22-implicit-conv/measure/summary.json ] && grep -q pointpillars_nuscenes experiments/phase_b/2026-11-22-implicit-conv/measure/summary.json || { rm -rf experiments/phase_b/2026-11-22-implicit-conv/measure; run a2 "python experiments/phase_b/2026-11-22-implicit-conv/e2e.py measure --equalize --frames 100 --output experiments/phase_b/2026-11-22-implicit-conv/measure" experiments/phase_b/2026-11-22-implicit-conv/measure.log; }
[ -f experiments/phase_b/2026-11-22-selective-fp4/measure/summary.json ] && grep -q dsvt_kitti experiments/phase_b/2026-11-22-selective-fp4/measure/summary.json || { rm -rf experiments/phase_b/2026-11-22-selective-fp4/measure; run b "python experiments/phase_b/2026-11-22-selective-fp4/measure.py --frames 100 --output experiments/phase_b/2026-11-22-selective-fp4/measure" experiments/phase_b/2026-11-22-selective-fp4/measure.log; }
