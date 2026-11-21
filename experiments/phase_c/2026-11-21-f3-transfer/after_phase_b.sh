#!/usr/bin/env bash
# GPU-side analysis once the Phase B F3 rerun has released the GPU (KITTI/nuScenes scorers need numba CUDA).
# Order: DSVT Phase B summary; nuScenes calibration accuracy (R3/R4 need it); R1 accuracy; R2 accuracy; R3, R4 runs + accuracy.
set -u
C=experiments/phase_c; T=$C/2026-11-21-f3-transfer-targets; I=$C/2026-11-21-f3-controller-inputs; E=$C/2026-11-21-f3-controller-evaluation
X="--source-traces $I/traces --source-calibration $I/calibration --source-evaluation $E"
B=experiments/phase_b/2026-11-21-f3-rerun
docker run --gpus all --rm -e PYTHONPATH=/workspace -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so --shm-size 8g \
  -v "$(pwd)":/workspace -w /workspace bmq:sparse-int8 bash -c "
step() { n=\$1; shift; \"\$@\" > /tmp/\$n.log 2>&1; s=\$?; echo \"\$(date -u +%FT%TZ) \$n exit=\$s\"; tail -3 /tmp/\$n.log; cp /tmp/\$n.log \$LOGDIR/\$n.log; }
LOGDIR=$C/2026-11-21-f3-transfer; mkdir -p \$LOGDIR
step dsvt_summary python -m scripts.summarize_f3_study --runs $B/dsvt_kitti/shards/* --manifest experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json --pinned-summary experiments/phase_b/2026-11-03-dsvt_kitti/summary/summary.json --output $B/dsvt_kitti/summary
step nuscenes_calibration python -m scripts.score_calibration_nuscenes $C/2026-11-21-f3-traces/pointpillars_nuscenes/fp4-calibration $C/2026-11-21-f3-traces/pointpillars_nuscenes/fp16-calibration
step r1_accuracy python -m scripts.score_policy_accuracy --evaluation $E --traces $I/traces
step r2_accuracy python -m scripts.score_transfer_accuracy --transfer \$LOGDIR/zero_shot --target-traces $T
step r3_run python -m scripts.run_transfer $X --target-traces $T --condition target_calibrated --target-calibration $T --output \$LOGDIR/target_calibrated
step r3_accuracy python -m scripts.score_transfer_accuracy --transfer \$LOGDIR/target_calibrated --target-traces $T
step r4_run python -m scripts.run_transfer $X --target-traces $T --tiers fp4 --condition target_tuned --target-calibration $T --target-tuning $T --output \$LOGDIR/target_tuned
step r4_accuracy python -m scripts.score_transfer_accuracy --transfer \$LOGDIR/target_tuned --target-traces $T
chown -R 1000:1000 experiments"
