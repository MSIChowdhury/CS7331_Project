#!/usr/bin/env bash
# Runs study phases inside Docker.
# Usage: bash scripts/run_all.sh A|B|C|D|E|B_POWER|ALL

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="blackwell-study:latest"
KITTI_PATH="${KITTI_PATH:-/data/kitti}"
NUSCENES_PATH="${NUSCENES_PATH:-/data/nuscenes}"
PHASE="${1:-ALL}"

RUN=(docker run --gpus all --rm
  -v "$REPO_ROOT":/workspace
  -v "$KITTI_PATH":/data/kitti:ro
  -v "$NUSCENES_PATH":/data/nuscenes:ro
  -v /sys/class/powercap:/sys/class/powercap:ro
  -e PYTHONPATH=/workspace
  "$IMAGE")

echo "Blackwell LiDAR study pipeline | phase=$PHASE"
echo "KITTI: $KITTI_PATH"
echo "nuScenes: $NUSCENES_PATH"

run_phase_a() {
  echo "=== Phase A: setup and workload characterization ==="
  "${RUN[@]}" python -m src.fingerprint.geometric \
    --config /workspace/configs/experiment_kitti.yaml \
    --output-dir /workspace/results/csvs \
    --n-points 120000 \
    --trials 200
  "${RUN[@]}" python -m src.search.search_space \
    --config /workspace/configs/search_space.yaml \
    --output-dir /workspace/results/csvs
}

run_phase_b() {
  echo "=== Phase B: RQ1 characterization scaffold ==="
  "${RUN[@]}" python -m src.search.optuna_search \
    --config /workspace/configs/experiment_kitti.yaml \
    --search-space /workspace/configs/search_space.yaml \
    --output-dir /workspace/experiments/phase_b_characterization \
    --n-trials 200 \
    --objective latency
}

run_phase_b_power() {
  echo "=== Phase B power-cap benchmark command ==="
  "${RUN[@]}" python -m src.search.optuna_search \
    --config /workspace/configs/experiment_kitti.yaml \
    --search-space /workspace/configs/search_space.yaml \
    --output-dir /workspace/experiments/phase_b_characterization \
    --n-trials 1 \
    --objective latency
}

run_phase_c() {
  echo "=== Phase C: RQ2 learnability scaffold ==="
  "${RUN[@]}" python -m src.analysis.learnability \
    --config /workspace/configs/experiment_kitti.yaml \
    --output-dir /workspace/experiments/phase_c_landscape
}

run_phase_d() {
  echo "=== Phase D: RQ3 policy scaffold ==="
  "${RUN[@]}" python -m src.policy.linucb_policy \
    --config /workspace/configs/policy_config.yaml \
    --search-space /workspace/configs/search_space.yaml \
    --output-dir /workspace/results/csvs
}

run_phase_e() {
  echo "=== Phase E: RQ4 visual-context scaffold ==="
  "${RUN[@]}" python -m src.fingerprint.visual \
    --config /workspace/configs/experiment_kitti.yaml \
    --output-dir /workspace/results/csvs
}

case "$PHASE" in
  A) run_phase_a ;;
  B) run_phase_b ;;
  B_POWER) run_phase_b_power ;;
  C) run_phase_c ;;
  D) run_phase_d ;;
  E) run_phase_e ;;
  ALL)
    run_phase_a
    run_phase_b
    run_phase_c
    run_phase_d
    ;;
  *)
    echo "Unknown phase: $PHASE. Use A, B, B_POWER, C, D, E, or ALL."
    exit 1
    ;;
esac

echo "Pipeline complete. Results are under $REPO_ROOT/results and $REPO_ROOT/experiments."
