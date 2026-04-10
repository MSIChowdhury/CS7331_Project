#!/usr/bin/env bash
# ============================================================
# run_all.sh — Full Pipeline in One Command
# ============================================================
# Runs all phases inside Docker. Reproduces the paper results.
# Usage: bash scripts/run_all.sh [--phase A|B|C|D|ALL]
#
# Assumes:
#   - Docker image already built: docker build -t pcr-bandit:latest .
#   - KITTI mounted at /data/kitti (set KITTI_PATH env var)
#   - For energy experiments: run on LEAP2 A100 (set PLATFORM=a100)
# ============================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="pcr-bandit:latest"
KITTI_PATH="${KITTI_PATH:-/data/kitti}"
PLATFORM="${PLATFORM:-rtx5080}"
PHASE="${1:-ALL}"

RUN="docker run --gpus all --rm \
    -v $REPO_ROOT:/workspace \
    -v $KITTI_PATH:/data/kitti:ro \
    -e PYTHONPATH=/workspace/src \
    $IMAGE"

echo "PCR-Bandit pipeline | phase=$PHASE | platform=$PLATFORM"
echo "KITTI: $KITTI_PATH"
echo ""

run_phase_a() {
    echo "=== Phase A: Data Backbone ==="
    $RUN python /workspace/src/autotuner/fingerprint_cpu.py \
        --n-points 120000 --trials 200 \
        --output-dir /workspace/results/csvs
    echo "Phase A: fingerprint benchmark complete"
}

run_phase_b() {
    echo "=== Phase B: Kernel + Search ==="
    # Optuna latency search (RTX 5080)
    $RUN python /workspace/src/baselines/optuna_static.py \
        --config /workspace/configs/experiment_config.yaml \
        --output-dir /workspace/experiments/phase_b_optuna \
        --n-trials 200 --objective latency
    echo "Phase B: Optuna search complete"
}

run_phase_c() {
    echo "=== Phase C: Bandit Training ==="
    # TODO: bandit training script (implemented after Phase B kernel is ready)
    echo "Phase C: placeholder (implement after Phase B)"
}

run_phase_d() {
    echo "=== Phase D: Evaluation ==="
    $RUN python /workspace/src/evaluation/benchmark.py \
        --config /workspace/configs/experiment_config.yaml \
        --mode bandit \
        --sequences 7 8 9 10 \
        --output-dir /workspace/results
    echo "Phase D: evaluation complete"
}

case "$PHASE" in
    A) run_phase_a ;;
    B) run_phase_b ;;
    C) run_phase_c ;;
    D) run_phase_d ;;
    ALL)
        run_phase_a
        run_phase_b
        run_phase_c
        run_phase_d
        ;;
    *)
        echo "Unknown phase: $PHASE. Use A, B, C, D, or ALL."
        exit 1
        ;;
esac

echo ""
echo "Pipeline complete. Results in: $REPO_ROOT/results/"
