#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: bash scripts/setup.sh [--config PATH]

Creates expected local output directories and validates the APOLLO scaffold.
Run inside the apollo:latest container.
USAGE
}

CONFIG="configs/experiment_config.yaml"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ -f "$CONFIG" ]] || { echo "Missing config: $CONFIG" >&2; exit 1; }

mkdir -p \
  results/csvs results/figures results/tables \
  experiments/phase_a_setup \
  experiments/phase_b_study \
  experiments/phase_c_greedy \
  experiments/phase_d_apollo_training/trajectories \
  experiments/phase_e_evaluation \
  weights

python -m compileall -q src tests
echo "APOLLO scaffold setup complete using $CONFIG"
