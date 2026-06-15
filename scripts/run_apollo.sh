#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: bash scripts/run_apollo.sh [--config PATH] [--output-dir PATH] [--smoke]

Runs paper-scope APOLLO phases after the course deliverable is complete.
The scaffold currently supports smoke validation only.
USAGE
}

CONFIG="configs/apollo_config.yaml"
OUTPUT_DIR="experiments/phase_d_apollo_training"
SMOKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --smoke)
      SMOKE=1
      shift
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
mkdir -p "$OUTPUT_DIR"
export APOLLO_OUTPUT_DIR="$OUTPUT_DIR"

python - <<'PY'
from src.apollo.constraints import ConstraintBudget
from src.apollo.layer_features import LayerFeatures

print(ConstraintBudget().as_dict())
print(LayerFeatures.empty("full_network").layer_name)
PY

if [[ "$SMOKE" -eq 1 ]]; then
  echo "APOLLO smoke check complete; output_dir=${APOLLO_OUTPUT_DIR}; no training or evaluation was run."
  exit 0
fi

echo "APOLLO training/evaluation drivers are scaffolded but not launched."
