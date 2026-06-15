#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: bash scripts/run_study.sh [--config PATH] [--output-dir PATH] [--smoke]

Runs the course-scope APOLLO study pipeline (Phases A-C).
--smoke validates imports, config paths, and runtime availability without
starting long experiments.
USAGE
}

CONFIG="configs/experiment_config.yaml"
OUTPUT_DIR="experiments"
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
from src.data.coco_loader import CocoPaths
from src.metrics.sensitivity_score import sensitivity_score
from src.networks import NETWORK_SPECS
from src.common import ResultRow

print(f"network_specs={','.join(sorted(NETWORK_SPECS))}")
print(f"example_sensitivity={sensitivity_score(0.2, 1.5):.6f}")
print(f"result_columns={len(ResultRow.csv_header())}")
PY

if [[ "$SMOKE" -eq 1 ]]; then
  echo "Study smoke check complete; output_dir=${APOLLO_OUTPUT_DIR}; no experiments were run."
  exit 0
fi

cat <<'MSG'
Full Phase A-C execution is intentionally not launched by this scaffold command.
Implement and call the phase drivers after datasets, weights, FP4 support, and
baseline validation are available.
MSG
