#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: bash scripts/run_all.sh [--study-config PATH] [--apollo-config PATH] [--output-dir PATH] [--smoke]

Runs APOLLO study and APOLLO paper-extension entrypoints.
USAGE
}

STUDY_CONFIG="configs/experiment_config.yaml"
APOLLO_CONFIG="configs/apollo_config.yaml"
OUTPUT_DIR="experiments/full_pipeline"
SMOKE_ARG=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke)
      SMOKE_ARG=(--smoke)
      shift
      ;;
    --study-config)
      STUDY_CONFIG="$2"
      shift 2
      ;;
    --apollo-config)
      APOLLO_CONFIG="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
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

bash scripts/run_study.sh --config "$STUDY_CONFIG" --output-dir "$OUTPUT_DIR/study" "${SMOKE_ARG[@]}"
bash scripts/run_apollo.sh --config "$APOLLO_CONFIG" --output-dir "$OUTPUT_DIR/apollo" "${SMOKE_ARG[@]}"
