#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: bash scripts/run_all.sh [--smoke]

Runs APOLLO study and APOLLO paper-extension entrypoints.
USAGE
}

SMOKE_ARG=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke)
      SMOKE_ARG=(--smoke)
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

bash scripts/run_study.sh "${SMOKE_ARG[@]}"
bash scripts/run_apollo.sh "${SMOKE_ARG[@]}"
