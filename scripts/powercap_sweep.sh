#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: sudo bash scripts/powercap_sweep.sh --command "CMD" [--levels "150 200 250 300 350 400"] [--dry-run]

Runs a host-side NVIDIA power-cap sweep. This is intentionally host-side because
changing power limits requires nvidia-smi permissions.
USAGE
}

COMMAND=""
LEVELS="150 200 250 300 350 400"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --command)
      COMMAND="$2"
      shift 2
      ;;
    --levels)
      LEVELS="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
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

[[ -n "$COMMAND" ]] || { usage >&2; exit 2; }

for watts in $LEVELS; do
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "nvidia-smi -pl $watts"
    echo "$COMMAND"
  else
    nvidia-smi -pl "$watts"
    eval "$COMMAND"
  fi
done
