#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: bash scripts/download_weights.sh --root PATH [--dry-run]

Prepares the APOLLO weights directory. Some upstream projects require manual
acceptance or source checkout, so dry-run is the default recommended mode.
USAGE
}

ROOT=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root)
      ROOT="$2"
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

[[ -n "$ROOT" ]] || { usage >&2; exit 2; }

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "mkdir -p '$ROOT'"
  echo "Expected files: yolov9-c.pt, yolov10m.pt, yolo11m.pt, gold_yolo_l.pth"
else
  mkdir -p "$ROOT"
  echo "Expected files: yolov9-c.pt, yolov10m.pt, yolo11m.pt, gold_yolo_l.pth"
fi
