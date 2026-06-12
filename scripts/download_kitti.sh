#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: bash scripts/download_kitti.sh --root PATH [--dry-run]

Prepares a KITTI object-detection directory.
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
  echo "Download KITTI object detection images, labels, and calibration into '$ROOT'."
else
  mkdir -p "$ROOT"
  echo "Download KITTI object detection images, labels, and calibration into $ROOT."
fi
