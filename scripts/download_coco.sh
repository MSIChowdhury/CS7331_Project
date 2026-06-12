#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: bash scripts/download_coco.sh --root PATH [--dry-run]

Downloads COCO 2017 val/test-dev assets into PATH. Dry-run prints commands only.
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

commands=(
  "mkdir -p '$ROOT'"
  "wget -P '$ROOT' http://images.cocodataset.org/zips/val2017.zip"
  "wget -P '$ROOT' http://images.cocodataset.org/zips/test2017.zip"
  "wget -P '$ROOT' http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
  "wget -P '$ROOT' http://images.cocodataset.org/annotations/image_info_test2017.zip"
  "unzip -n '$ROOT/val2017.zip' -d '$ROOT'"
  "unzip -n '$ROOT/test2017.zip' -d '$ROOT'"
  "unzip -n '$ROOT/annotations_trainval2017.zip' -d '$ROOT'"
  "unzip -n '$ROOT/image_info_test2017.zip' -d '$ROOT'"
)

for cmd in "${commands[@]}"; do
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "$cmd"
  else
    eval "$cmd"
  fi
done
