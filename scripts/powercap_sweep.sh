#!/usr/bin/env bash
# Host-only power-cap sweep for RQ1.
# Requires sudo permission for nvidia-smi -pl on many systems.

set -euo pipefail

DEVICE_INDEX="${DEVICE_INDEX:-0}"
LEVELS="${LEVELS:-150 200 250 300 350 400}"
OUTPUT_DIR="${OUTPUT_DIR:-experiments/phase_b_characterization}"
BENCHMARK_CMD="${BENCHMARK_CMD:-bash scripts/run_all.sh B_POWER}"

mkdir -p "$OUTPUT_DIR"

ORIGINAL_LIMIT="$(nvidia-smi -i "$DEVICE_INDEX" --query-gpu=power.limit --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"

restore_power_limit() {
  if [[ -n "${ORIGINAL_LIMIT:-}" ]]; then
    sudo nvidia-smi -i "$DEVICE_INDEX" -pl "$ORIGINAL_LIMIT" >/dev/null
  fi
}
trap restore_power_limit EXIT

for watts in $LEVELS; do
  echo "Setting GPU $DEVICE_INDEX power limit to ${watts}W"
  sudo nvidia-smi -i "$DEVICE_INDEX" -pl "$watts" >/dev/null
  sleep 5
  LOG_PATH="$OUTPUT_DIR/powercap_${watts}W.log"
  CSV_PATH="$OUTPUT_DIR/powercap_${watts}W.csv"
  {
    echo "power_watts,benchmark_command"
    echo "${watts},\"${BENCHMARK_CMD}\""
  } > "$CSV_PATH"
  $BENCHMARK_CMD | tee "$LOG_PATH"
done
