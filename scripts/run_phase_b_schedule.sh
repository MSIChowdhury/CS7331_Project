#!/usr/bin/env bash
# Run a Phase B shard schedule (scripts/phase_b_schedule.py) one bounded Docker process at a time.
# Usage: scripts/run_phase_b_schedule.sh SCHEDULE_DIR INVENTORY CONTRACT CONFIG [CORE]
# MODULE=scripts.run_f3_study runs the shards on the F3 glue (default: scripts.run_active_study).
# Resumable: a shard whose run.json is "passed" is skipped. Stops on the first failed shard (its directory is
# kept for review; rerunning needs it moved aside). Touch SCHEDULE_DIR/PAUSE to stop cleanly between shards.
set -u
DIR=$1 INVENTORY=$2 CONTRACT=$3 CONFIG=$4 CORE=${5:-2}
IMAGE=bmq:sparse-int8
NVRTC=/usr/local/cuda/lib64/libnvrtc.so
LOG=$DIR/driver.log
while read -r SHARD PRECISION MATCHED START FRAMES; do
  OUT=$DIR/shards/$SHARD
  if [ -f "$OUT/run.json" ] && grep -q '"status": "passed"' "$OUT/run.json"; then continue; fi
  if [ -e "$DIR/PAUSE" ]; then echo "$(date -u +%FT%TZ) paused before $SHARD" >> "$LOG"; exit 3; fi
  if [ -e "$OUT" ]; then echo "$(date -u +%FT%TZ) $SHARD exists but did not pass; review it" >> "$LOG"; exit 2; fi
  EXTRA=()
  [ "$MATCHED" != "-" ] && EXTRA=(--matched-baseline "$MATCHED")
  echo "$(date -u +%FT%TZ) start $SHARD" >> "$LOG"
  docker run --gpus all --rm -v "$(pwd)":/workspace -v /sys/devices/virtual/powercap:/host-powercap:ro \
    -e PYTHONPATH=/workspace -e LD_PRELOAD=$NVRTC -w /workspace --shm-size 8g "$IMAGE" \
    python -m "${MODULE:-scripts.run_active_study}" --inventory "$INVENTORY" --precision-contract "$CONTRACT" \
      --config "$CONFIG" --precision "$PRECISION" "${EXTRA[@]}" --run --start-frame "$START" --frames "$FRAMES" \
      --core "$CORE" --output "$OUT" < /dev/null > "$DIR/logs-$SHARD.txt" 2>&1
  STATUS=$?
  echo "$(date -u +%FT%TZ) end $SHARD exit=$STATUS" >> "$LOG"
  [ $STATUS -ne 0 ] && exit $STATUS
done < "$DIR/schedule.txt"
echo "$(date -u +%FT%TZ) schedule complete" >> "$LOG"
