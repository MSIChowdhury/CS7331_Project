#!/usr/bin/env bash
# Run a list of controller trace jobs (scripts/calibrate_controller.py) one Docker process at a time.
# Usage: scripts/run_trace_jobs.sh JOBS OUT [CORE]; each JOBS line: CONFIG TIER ROLE FRAMES GLUE (FRAMES "all" = whole
# role). Output OUT/CONFIG/TIER-ROLE. Same flags as run_controller_traces.sh: --no-default on train/validation roles.
# Resumable: a run whose run.json says "passed" is skipped; stops on the first failure; touch OUT/PAUSE to stop between runs.
set -u
JOBS=$1 DIR=$2 CORE=${3:-2}
LOG=$DIR/driver.log
mkdir -p "$DIR"
cp "$JOBS" "$DIR/jobs.txt" 2>/dev/null || true
while read -r CONFIG TIER ROLE FRAMES GLUE; do
  [ -z "$CONFIG" ] || [ "${CONFIG:0:1}" = "#" ] && continue
  OUT=$DIR/$CONFIG/$TIER-$ROLE
  if [ -f "$OUT/run.json" ] && grep -q '"status": "passed"' "$OUT/run.json"; then continue; fi
  if [ -e "$DIR/PAUSE" ]; then echo "$(date -u +%FT%TZ) paused before $CONFIG $TIER $ROLE" >> "$LOG"; exit 3; fi
  if [ -e "$OUT" ]; then echo "$(date -u +%FT%TZ) $OUT exists without passed run.json; review it" >> "$LOG"; exit 2; fi
  EXTRA=(--glue "$GLUE")
  [ -n "${INVENTORY:-}" ] && EXTRA+=(--inventory "$INVENTORY")  # e.g. the tuned-INT8 re-registration
  [ "$FRAMES" != all ] && EXTRA+=(--frames "$FRAMES")
  case $ROLE in controller_train|controller_validation) EXTRA+=(--no-default);; esac
  mkdir -p "$DIR/$CONFIG"
  echo "$(date -u +%FT%TZ) start $CONFIG $TIER $ROLE" >> "$LOG"
  docker run --gpus all --rm -v "$(pwd)":/workspace -e PYTHONPATH=/workspace -e LOGF="$DIR/logs-$CONFIG-$TIER-$ROLE.txt" \
    -e DIRP="$DIR" -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -w /workspace --shm-size 8g bmq:sparse-int8 \
    bash -c 'python -m scripts.calibrate_controller "$@" > /tmp/o 2>&1; s=$?; cp /tmp/o "$LOGF"; chown -R 1000:1000 "$DIRP"; exit $s' _ \
    --config "$CONFIG" --tier "$TIER" --role "$ROLE" --core "$CORE" --output "$OUT" "${EXTRA[@]}" < /dev/null
  STATUS=$?
  echo "$(date -u +%FT%TZ) end $CONFIG $TIER $ROLE exit=$STATUS" >> "$LOG"
  [ $STATUS -ne 0 ] && exit 1
done < "$JOBS"
echo "$(date -u +%FT%TZ) all done" >> "$LOG"
