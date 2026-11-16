#!/usr/bin/env bash
# Phase C controller traces, PP KITTI: every setting on every frame of the frozen controller roles, 5 tiers.
# Sameer approved ~8.8 GPU-hours as 15 runs (2026-11-16). Usage: scripts/run_controller_traces.sh OUT_DIR [CORE]
# Resumable: a run whose run.json says "passed" is skipped. Stops on the first failure. Touch OUT_DIR/PAUSE to stop
# cleanly between runs. Each run has the script's own 4-hour deadline. Test role adds the OpenPCDet default gpu@0.1.
set -u
DIR=$1 CORE=${2:-2}
LOG=$DIR/driver.log
mkdir -p "$DIR"
for TIER in fp4 fp16 bf16 fp8 int8; do
  for ROLE in controller_train controller_validation controller_test; do
    OUT=$DIR/$TIER-$ROLE
    if [ -f "$OUT/run.json" ] && grep -q '"status": "passed"' "$OUT/run.json"; then continue; fi
    if [ -e "$DIR/PAUSE" ]; then echo "$(date -u +%FT%TZ) paused before $TIER $ROLE" >> "$LOG"; exit 3; fi
    if [ -e "$OUT" ]; then echo "$(date -u +%FT%TZ) $OUT exists without passed run.json; review it" >> "$LOG"; exit 2; fi
    EXTRA=(); [ "$ROLE" != controller_test ] && EXTRA=(--no-default)
    echo "$(date -u +%FT%TZ) start $TIER $ROLE" >> "$LOG"
    docker run --gpus all --rm -v "$(pwd)":/workspace -e PYTHONPATH=/workspace -e LOGF="$DIR/logs-$TIER-$ROLE.txt" -e DIRP="$DIR" \
      -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -w /workspace --shm-size 8g bmq:sparse-int8 \
      bash -c 'python -m scripts.calibrate_controller "$@" > /tmp/o 2>&1; s=$?; cp /tmp/o "$LOGF"; chown -R 1000:1000 "$DIRP"; exit $s' _ \
      --tier "$TIER" --role "$ROLE" --core "$CORE" --output "$OUT" "${EXTRA[@]}"
    STATUS=$?
    echo "$(date -u +%FT%TZ) end $TIER $ROLE exit=$STATUS" >> "$LOG"
    [ $STATUS -ne 0 ] && exit 1
  done
done
echo "$(date -u +%FT%TZ) all done" >> "$LOG"
