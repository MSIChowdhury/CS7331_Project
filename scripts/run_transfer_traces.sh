#!/usr/bin/env bash
# Zero-shot transfer traces (STATUS.md T1-T3): controller_test traces for the three target configs at FP16 and FP4,
# first 100 test frames, same script and protocol as the PP KITTI traces. Usage: scripts/run_transfer_traces.sh OUT [CORE]
# Resumable: runs whose run.json says "passed" are skipped; stops on the first failure; touch OUT/PAUSE to stop between runs.
set -u
DIR=$1 CORE=${2:-2}
LOG=$DIR/driver.log
mkdir -p "$DIR"
for TIER in fp4 fp16; do
  for CONFIG in second_kitti pointpillars_nuscenes dsvt_kitti; do
    OUT=$DIR/$CONFIG/$TIER-controller_test
    if [ -f "$OUT/run.json" ] && grep -q '"status": "passed"' "$OUT/run.json"; then continue; fi
    if [ -e "$DIR/PAUSE" ]; then echo "$(date -u +%FT%TZ) paused before $CONFIG $TIER" >> "$LOG"; exit 3; fi
    if [ -e "$OUT" ]; then echo "$(date -u +%FT%TZ) $OUT exists without passed run.json; review it" >> "$LOG"; exit 2; fi
    echo "$(date -u +%FT%TZ) start $CONFIG $TIER" >> "$LOG"
    docker run --gpus all --rm -v "$(pwd)":/workspace -e PYTHONPATH=/workspace -e LOGF="$DIR/logs-$CONFIG-$TIER.txt" -e DIRP="$DIR" \
      -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -w /workspace --shm-size 8g bmq:sparse-int8 \
      bash -c 'python -m scripts.calibrate_controller "$@" > /tmp/o 2>&1; s=$?; cp /tmp/o "$LOGF"; chown -R 1000:1000 "$DIRP"; exit $s' _ \
      --config "$CONFIG" --tier "$TIER" --role controller_test --frames 100 --core "$CORE" --output "$OUT"
    STATUS=$?
    echo "$(date -u +%FT%TZ) end $CONFIG $TIER exit=$STATUS" >> "$LOG"
    [ $STATUS -ne 0 ] && exit 1
  done
done
echo "$(date -u +%FT%TZ) all done" >> "$LOG"
