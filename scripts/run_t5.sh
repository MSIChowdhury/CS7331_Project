#!/usr/bin/env bash
# T5 hardware counters, one bounded Docker process per run (scripts/profile_active_study.py).
# Usage: scripts/run_t5.sh OUT_DIR [CORE]
# GPU: Nsight Compute on the backbone (10-min bound; SECOND INT8 180 min, run last), 20 tier cells plus the 6 distinct matched FP16 baselines (one pass each).
# CPU: perf stat on preprocess and encode for the 20 tier cells (100 repeats each).
# Resumable: a run with hardware.json is skipped. Stops on the first failed run (its directory is kept for review).
# Touch OUT_DIR/PAUSE to stop cleanly between runs. Profiler timings are never latency.
set -u
DIR=$1 CORE=${2:-2}
INVENTORY=experiments/phase_a_setup/2026-11-01-a5-review/inventory.json
CONTRACT=experiments/phase_a_setup/2026-11-01-a5-review/contract.json
LOG=$DIR/driver.log
# Distinct matched FP16 baselines: one per separate backend family (the tier named selects that family's baseline).
declare -A MATCHED=([pointpillars_kitti]="int8 fp4" [second_kitti]="bf16" [pointpillars_nuscenes]="int8 fp4" [dsvt_kitti]="fp8")
RUNS=()
for CONFIG in pointpillars_kitti second_kitti pointpillars_nuscenes dsvt_kitti; do
  for P in fp16 bf16 fp8 int8 fp4; do
    # SECOND INT8 (runtime-compiled spconv kernels) needs ~16 s per kernel under Nsight kernel replay; Sameer approved
    # a 3-hour bound for this one run (2026-11-08). It runs last so the rest are not held behind it.
    [ "$CONFIG $P" = "second_kitti int8" ] && continue
    RUNS+=("$CONFIG $P gpu backbone - 10")
  done
  for M in ${MATCHED[$CONFIG]}; do RUNS+=("$CONFIG fp16 gpu backbone $M 10"); done
  for P in fp16 bf16 fp8 int8 fp4; do for STAGE in preprocess encode; do RUNS+=("$CONFIG $P cpu $STAGE - 10"); done; done
done
RUNS+=("second_kitti int8 gpu backbone - 180")
for RUN in "${RUNS[@]}"; do
  read -r CONFIG P MODE STAGE M TIMEOUT <<< "$RUN"
  NAME=$CONFIG-$P-$MODE-$STAGE; [ "$M" != "-" ] && NAME=$CONFIG-fp16-matched-$M-$MODE-$STAGE
  OUT=$DIR/$NAME
  if [ -f "$OUT/hardware.json" ]; then continue; fi
  if [ -e "$DIR/PAUSE" ]; then echo "$(date -u +%FT%TZ) paused before $NAME" >> "$LOG"; exit 3; fi
  if [ -e "$OUT" ]; then echo "$(date -u +%FT%TZ) $NAME exists without hardware.json; review it" >> "$LOG"; exit 2; fi
  EXTRA=(); [ "$M" != "-" ] && EXTRA=(--matched-baseline "$M")
  echo "$(date -u +%FT%TZ) start $NAME" >> "$LOG"
  docker run --gpus all --rm --cap-add SYS_ADMIN --cap-add PERFMON -v "$(pwd)":/workspace \
    -v /sys/devices/virtual/powercap:/host-powercap:ro -e PYTHONPATH=/workspace -e LOGBASE="$DIR/logs-$NAME" -e DIRP="$DIR" \
    -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -w /workspace --shm-size 8g bmq:sparse-int8 \
    bash -c 'python -m scripts.profile_active_study "$@" > /tmp/o 2> /tmp/e; s=$?; cp /tmp/o "$LOGBASE.stdout.txt"; cp /tmp/e "$LOGBASE.stderr.txt"; chown -R 1000:1000 "$DIRP"; exit $s' _ \
    --inventory "$INVENTORY" --precision-contract "$CONTRACT" --config "$CONFIG" --precision "$P" "${EXTRA[@]}" \
    --mode "$MODE" --stage "$STAGE" --core "$CORE" --timeout-minutes "$TIMEOUT" --output "$OUT" \
    < /dev/null
  STATUS=$?
  echo "$(date -u +%FT%TZ) end $NAME exit=$STATUS" >> "$LOG"
  [ $STATUS -ne 0 ] && exit $STATUS
done
echo "$(date -u +%FT%TZ) T5 complete (${#RUNS[@]} runs)" >> "$LOG"
