#!/usr/bin/env bash
# C2 (STATUS.md): PP KITTI controller_test traces (first 100 frames, FP16 and FP4) while a second container loops
# 4096^2 FP16 GEMMs on the same GPU (scripts/cotenant_load.py). Usage: scripts/run_cotenant_traces.sh OUT [CORE]
set -u
DIR=$1 CORE=${2:-2}
TIERS=${TIERS:-fp16 fp4} GLUE=${GLUE:-pinned}  # R5 (STATUS): TIERS=fp4 GLUE=f3
LOG=$DIR/driver.log
mkdir -p "$DIR/pointpillars_kitti"
# The co-tenant is pinned off the traced core so the contention is GPU-only.
stop() { docker stop bmq-cotenant >/dev/null 2>&1; echo "$(date -u +%FT%TZ) co-tenant stopped" >> "$LOG"; }
trap stop EXIT
docker run -d --rm --name bmq-cotenant --gpus all --cpuset-cpus 8-15 -v "$(pwd)":/workspace -e PYTHONPATH=/workspace -w /workspace \
  bmq:sparse-int8 python -m scripts.cotenant_load --size 4096 --log "$DIR/cotenant.log" >/dev/null || exit 1
echo "$(date -u +%FT%TZ) co-tenant started" >> "$LOG"
sleep 60  # let the load reach steady state before any timing
for TIER in $TIERS; do
  OUT=$DIR/pointpillars_kitti/$TIER-controller_test
  [ -e "$OUT" ] && { echo "$(date -u +%FT%TZ) $OUT exists; review it" >> "$LOG"; exit 2; }
  echo "$(date -u +%FT%TZ) start $TIER" >> "$LOG"
  docker run --gpus all --rm -v "$(pwd)":/workspace -e PYTHONPATH=/workspace -e LOGF="$DIR/logs-$TIER.txt" -e DIRP="$DIR" \
    -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -w /workspace --shm-size 8g bmq:sparse-int8 \
    bash -c 'python -m scripts.calibrate_controller "$@" > /tmp/o 2>&1; s=$?; cp /tmp/o "$LOGF"; chown -R 1000:1000 "$DIRP"; exit $s' _ \
    --config pointpillars_kitti --tier "$TIER" --role controller_test --frames 100 --core "$CORE" --output "$OUT" \
    --cotenant "scripts/cotenant_load.py 4096 FP16 GEMM loop" --glue "$GLUE"
  STATUS=$?
  echo "$(date -u +%FT%TZ) end $TIER exit=$STATUS" >> "$LOG"
  [ $STATUS -ne 0 ] && exit 1
done
echo "$(date -u +%FT%TZ) all done" >> "$LOG"
