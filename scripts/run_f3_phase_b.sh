#!/usr/bin/env bash
# Phase B F3 rerun (STATUS 2026-11-21 P1-P3): the four configurations' FP4 + matched FP16* schedules, one after another,
# on the F3 glue. Resumable (per-shard, see run_phase_b_schedule.sh). Usage: scripts/run_f3_phase_b.sh [CORE]
set -u
CORE=${1:-2}
B=experiments/phase_b/2026-11-21-f3-rerun
A=experiments/phase_a_setup/2026-11-01-a5-review
for CONFIG in pointpillars_kitti second_kitti pointpillars_nuscenes dsvt_kitti; do
  MODULE=scripts.run_f3_study scripts/run_phase_b_schedule.sh "$B/$CONFIG" "$A/inventory.json" "$A/contract.json" "$CONFIG" "$CORE" || exit $?
done
