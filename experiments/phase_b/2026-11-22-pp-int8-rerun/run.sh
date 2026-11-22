#!/usr/bin/env bash
# R6 (STATUS 2026-11-22): PP INT8 (tuned, re-registered) + its matched FP16, interleaved, 200 sweep frames, Phase B worker.
set -u
B=experiments/phase_b/2026-11-22-pp-int8-rerun; R=experiments/phase_a_setup/2026-11-22-pp-int8-tuned-registration
for CONFIG in pointpillars_kitti pointpillars_nuscenes; do
  scripts/run_phase_b_schedule.sh "$B/$CONFIG" "$R/inventory.json" "$R/contract.json" "$CONFIG" || exit $?
done
