#!/usr/bin/env bash
# E1b then E2 (after the E1 amendment). Predictions committed before their held-out runs; clocks reset on exit.
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=experiments/phase_b/2026-12-09-breakeven-generality
D="docker run --rm --gpus all --privileged -v $(pwd):/workspace -w /workspace bmq:sparse-int8"
PY="python -m scripts.breakeven_generality"
lock() { case $1 in none) echo true;; mem) echo "nvidia-smi -lmc 7001";; sm) echo "nvidia-smi -lgc 1500,1500";;
         both) echo "nvidia-smi -lmc 7001 && nvidia-smi -lgc 1500,1500";; esac; }
gpu() { $D bash -c "trap 'nvidia-smi -rgc >/dev/null; nvidia-smi -rmc >/dev/null; chown -R $(id -u):$(id -g) $OUT' EXIT; $(lock $1) >/dev/null && $2"; }
commit() { git add "$@" && git commit -q -m "exp(breakeven): pre-declared prediction $(basename "$1")

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01DEAS3u8Ck2EGtiUX2x2MUH"; }
for s in none mem sm both; do
  gpu none "$PY predict-clock --points e1b --calibration $OUT/cal-$s.json --reference $OUT/cal-none.json --output $OUT/pred-e1b-$s.json"
done
commit $OUT/pred-e1b-*.json
for s in none mem sm both; do
  echo "== E1b $s $(date +%T)"
  gpu $s "for r in 1 2 3; do $PY heldout --prediction $OUT/pred-e1b-$s.json --output $OUT/run-e1b-$s-\$r.json > $OUT/log-run-e1b-$s-\$r.txt; done"
done
echo "== E2 fit $(date +%T)"
gpu none "$PY fit-formats --output $OUT/fit-formats.json > $OUT/log-fit-formats.txt"
gpu none "$PY predict-formats --fit $OUT/fit-formats.json --output $OUT/pred-formats.json"
commit $OUT/pred-formats-int8.json $OUT/pred-formats-fp8.json $OUT/fit-formats.json
gpu none "for r in 1 2 3; do $PY heldout --formats --prediction $OUT/pred-formats-int8.json --output $OUT/run-formats-\$r.json > $OUT/log-run-formats-\$r.txt; done"
echo "== done $(date +%T)"
