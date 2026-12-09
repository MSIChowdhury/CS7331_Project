#!/usr/bin/env bash
# Run E1 then E2. Predictions are committed before their held-out runs. Clocks reset on every container exit.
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
  echo "== E1 $s $(date +%T)"
  gpu $s "$PY calibrate --setting $s --output $OUT/cal-$s.json"
  gpu none "$PY predict-clock --calibration $OUT/cal-$s.json --reference $OUT/cal-none.json --output $OUT/pred-$s.json"
  commit $OUT/pred-$s.json $OUT/cal-$s.json
  gpu $s "for r in 1 2 3; do $PY heldout --prediction $OUT/pred-$s.json --output $OUT/run-$s-\$r.json > $OUT/log-run-$s-\$r.txt; done"
done
echo "== E2 fit $(date +%T)"
gpu none "$PY fit-formats --output $OUT/fit-formats.json > $OUT/log-fit-formats.txt"
gpu none "$PY predict-formats --fit $OUT/fit-formats.json --output $OUT/pred-formats.json"
commit $OUT/pred-formats-int8.json $OUT/pred-formats-fp8.json $OUT/fit-formats.json
gpu none "for r in 1 2 3; do $PY heldout --formats --prediction $OUT/pred-formats-int8.json --output $OUT/run-formats-\$r.json > $OUT/log-run-formats-\$r.txt; done"
echo "== done $(date +%T)"
