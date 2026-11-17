"""Robustness point 7 (METHODOLOGY.md): Q-estimate stability during pretraining, 5 seeds, kernel and plain-table TD.

Re-runs the same deterministic pretraining as scripts/run_controllers.py (same seeds, parameters, features and edges)
and records Q at the 5 fixed probe states (one per tier, FIXED setting, first training frame) for all 5 actions every
CHECK_EVERY updates. Stability: max |Q_t - Q_{t-1}| over probe pairs supported at both checkpoints. A run has stabilized
at the first checkpoint after which every later change stays below TOL. TOL = 0.5 Q-units, fixed before this run:
half the 0.96-unit FP4 hold-vs-switch gap measured in experiments/phase_c/2026-11-17-fp4-controller-diagnosis.
Writes OUT/convergence_seeds.csv (one row per seed, learner, checkpoint) and prints a per-learner summary.
Usage: python -m scripts.controller_convergence EVALUATION_DIR
"""
import csv
import json
import statistics
import sys
from pathlib import Path
import numpy as np
from scripts.run_controllers import CHECK_EVERY, make, pretrain
from src.autotuner.env import ACTIONS, FIXED, TIERS, Features, Quality, Traces

TOL = 0.5
SEEDS = 5


def stabilized_at(changes):
    """Index of the first checkpoint after which every change is below TOL, or None if the last change is not."""
    for i in range(len(changes)):
        if all(c < TOL for c in changes[i:]):
            return i
    return None


def main():
    out = Path(sys.argv[1])
    run = json.loads((out / "run.json").read_text())
    traces = Path("experiments/phase_c/2026-11-16-controller-traces")
    calibration = Path("experiments/phase_c/2026-11-15-calibration")
    train = Traces([traces / f"{t}-controller_train" for t in TIERS])
    quality = Quality([calibration / t for t in TIERS])
    switch_ms = run["switch_ms"]
    frames = train.frames[TIERS[0]]
    features = Features(train, TIERS, frames, quality)
    probes = [features.vector(t, FIXED, features.initial(t, FIXED), train.points[frames[0]]) for t in TIERS]
    edges = [np.array(e) for e in run["table_edges"]]
    learners = {"kernel_q": ("kernel", run["chosen_kernel"]), "table_q": ("table", {"epsilon": run["chosen_table_epsilon"]})}
    rows = []
    for name, (kind, params) in learners.items():
        for seed in range(SEEDS):
            snapshots, seen = [], {"n": 0}

            def probe(policy):
                seen["n"] += 1
                if seen["n"] % CHECK_EVERY == 0:
                    snapshots.append([[policy.value(v, a) for a in ACTIONS] for v in probes])
            learner = make(kind, params, features, edges, seed)
            pretrain(learner, train, quality, features, frames, seed, switch_ms, probe=probe)
            for i in range(1, len(snapshots)):
                pairs = [(a, b) for pa, pb in zip(snapshots[i - 1], snapshots[i]) for a, b in zip(pa, pb)
                         if a is not None and b is not None]
                rows.append({"learner": name, "seed": seed, "checkpoint": i, "updates": (i + 1) * CHECK_EVERY,
                             "max_abs_change": max(abs(a - b) for a, b in pairs) if pairs else None,
                             "supported_pairs": len(pairs)})
    with (out / "convergence_seeds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)
    for name in learners:
        points = []
        for seed in range(SEEDS):
            mine = [r for r in rows if r["learner"] == name and r["seed"] == seed]
            changes = [r["max_abs_change"] if r["max_abs_change"] is not None else float("inf") for r in mine]
            at = stabilized_at(changes)
            points.append(None if at is None else mine[at]["updates"])
            late = changes[len(changes) // 2:]
            print(f"{name} seed {seed}: stabilized at {points[-1]} updates; second-half max change "
                  f"{max(late):.3f}, share of second-half checkpoints >= TOL {np.mean([c >= TOL for c in late]):.3f}")
        done = [p for p in points if p is not None]
        print(f"{name}: stabilized in {len(done)}/{SEEDS} seeds"
              + (f", updates mean {statistics.mean(done):.0f} sd {statistics.pstdev(done):.0f}" if done else ""))


if __name__ == "__main__":
    main()
