"""Controller speed fixes (approved 2026-11-17) on the committed PP KITTI traces, test role, 5 seeds x 5 tiers.

Variants, all with the hyperparameters chosen on validation in experiments/phase_c/2026-11-17-controller-evaluation:
  kernel          KernelQ as reported in T3 (reference timing on this machine and run)
  kernel_fast     FastKernelQ: same estimates (decisions must match `kernel` frame for frame), vectorized and cached
  kernel_fast_g0  FastKernelQ with gamma = 0 (the problem is close to a contextual bandit: an action only changes the
                  "current setting" features of the next state)
  kernel_grid     the pretrained kernel Q compiled into a lookup grid (12 bins per continuous feature over the
                  training range, cell centres), then frozen and greedy: O(1) decisions, no online learning
Overhead on the critical path is reported three ways: inline (decision + update after the frame, as in T3); overlapped
on a second core with everything before NMS (full - post-processing, per frame); overlapped on the same core only with
the GPU backbone (Phase B marginal backbone time per tier). Overlap is modelled from the traces, not measured in a
running pipeline.
"""
import argparse
import itertools
import json
from pathlib import Path
import statistics
import time
import numpy as np
from scripts.run_controllers import ALPHA, GAMMA, RADIUS, order, pretrain
from src.autotuner.env import ACTIONS, FIXED, SETTINGS, TIERS, Features, Quality, Traces, label, run_episode
from src.autotuner.learners import FastKernelQ, KernelQ

EVAL = Path("experiments/phase_c/2026-11-17-controller-evaluation")
BINS = 12


class GridQ:
    """Frozen lookup compiled from a pretrained kernel learner: values at cell centres, greedy over eligible actions."""

    def __init__(self, learner, features, train_cont):
        self.lo, self.hi = train_cont.min(0), train_cont.max(0)
        self.width = (self.hi - self.lo) / BINS
        centres = [self.lo[i] + self.width[i] * (np.arange(BINS) + 0.5) for i in range(len(self.lo))]
        self.table = {}
        tick = time.perf_counter()
        for tier, setting in itertools.product(TIERS, SETTINGS):
            onehot = features.vector(tier, setting, features.initial(tier, setting), 0.0)[:10]
            values = np.full((BINS,) * len(self.lo) + (len(ACTIONS),), np.nan)
            for cell in itertools.product(range(BINS), repeat=len(self.lo)):
                state = np.concatenate([onehot, [centres[i][c] for i, c in enumerate(cell)]])
                for a, action in enumerate(ACTIONS):
                    v = learner.value(state, action)
                    values[cell + (a,)] = np.nan if v is None else v
            self.table[onehot.tobytes()] = values
        self.build_s = time.perf_counter() - tick

    def act(self, state, choices):
        tick = time.perf_counter()
        cell = tuple(np.clip(((state[10:] - self.lo) / self.width).astype(int), 0, BINS - 1))
        values = self.table[state[:10].tobytes()][cell]
        best = max((a for a in choices if not np.isnan(values[ACTIONS.index(a)])),
                   key=lambda a: (values[ACTIONS.index(a)], -ACTIONS.index(a)), default=None)
        return best, (time.perf_counter() - tick) * 1000, best is None

    def update(self, *args):
        return 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--traces", type=Path, default=Path("experiments/phase_c/2026-11-16-controller-traces"))
    parser.add_argument("--calibration", type=Path, default=Path("experiments/phase_c/2026-11-15-calibration"))
    parser.add_argument("--phase-b", type=Path, default=Path("experiments/phase_b/2026-11-01-pointpillars_kitti/summary/summary.json"))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    chosen = json.loads((EVAL / "run.json").read_text())["chosen_kernel"]
    roles = {r: Traces([args.traces / f"{t}-controller_{r}" for t in TIERS]) for r in ("train", "test")}
    quality = Quality([args.calibration / t for t in TIERS])
    switch_ms = statistics.median(json.loads((args.calibration / t / "run.json").read_text())["switch_cost_ms"] for t in TIERS)
    frames = {r: roles[r].frames[TIERS[0]] for r in roles}
    train, test = roles["train"], roles["test"]
    features = Features(train, TIERS, frames["train"], quality)
    dim = len(features.vector(TIERS[0], FIXED, features.initial(TIERS[0], FIXED), 0.0))
    cont = np.array([features.vector(t, s, {"prev_total_ms": train.latency(t, f, s), "prev_share": train.share(t, f, s)},
                                     train.points[f])[10:] for t in TIERS for f in frames["train"] for s in SETTINGS])
    backbone = {t: json.loads(args.phase_b.read_text())["tiers"][t]["marginal_ms"]["backbone"] for t in TIERS}
    make = lambda cls, seed, gamma=GAMMA: cls(dim=dim, sigma=chosen["sigma"], k=chosen["k"], radius=RADIUS, gamma=gamma,
                                               alpha=ALPHA, epsilon=chosen["epsilon"], seed=seed)
    rows, mismatches, grid_build = [], 0, []
    for seed in range(args.seeds):
        learners = {"kernel": make(KernelQ, seed), "kernel_fast": make(FastKernelQ, seed),
                    "kernel_fast_g0": make(FastKernelQ, seed, gamma=0.0)}
        pretrain_s = {}
        for name, learner in learners.items():
            tick = time.perf_counter()
            pretrain(learner, train, quality, features, frames["train"], seed, switch_ms)
            pretrain_s[name] = time.perf_counter() - tick
        grid = GridQ(learners["kernel_fast"], features, cont)  # compiled before any test-time learning
        grid_build.append(grid.build_s)
        learners["kernel_grid"] = grid
        for tier in TIERS:
            ordered = order(frames["test"], tier, f"eval{seed}")
            episodes = {name: run_episode(test, quality, features, tier, ordered, p, switch_ms, learn=name != "kernel_grid")
                        for name, p in learners.items()}
            mismatches += sum(a["setting"] != b["setting"] for a, b in zip(episodes["kernel"], episodes["kernel_fast"]))
            for name, records in episodes.items():
                overhead = [r["decision_ms"] + r["update_ms"] for r in records]
                pre_nms = [test.lat[(tier, r["frame"], r["setting"])] - test.post[(tier, r["frame"], r["setting"])]
                           for r in records]
                rows.append({"variant": name, "seed": seed, "tier": tier,
                             "frame_ms": statistics.mean(r["latency_ms"] for r in records),
                             "decision_ms": statistics.mean(r["decision_ms"] for r in records),
                             "update_ms": statistics.mean(r["update_ms"] for r in records),
                             "inline_ms": statistics.mean(overhead),
                             "hidden_other_core_ms": statistics.mean(max(0.0, o - w) for o, w in zip(overhead, pre_nms)),
                             "hidden_same_core_ms": statistics.mean(max(0.0, o - backbone[tier]) for o in overhead),
                             "p99_overhead_ms": float(np.percentile(overhead, 99)),
                             "share_threshold_03": statistics.mean(r["setting"].endswith("@0.3") for r in records),
                             "share_at_fixed": statistics.mean(r["setting"] == label(FIXED) for r in records),
                             "pretrain_s": pretrain_s.get(name)})
        print(f"seed {seed} done; grid build {grid.build_s:.1f} s; mismatches so far {mismatches}", flush=True)
    args.output.mkdir(parents=True)
    summary = {}
    for name in ("kernel", "kernel_fast", "kernel_fast_g0", "kernel_grid"):
        sel = [r for r in rows if r["variant"] == name]
        summary[name] = {k: statistics.mean(r[k] for r in sel) for k in
                         ("frame_ms", "decision_ms", "update_ms", "inline_ms", "hidden_other_core_ms",
                          "hidden_same_core_ms", "p99_overhead_ms", "share_threshold_03", "share_at_fixed")}
    record = {"kind": "controller_speed", "chosen": chosen, "seeds": args.seeds, "bins": BINS,
              "decision_mismatches_kernel_vs_fast": mismatches, "grid_build_s": grid_build,
              "backbone_ms": backbone, "summary": summary, "rows": rows}
    (args.output / "speed.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"mismatches": mismatches, "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
