"""Phase C controller evaluation on measured PP KITTI traces (METHODOLOGY.md, Tabular Q-Learning Autotuner).

Roles: memory pretraining on controller_train, hyperparameters on controller_validation, reported results on
controller_test only (robustness pt 2). Every policy replays the same seeded frame order per (tier, seed).
Policies: fixed floor (CPU@0.5), rule-based, discrete-table Q, kernel Q, and controls (kernel gamma=0, kernel
uniform weights, kernel without stage-timing features); static OpenPCDet default (gpu@0.1, outside the action set).
Outputs (OUT): results.csv (one row per policy/tier/seed), sensitivity.csv, convergence.json, run.json.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import statistics
import numpy as np
from src.autotuner.env import ACTIONS, FIXED, TIERS, Features, Quality, Traces, label, run_episode
from src.autotuner.learners import Fixed, KernelQ, Rule, TableQ
from src.autotuner.reference import discounted, hindsight
from src.autotuner.rule_based import CALIBRATED_FASTER_NMS

GAMMA, ALPHA = 0.9, 0.1
GRID = {"sigma": (0.5, 1.0, 2.0), "k": (10, 25, 50), "epsilon": (0.02, 0.05, 0.1)}
EPOCHS = 10            # offline pretraining passes over the training role, per tier
OFFLINE_EPSILON = 0.3  # coverage exploration during offline pretraining (training data only)
RADIUS = 2.0           # support radius in standardized units, fixed before evaluation
CHECK_EVERY = 25       # convergence checkpoint interval (robustness pt 7)


def order(frames, tier, seed):
    rng = random.Random(f"{seed}-{tier}")
    frames = list(frames); rng.shuffle(frames)
    return frames


def make(kind, params, features, edges, seed):
    common = dict(gamma=params.get("gamma", GAMMA), alpha=ALPHA, epsilon=params["epsilon"], seed=seed)
    if kind == "table":
        return TableQ(edges=edges, **common)
    dim = len(features.vector(TIERS[0], FIXED, features.initial(TIERS[0], FIXED), 0.0))
    return KernelQ(dim=dim, sigma=params["sigma"], k=params["k"], radius=RADIUS,
                   uniform=params.get("uniform", False), **common)


def pretrain(learner, traces, quality, features, frames, seed, switch_ms, probe=None):
    learner.offline, epsilon = True, learner.epsilon
    learner.epsilon = OFFLINE_EPSILON
    for epoch in range(EPOCHS):
        for tier in TIERS:
            run_episode(traces, quality, features, tier, order(frames, tier, f"pre{seed}-{epoch}"), learner, switch_ms,
                        observe=probe)
        learner.repair()
    learner.offline, learner.epsilon = False, epsilon
    return len(learner.deferred)


def summarize(records, gamma, g_ref, g_fixed, ref_mean_ms):
    latency = [r["latency_ms"] + r["decision_ms"] + r["update_ms"] for r in records]
    g = discounted([r["reward"] for r in records], gamma)
    denominator = g_ref - g_fixed
    return {"mean_latency_ms": statistics.mean(latency), "p95_latency_ms": float(np.percentile(latency, 95)),
            "modelled_mean_latency_ms": statistics.mean(r["latency_ms"] for r in records),
            "decision_ms_mean": statistics.mean(r["decision_ms"] for r in records),
            "update_ms_mean": statistics.mean(r["update_ms"] for r in records),
            "deadline_misses": sum(r["deadline_miss"] for r in records),
            "lookup_violations": sum(r["lookup_violation"] for r in records),
            "fallbacks": sum(r["fallback"] for r in records), "frames": len(records),
            "switches": sum(a["setting"] != b["setting"] for a, b in zip(records, records[1:])),
            "share_at_fixed": statistics.mean(r["setting"] == label(FIXED) for r in records),
            "return": g, "gap_to_reference": g_ref - g,
            "gap_closure": (g - g_fixed) / denominator if denominator > 0.1 else None,  # undefined when ~0
            "mean_latency_gap_to_undiscounted_reference_ms":
                statistics.mean(r["latency_ms"] for r in records) - ref_mean_ms}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--traces", type=Path, default=Path("experiments/phase_c/2026-11-16-controller-traces"))
    parser.add_argument("--calibration", type=Path, default=Path("experiments/phase_c/2026-11-15-calibration"))
    parser.add_argument("--phase-b", type=Path, default=Path("experiments/phase_b/2026-11-01-pointpillars_kitti/summary/summary.json"))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--grid-seeds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    roles = {r: Traces([args.traces / f"{t}-controller_{r}" for t in TIERS]) for r in ("train", "validation", "test")}
    quality = Quality([args.calibration / t for t in TIERS])
    switch_ms = statistics.median(json.loads((args.calibration / t / "run.json").read_text())["switch_cost_ms"] for t in TIERS)
    frames = {r: roles[r].frames[TIERS[0]] for r in roles}
    train = roles["train"]
    features = Features(train, TIERS, frames["train"], quality)
    ablated = Features(train, TIERS, frames["train"], quality, drop_bottleneck=True)
    probe_vectors = [features.vector(t, FIXED, features.initial(t, FIXED), train.points[frames["train"][0]]) for t in TIERS]
    cont = np.array([features.vector(t, s, {"prev_total_ms": train.latency(t, f, s), "prev_share": train.share(t, f, s)},
                                     train.points[f])[10:] for t in TIERS for f in frames["train"] for s in [FIXED]])
    edges = [np.quantile(cont[:, i], (0.25, 0.5, 0.75)) for i in range(cont.shape[1])]
    edges_ablated = [edges[2]]
    phase_b = json.loads(args.phase_b.read_text())["tiers"]
    faster = CALIBRATED_FASTER_NMS["pointpillars_kitti"]
    args.output.mkdir(parents=True)

    chosen_settings = {}  # (policy, tier, seed) -> {frame: setting}, test role only, for held-out accuracy scoring

    def evaluate(make_policy, role, seeds, feats, learn, name=None):
        """Run make_policy(seed, tier) on role frames; returns rows with hindsight gaps."""
        rows = []
        for seed in range(seeds):
            for tier in TIERS:
                ordered = order(frames[role], tier, f"eval{seed}")
                g_ref, _ = hindsight(roles[role], quality, tier, ordered, GAMMA, switch_ms)
                _, best = hindsight(roles[role], quality, tier, ordered, 1.0, switch_ms)
                ref_mean = statistics.mean(roles[role].latency(tier, f, s) for f, s in zip(ordered, best))
                fixed = run_episode(roles[role], quality, feats, tier, ordered, Fixed(), switch_ms, learn=False)
                g_fixed = discounted([r["reward"] for r in fixed], GAMMA)
                policy = make_policy(seed, tier)
                records = run_episode(roles[role], quality, feats, tier, ordered, policy, switch_ms, learn=learn)
                if name:
                    chosen_settings[f"{name}|{tier}|{seed}"] = {r["frame"]: r["setting"] for r in records}
                rows.append({"seed": seed, "tier": tier, "reference_return": g_ref, "fixed_return": g_fixed,
                             **summarize(records, GAMMA, g_ref, g_fixed, ref_mean)})
        return rows

    memories = {}

    def _pretrained(seed, kind, params, feats, edges_):
        """One pretrained memory per (seed, kind, params, features); reused, so later online learning continues on it."""
        key = (seed, kind, json.dumps(params, sort_keys=True), id(feats))
        if key not in memories:
            learner = make(kind, params, feats, edges_, seed)
            memories[key] = (learner, pretrain(learner, train, quality, feats, frames["train"], seed, switch_ms))
        return memories[key][0]

    # Hyperparameter sensitivity on validation (robustness pt 3): one pretrained memory per (sigma, k, seed).
    sensitivity, trained = [], {}
    for sigma in GRID["sigma"]:
        for k in GRID["k"]:
            for seed in range(args.grid_seeds):
                learner = make("kernel", {"sigma": sigma, "k": k, "epsilon": 0.05}, features, edges, seed)
                pretrain(learner, train, quality, features, frames["train"], seed, switch_ms)
                trained[(sigma, k, seed)] = learner
    for sigma in GRID["sigma"]:
        for k in GRID["k"]:
            for epsilon in GRID["epsilon"]:
                def policy(seed, tier, sigma=sigma, k=k, epsilon=epsilon):
                    learner = trained[(sigma, k, seed)]
                    learner.epsilon = epsilon
                    return learner
                rows = evaluate(policy, "validation", args.grid_seeds, features, learn=False)
                sensitivity.append({"sigma": sigma, "k": k, "epsilon": epsilon,
                                    "mean_return": statistics.mean(r["return"] for r in rows),
                                    "mean_latency_ms": statistics.mean(r["mean_latency_ms"] for r in rows),
                                    "lookup_violations": sum(r["lookup_violations"] for r in rows)})
    best = max(sensitivity, key=lambda r: (r["mean_return"], -r["sigma"], -r["k"]))
    chosen = {"sigma": best["sigma"], "k": best["k"], "epsilon": best["epsilon"]}
    # Table epsilon on validation, from its own validation-only memories (tag keeps them apart from test memories).
    table_eps = max(GRID["epsilon"], key=lambda e: statistics.mean(r["return"] for r in evaluate(
        lambda s, t, e=e: _pretrained(s, "table", {"epsilon": e, "tag": "validation"}, features, edges),
        "validation", args.grid_seeds, features, False)))

    # Reported test results: online adaptation with exploration (learn=True), frozen quality lookup.
    policies = {
        "fixed": (lambda s, t: Fixed(), features, False),
        "rule": (lambda s, t: Rule(t, faster, features, phase_b[t]["bottleneck"]), features, False),
        "table_q": (lambda s, t: _pretrained(s, "table", {"epsilon": table_eps}, features, edges), features, True),
        "kernel_q": (lambda s, t: _pretrained(s, "kernel", chosen, features, edges), features, True),
        "kernel_q_gamma0": (lambda s, t: _pretrained(s, "kernel", {**chosen, "gamma": 0.0}, features, edges), features, True),
        "kernel_q_uniform": (lambda s, t: _pretrained(s, "kernel", {**chosen, "uniform": True}, features, edges), features, True),
        "kernel_q_no_stage_features": (lambda s, t: _pretrained(s, "kernel", chosen, ablated, edges_ablated), ablated, True),
    }
    results = []
    for name, (factory, feats, learn) in policies.items():
        for row in evaluate(factory, "test", args.seeds, feats, learn, name):
            results.append({"policy": name, **row})
    test = roles["test"]
    for tier in TIERS:  # static external baseline, outside the action set
        lat = [test.latency(tier, f, ("gpu", 0.1)) for f in frames["test"]]
        results.append({"policy": "openpcdet_default_gpu@0.1", "seed": None, "tier": tier,
                        "mean_latency_ms": statistics.mean(lat), "p95_latency_ms": float(np.percentile(lat, 95)),
                        "deadline_misses": sum(x > 100 for x in lat), "frames": len(lat)})

    # Convergence (robustness pt 7): Q at fixed probe states every CHECK_EVERY updates during pretraining.
    checkpoints, seen = [], {"n": 0}
    learner = make("kernel", chosen, features, edges, 0)

    def probe(policy):
        seen["n"] += 1
        if seen["n"] % CHECK_EVERY == 0:
            checkpoints.append([[policy.value(v, a) for a in ACTIONS] for v in probe_vectors])
    pretrain(learner, train, quality, features, frames["train"], 0, switch_ms, probe=probe)

    fields = sorted({k for r in results for k in r}, key=lambda k: (k not in ("policy", "tier", "seed"), k))
    with (args.output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields); writer.writeheader(); writer.writerows(results)
    with (args.output / "sensitivity.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(sensitivity[0])); writer.writeheader(); writer.writerows(sensitivity)
    (args.output / "policy_settings.json").write_text(json.dumps(chosen_settings) + "\n")
    (args.output / "convergence.json").write_text(json.dumps({"every": CHECK_EVERY, "probe_tiers": list(TIERS),
                                                              "checkpoints": checkpoints}) + "\n")
    deferred = {f"{k[1]}:{k[2]}:seed{k[0]}:features{'-ablated' if k[3] == id(ablated) else ''}": v[1]
                for k, v in memories.items()}
    (args.output / "run.json").write_text(json.dumps({
        "kind": "phase_c_controller_evaluation", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gamma": GAMMA, "alpha": ALPHA, "epochs": EPOCHS, "offline_epsilon": OFFLINE_EPSILON, "radius": RADIUS,
        "grid": GRID, "chosen_kernel": chosen, "chosen_table_epsilon": table_eps, "switch_ms": switch_ms,
        "seeds": args.seeds, "grid_seeds": args.grid_seeds, "frames": {r: len(f) for r, f in frames.items()},
        "table_edges": [e.tolist() for e in edges], "deferred_after_pretraining": deferred,
        "faster_nms": faster, "rule_bottleneck": {t: phase_b[t]["bottleneck"] for t in TIERS}}, indent=2) + "\n")
    print(json.dumps({"chosen": chosen, "table_epsilon": table_eps}))


if __name__ == "__main__":
    main()
