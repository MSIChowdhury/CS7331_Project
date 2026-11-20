"""Zero-shot cross-configuration transfer of the Phase C controllers (AGENTS.md robustness point 6; STATUS.md T1-T3).

Everything learned or calibrated comes from PP KITTI only: pretrained memories (controller_train, 5 tiers, the
validation-chosen hyperparameters of the 2026-11-17 evaluation), feature standardization, the quality/safety lookup
and the rule's faster NMS placement. Policies then run, unchanged and still adapting online as in Phase C, on the
measured controller_test traces of each target configuration (scripts/calibrate_controller.py --config TARGET).
The rule reads each target's Phase B dominant stage, a measured input rather than a trained one.
  python -m scripts.run_transfer --target-traces DIR --output OUT
DIR holds <config>/<tier>-controller_test runs. Outputs: results.csv, policy_settings.json, run.json.

Labelled extra conditions (STATUS 2026-11-21 R3/R4; the zero-shot condition above is unchanged and stays reported):
  --condition target_calibrated --target-calibration CAL: memories and standardization still from the source, but each
    target's quality lookup comes from its own calibration split (CAL/<config>/<tier>-calibration) and its reference
    operating point (fixed policy, fallback, episode start, drop baseline) is the most accurate of the six settings
    there (ties within 0.1 mAP -> lower median calibration latency).
  --condition target_tuned --target-calibration CAL --target-tuning TUNE: additionally, memories pretrained on the
    target's controller_train traces and hyperparameters chosen on its controller_validation traces
    (TUNE/<config>/<tier>-controller_{train,validation}), same grid, epochs and selection rule as run_controllers.py.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import copy
import numpy as np
from scripts.run_controllers import ALPHA, EPOCHS, GAMMA, GRID, OFFLINE_EPSILON, RADIUS, order, pretrain, summarize, make
from src.autotuner import env
from src.autotuner.env import FIXED, SETTINGS, TIERS, Features, Quality, Traces, label, run_episode
from src.autotuner.learners import Fixed, KernelQ, Rule, TableQ
from src.autotuner.reference import discounted, hindsight
from src.autotuner.rule_based import CALIBRATED_FASTER_NMS

SOURCE = Path("experiments/phase_c")
PHASE_B = {"pointpillars_kitti": "2026-11-01-pointpillars_kitti",  # C2: the source itself under a GPU co-tenant
           "second_kitti": "2026-11-01-second_kitti", "pointpillars_nuscenes": "2026-11-02-pointpillars_nuscenes",
           "dsvt_kitti": "2026-11-03-dsvt_kitti"}


def reference_setting(calibration_run):
    """Most accurate of the six settings on a calibration split; ties within 0.1 mAP -> lower median latency."""
    record = json.loads((calibration_run / "run.json").read_text())
    accuracy = {s: record["accuracy"][label(s)]["map_moderate"] for s in SETTINGS}
    latency = {}
    for row in csv.DictReader((calibration_run / "results.csv").open()):
        if row["measurement"] == "full":
            latency.setdefault(row["setting"], []).append(float(row["latency_median_ms"]))
    best = max(accuracy.values())
    return min((s for s in SETTINGS if accuracy[s] >= best - 0.1), key=lambda s: statistics.median(latency[label(s)]))


def learner_for(kind, params, features, edges, seed, tier):
    """run_controllers.make for a lookup that holds only the target tier (make() probes TIERS[0])."""
    common = dict(gamma=params.get("gamma", GAMMA), alpha=ALPHA, epsilon=params["epsilon"], seed=seed)
    if kind == "table":
        return TableQ(edges=edges, **common)
    dim = len(features.vector(tier, env.FIXED, features.initial(tier, env.FIXED), 0.0))
    return KernelQ(dim=dim, sigma=params["sigma"], k=params["k"], radius=RADIUS, uniform=False, **common)


def pretrain_tier(learner, traces, quality, features, frames, tier, seed, switch_ms):
    """run_controllers.pretrain restricted to one tier (target traces hold only the tier being tuned)."""
    learner.offline, epsilon = True, learner.epsilon
    learner.epsilon = OFFLINE_EPSILON
    for epoch in range(EPOCHS):
        run_episode(traces, quality, features, tier, order(frames, tier, f"pre{seed}-{epoch}"), learner, switch_ms)
        learner.repair()
    learner.offline, learner.epsilon = False, epsilon
    return learner


def tune(train, validation, quality, tier, switch_ms, grid_seeds=3):
    """Target-tuned memories (R4): target standardization, edges, pretraining and validation-chosen hyperparameters,
    with run_controllers.py's grid and selection rule (max validation return; ties -> smaller sigma, then smaller k)."""
    tf, vf = train.frames[tier], validation.frames[tier]
    features = Features(train, [tier], tf, quality)
    cont = np.array([features.vector(tier, env.FIXED, {"prev_total_ms": train.latency(tier, f, env.FIXED),
                                                       "prev_share": train.share(tier, f, env.FIXED)}, train.points[f])[10:]
                     for f in tf])
    edges = [np.quantile(cont[:, i], (0.25, 0.5, 0.75)) for i in range(cont.shape[1])]

    def val_return(make_learner):
        out = []
        for seed in range(grid_seeds):
            learner = make_learner(seed)
            records = run_episode(validation, quality, features, tier, order(vf, tier, f"eval{seed}"), learner,
                                  switch_ms, learn=False)
            out.append(discounted([r["reward"] for r in records], GAMMA))
        return statistics.mean(out)
    trained = {(sg, k, seed): pretrain_tier(learner_for("kernel", {"sigma": sg, "k": k, "epsilon": 0.05}, features,
                                                        edges, seed, tier), train, quality, features, tf, tier, seed,
                                            switch_ms)
               for sg in GRID["sigma"] for k in GRID["k"] for seed in range(grid_seeds)}
    sensitivity = []
    for sg in GRID["sigma"]:
        for k in GRID["k"]:
            for eps in GRID["epsilon"]:
                def pick(seed, sg=sg, k=k, eps=eps):
                    learner = trained[(sg, k, seed)]; learner.epsilon = eps
                    return learner
                sensitivity.append({"sigma": sg, "k": k, "epsilon": eps, "mean_return": val_return(pick)})
    best = max(sensitivity, key=lambda r: (r["mean_return"], -r["sigma"], -r["k"]))
    kernel = {"sigma": best["sigma"], "k": best["k"], "epsilon": best["epsilon"]}
    table_eps = max(GRID["epsilon"], key=lambda e: val_return(lambda seed, e=e: pretrain_tier(
        learner_for("table", {"epsilon": e}, features, edges, seed, tier), train, quality, features, tf, tier, seed,
        switch_ms)))
    return {"features": features, "edges": edges, "kernel": kernel, "table_epsilon": table_eps, "train": train,
            "sensitivity": sensitivity, "frames": {"train": len(tf), "validation": len(vf)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-traces", type=Path, required=True)
    parser.add_argument("--source-evaluation", type=Path, default=SOURCE / "2026-11-17-controller-evaluation")
    parser.add_argument("--source-traces", type=Path, default=SOURCE / "2026-11-16-controller-traces")
    parser.add_argument("--source-calibration", type=Path, default=SOURCE / "2026-11-15-calibration")
    parser.add_argument("--condition", choices=("zero_shot", "target_calibrated", "target_tuned"), default="zero_shot")
    parser.add_argument("--target-calibration", type=Path, help="CAL/<config>/<tier>-calibration (target_* conditions)")
    parser.add_argument("--target-tuning", type=Path, help="TUNE/<config>/<tier>-controller_{train,validation}")
    parser.add_argument("--tiers", nargs="+", choices=TIERS, help="evaluate only these target tiers")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.condition != "zero_shot" and args.target_calibration is None:
        raise ValueError("target_* conditions need --target-calibration")
    if args.condition == "target_tuned" and args.target_tuning is None:
        raise ValueError("target_tuned needs --target-tuning")
    if args.output.exists():
        raise FileExistsError(args.output)
    source_reference = env.FIXED  # cpu@0.5; captured once: set_reference rebinds the module-level name
    source = json.loads((args.source_evaluation / "run.json").read_text())
    quality = Quality([args.source_calibration / t for t in TIERS])
    train = Traces([args.source_traces / f"{t}-controller_train" for t in TIERS])
    train_frames = train.frames[TIERS[0]]
    features = Features(train, TIERS, train_frames, quality)
    cont = np.array([features.vector(t, FIXED, {"prev_total_ms": train.latency(t, f, FIXED),
                                                "prev_share": train.share(t, f, FIXED)}, train.points[f])[10:]
                     for t in TIERS for f in train_frames])
    edges = [np.quantile(cont[:, i], (0.25, 0.5, 0.75)) for i in range(cont.shape[1])]
    assert np.allclose(np.array(edges), np.array(source["table_edges"])), "source table edges not reproduced"
    switch_ms, seeds = source["switch_ms"], source["seeds"]
    kernel, table = source["chosen_kernel"], {"epsilon": source["chosen_table_epsilon"]}
    faster = CALIBRATED_FASTER_NMS["pointpillars_kitti"]
    args.output.mkdir(parents=True)

    results, chosen_settings, references, tuned_record = [], {}, {}, {}
    for config in PHASE_B:
        if not (args.target_traces / config).is_dir():
            continue
        bottleneck = {t: v["bottleneck"] for t, v in json.loads(
            (Path("experiments/phase_b") / PHASE_B[config] / "summary/summary.json").read_text())["tiers"].items()}
        runs = sorted((args.target_traces / config).glob("*-controller_test"))
        target = Traces(runs)
        for tier in sorted(target.frames):
            if args.tiers and tier not in args.tiers:
                continue
            frames = target.frames[tier]
            # Lookup, reference and features the policies run with on this target (zero-shot: the source's).
            evaluation_quality, evaluation_features, reference = quality, features, source_reference
            tuned = None
            if args.condition != "zero_shot":
                calibration = args.target_calibration / config / f"{tier}-calibration"
                reference = reference_setting(calibration)
                env.set_reference(reference)
                evaluation_quality = Quality([calibration])  # drops relative to the target reference
                evaluation_features = copy.copy(features); evaluation_features.quality = evaluation_quality
                if args.condition == "target_tuned":
                    tuning = args.target_tuning / config
                    tuned = tune(Traces([tuning / f"{tier}-controller_train"]),
                                 Traces([tuning / f"{tier}-controller_validation"]), evaluation_quality, tier, switch_ms)
                    evaluation_features = tuned["features"]
                    tuned_record[f"{config}|{tier}"] = {k: v for k, v in tuned.items() if k not in ("features", "edges", "train")}
                env.set_reference(source_reference)
            references[f"{config}|{tier}"] = label(reference)
            for seed in range(seeds):
                # Fresh source memories per (config, tier, seed): online learning on one target never leaks into another.
                env.set_reference(source_reference)  # source memories are learned under the source reference
                learners = {}
                for name, params in (("table_q", table), ("kernel_q", kernel)):
                    if tuned:
                        env.set_reference(reference)
                        params = {"epsilon": tuned["table_epsilon"]} if name == "table_q" else tuned["kernel"]
                        learners[name] = pretrain_tier(learner_for(name.split("_")[0], params, tuned["features"],
                                                                   tuned["edges"], seed, tier), tuned["train"],
                                                       evaluation_quality, tuned["features"], tuned["train"].frames[tier],
                                                       tier, seed, switch_ms)
                    else:
                        learner = make(name.split("_")[0], params, features, edges, seed)
                        pretrain(learner, train, quality, features, train_frames, seed, switch_ms)
                        learners[name] = learner
                env.set_reference(reference)
                policies = {"fixed": (Fixed(), False),
                            "rule": (Rule(tier, faster, evaluation_features, bottleneck[tier]), False),
                            **{name: (learner, True) for name, learner in learners.items()}}
                ordered = order(frames, tier, f"eval{seed}")
                g_ref, _ = hindsight(target, evaluation_quality, tier, ordered, GAMMA, switch_ms)
                _, best = hindsight(target, evaluation_quality, tier, ordered, 1.0, switch_ms)
                ref_mean = statistics.mean(target.latency(tier, f, s) for f, s in zip(ordered, best))
                g_fixed = discounted([r["reward"] for r in run_episode(
                    target, evaluation_quality, evaluation_features, tier, ordered, Fixed(), switch_ms, learn=False)], GAMMA)
                for name, (policy, learn) in policies.items():
                    records = run_episode(target, evaluation_quality, evaluation_features, tier, ordered, policy, switch_ms,
                                          learn=learn)
                    chosen_settings[f"{config}|{name}|{tier}|{seed}"] = {r["frame"]: r["setting"] for r in records}
                    results.append({"config": config, "policy": name, "tier": tier, "seed": seed,
                                    "condition": args.condition, "reference_setting": label(reference),
                                    "reference_return": g_ref, "fixed_return": g_fixed,
                                    **summarize(records, GAMMA, g_ref, g_fixed, ref_mean)})
            for setting in list(SETTINGS) + [("gpu", 0.1)]:  # every static setting, incl. the OpenPCDet default
                lat = [target.latency(tier, f, setting) for f in frames]
                results.append({"config": config, "policy": "static_" + label(setting), "tier": tier, "seed": None,
                                "mean_latency_ms": statistics.mean(lat), "p95_latency_ms": float(np.percentile(lat, 95)),
                                "deadline_misses": sum(x > 100 for x in lat), "frames": len(lat)})
            env.set_reference(source_reference)
            # Per-frame hindsight floor over the eligible settings (same lookup as the policies): the C2 headroom.
            floor = [min(target.latency(tier, f, s) for s in SETTINGS if evaluation_quality.eligible(tier, s)) for f in frames]
            results.append({"config": config, "policy": "per_frame_oracle", "tier": tier, "seed": None,
                            "mean_latency_ms": statistics.mean(floor), "frames": len(floor)})
            print(f"{config} {tier}: {len(frames)} frames", flush=True)
    fields = sorted({k for r in results for k in r}, key=lambda k: (k not in ("config", "policy", "tier", "seed"), k))
    with (args.output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields); writer.writeheader(); writer.writerows(results)
    (args.output / "policy_settings.json").write_text(json.dumps(chosen_settings) + "\n")
    (args.output / "run.json").write_text(json.dumps({
        "kind": "phase_c_zero_shot_transfer", "condition": args.condition, "references": references,
        "target_calibration": str(args.target_calibration) if args.target_calibration else None,
        "target_tuning": str(args.target_tuning) if args.target_tuning else None, "tuned": tuned_record,
        "source_traces": str(args.source_traces), "source_calibration": str(args.source_calibration),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source": "pointpillars_kitti", "source_evaluation": str(args.source_evaluation), "kernel": kernel,
        "table": table, "switch_ms": switch_ms, "seeds": seeds, "faster_nms": faster,
        "targets": {c: [p.name for p in sorted((args.target_traces / c).glob("*-controller_test"))] for c in PHASE_B}},
        indent=2) + "\n")


if __name__ == "__main__":
    main()
