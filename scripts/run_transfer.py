"""Zero-shot cross-configuration transfer of the Phase C controllers (AGENTS.md robustness point 6; STATUS.md T1-T3).

Everything learned or calibrated comes from PP KITTI only: pretrained memories (controller_train, 5 tiers, the
validation-chosen hyperparameters of the 2026-11-17 evaluation), feature standardization, the quality/safety lookup
and the rule's faster NMS placement. Policies then run, unchanged and still adapting online as in Phase C, on the
measured controller_test traces of each target configuration (scripts/calibrate_controller.py --config TARGET).
The rule reads each target's Phase B dominant stage, a measured input rather than a trained one.
  python -m scripts.run_transfer --target-traces DIR --output OUT
DIR holds <config>/<tier>-controller_test runs. Outputs: results.csv, policy_settings.json, run.json.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import numpy as np
from scripts.run_controllers import GAMMA, order, pretrain, summarize, make
from src.autotuner.env import FIXED, SETTINGS, TIERS, Features, Quality, Traces, label, run_episode
from src.autotuner.learners import Fixed, Rule
from src.autotuner.reference import discounted, hindsight
from src.autotuner.rule_based import CALIBRATED_FASTER_NMS

SOURCE = Path("experiments/phase_c")
PHASE_B = {"pointpillars_kitti": "2026-11-01-pointpillars_kitti",  # C2: the source itself under a GPU co-tenant
           "second_kitti": "2026-11-01-second_kitti", "pointpillars_nuscenes": "2026-11-02-pointpillars_nuscenes",
           "dsvt_kitti": "2026-11-03-dsvt_kitti"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-traces", type=Path, required=True)
    parser.add_argument("--source-evaluation", type=Path, default=SOURCE / "2026-11-17-controller-evaluation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = json.loads((args.source_evaluation / "run.json").read_text())
    quality = Quality([SOURCE / "2026-11-15-calibration" / t for t in TIERS])
    train = Traces([SOURCE / "2026-11-16-controller-traces" / f"{t}-controller_train" for t in TIERS])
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

    results, chosen_settings = [], {}
    for config in PHASE_B:
        if not (args.target_traces / config).is_dir():
            continue
        bottleneck = {t: v["bottleneck"] for t, v in json.loads(
            (Path("experiments/phase_b") / PHASE_B[config] / "summary/summary.json").read_text())["tiers"].items()}
        runs = sorted((args.target_traces / config).glob("*-controller_test"))
        target = Traces(runs)
        for tier in sorted(target.frames):
            frames = target.frames[tier]
            for seed in range(seeds):
                # Fresh source memories per (config, tier, seed): online learning on one target never leaks into another.
                policies = {"fixed": (Fixed(), False), "rule": (Rule(tier, faster, features, bottleneck[tier]), False)}
                for name, params in (("table_q", table), ("kernel_q", kernel)):
                    learner = make(name.split("_")[0], params, features, edges, seed)
                    pretrain(learner, train, quality, features, train_frames, seed, switch_ms)
                    policies[name] = (learner, True)
                ordered = order(frames, tier, f"eval{seed}")
                g_ref, _ = hindsight(target, quality, tier, ordered, GAMMA, switch_ms)
                _, best = hindsight(target, quality, tier, ordered, 1.0, switch_ms)
                ref_mean = statistics.mean(target.latency(tier, f, s) for f, s in zip(ordered, best))
                g_fixed = discounted([r["reward"] for r in run_episode(
                    target, quality, features, tier, ordered, Fixed(), switch_ms, learn=False)], GAMMA)
                for name, (policy, learn) in policies.items():
                    records = run_episode(target, quality, features, tier, ordered, policy, switch_ms, learn=learn)
                    chosen_settings[f"{config}|{name}|{tier}|{seed}"] = {r["frame"]: r["setting"] for r in records}
                    results.append({"config": config, "policy": name, "tier": tier, "seed": seed,
                                    "reference_return": g_ref, "fixed_return": g_fixed,
                                    **summarize(records, GAMMA, g_ref, g_fixed, ref_mean)})
            for setting in list(SETTINGS) + [("gpu", 0.1)]:  # every static setting, incl. the OpenPCDet default
                lat = [target.latency(tier, f, setting) for f in frames]
                results.append({"config": config, "policy": "static_" + label(setting), "tier": tier, "seed": None,
                                "mean_latency_ms": statistics.mean(lat), "p95_latency_ms": float(np.percentile(lat, 95)),
                                "deadline_misses": sum(x > 100 for x in lat), "frames": len(lat)})
            # Per-frame hindsight floor over the eligible settings (same lookup as the policies): the C2 headroom.
            floor = [min(target.latency(tier, f, s) for s in SETTINGS if quality.eligible(tier, s)) for f in frames]
            results.append({"config": config, "policy": "per_frame_oracle", "tier": tier, "seed": None,
                            "mean_latency_ms": statistics.mean(floor), "frames": len(floor)})
            print(f"{config} {tier}: {len(frames)} frames", flush=True)
    fields = sorted({k for r in results for k in r}, key=lambda k: (k not in ("config", "policy", "tier", "seed"), k))
    with (args.output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields); writer.writeheader(); writer.writerows(results)
    (args.output / "policy_settings.json").write_text(json.dumps(chosen_settings) + "\n")
    (args.output / "run.json").write_text(json.dumps({
        "kind": "phase_c_zero_shot_transfer", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source": "pointpillars_kitti", "source_evaluation": str(args.source_evaluation), "kernel": kernel,
        "table": table, "switch_ms": switch_ms, "seeds": seeds, "faster_nms": faster,
        "targets": {c: [p.name for p in sorted((args.target_traces / c).glob("*-controller_test"))] for c in PHASE_B}},
        indent=2) + "\n")


if __name__ == "__main__":
    main()
