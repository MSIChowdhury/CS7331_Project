"""Held-out native accuracy of each controller policy (METHODOLOGY.md: accuracy violations per labeled group).

For every (policy, tier, seed) in policy_settings.json, assemble the per-frame predictions of the setting the policy
executed (saved by calibrate_controller.py on controller_test) and score KITTI 3D AP_R40 moderate over the 500 test
frames. A group violates the constraint when its mean mAP is >= 1.0 point below the fixed CPU@0.5 policy of the same
tier. Labels are read only here, after every policy has finished.
"""
import argparse
import csv
import json
import pickle
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--traces", type=Path, default=Path("experiments/phase_c/2026-11-16-controller-traces"))
    args = parser.parse_args()
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from src.pipeline.configurations import CONFIGURATIONS
    from pcdet.config import cfg, cfg_from_yaml_file
    spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_kitti")
    import os
    previous = Path.cwd()
    try:  # base-config paths in the yaml are relative to OpenPCDet's tools directory
        os.chdir("/opt/OpenPCDet/tools")
        cfg_from_yaml_file("cfgs/" + spec["config"], cfg)
    finally:
        os.chdir(previous)
    settings = json.loads((args.evaluation / "policy_settings.json").read_text())
    frames = None
    cache, rows = {}, []
    for key, chosen in settings.items():
        policy, tier, seed = key.split("|")
        if tier not in cache:
            predictions = pickle.load((args.traces / f"{tier}-controller_test" / "predictions.pkl").open("rb"))
            cache[tier] = {name: {p["frame_id"]: p for p in preds} for name, preds in predictions.items()}
            if frames is None:
                frames = json.loads((args.traces / f"{tier}-controller_test" / "run.json").read_text())["frames"]
                dataset = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=Path("data/kitti").resolve())
                dataset.kitti_infos = dataset.get_infos(num_workers=4, has_label=True, count_inside_pts=False, sample_id_list=frames)
        preds = [cache[tier][chosen[f]][f] for f in frames]
        _, metrics = dataset.evaluation(preds, cfg.CLASS_NAMES)
        per_class = {c: float(metrics[f"{c}_3d/moderate_R40"]) for c in cfg.CLASS_NAMES}
        rows.append({"policy": policy, "tier": tier, "seed": seed, "map_moderate": statistics.mean(per_class.values()),
                     **{f"ap_{c}": v for c, v in per_class.items()}})
    fixed = {r["tier"]: r["map_moderate"] for r in rows if r["policy"] == "fixed"}
    for r in rows:
        r["drop_vs_fixed"] = fixed[r["tier"]] - r["map_moderate"]
        r["accuracy_violation"] = r["drop_vs_fixed"] >= 1.0
    with (args.evaluation / "accuracy.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f"{sum(r['accuracy_violation'] for r in rows)} accuracy violations in {len(rows)} labeled groups")


if __name__ == "__main__":
    main()
