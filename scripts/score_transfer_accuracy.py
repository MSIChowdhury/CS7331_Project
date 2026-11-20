"""Held-out native accuracy of the zero-shot transferred policies (run_transfer.py), per target configuration.

For each (config, policy, tier, seed) in policy_settings.json and each static setting, assemble the per-frame
predictions of the executed setting (saved by calibrate_controller.py on controller_test) and score them with the
dataset's native protocol: KITTI 3D AP_R40 moderate (mean over classes); nuScenes mAP and NDS (detection_cvpr_2019),
ground truth restricted to the scored test samples. A group violates the constraint when it is >= 1.0 point below the
fixed CPU@0.5 policy of the same config and tier (nuScenes: mAP points). Labels are read only here.
Target-calibrated/tuned runs (run.json "references", STATUS 2026-11-21 R3/R4) are judged against their own reference
setting's static sequence instead (drop_vs_reference); drop_vs_fixed (CPU@0.5) is kept for every run.
  python -m scripts.score_transfer_accuracy --transfer OUT --target-traces DIR
"""
import argparse
import csv
import json
import os
import pickle
from pathlib import Path
import statistics
import tempfile
from src.autotuner.env import SETTINGS, label
from src.pipeline.configurations import CONFIGURATIONS

STATIC = [label(s) for s in SETTINGS] + ["gpu@0.1"]


def openpcdet_config(spec):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    root = Path(spec["config_root"]).resolve() if "config_root" in spec else Path("/opt/OpenPCDet/tools/cfgs")
    previous = Path.cwd()
    try:  # base-config paths in the yaml are relative to OpenPCDet's tools directory
        os.chdir("/opt/OpenPCDet/tools")
        return cfg_from_yaml_file(str(root / spec["config"]), EasyDict())
    finally:
        os.chdir(previous)


def kitti_scorer(cfg, frames):
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    dataset = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=Path("data/kitti").resolve())
    dataset.kitti_infos = dataset.get_infos(num_workers=4, has_label=True, count_inside_pts=False, sample_id_list=frames)

    def score(preds):
        _, metrics = dataset.evaluation(preds, cfg.CLASS_NAMES)
        return {"map": statistics.mean(float(metrics[f"{c}_3d/moderate_R40"]) for c in cfg.CLASS_NAMES)}
    return score


def nuscenes_scorer(cfg, frames, manifest):
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.detection import evaluate
    from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
    from pcdet.utils import common_utils
    dataset = NuScenesDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False,
                              root_path=Path(json.loads(Path(manifest).read_text())["base"]),
                              logger=common_utils.create_logger())
    wanted, original = set(frames), evaluate.load_gt

    def load_subset(nusc, eval_split, box_cls, verbose=False):  # restrict GT to the scored samples
        full, subset = original(nusc, eval_split, box_cls, verbose), EvalBoxes()
        sources = [full]
        if wanted - set(full.sample_tokens):  # calibration samples come from the training split
            sources.append(original(nusc, "train", box_cls, verbose))
        found = {t: src for src in sources for t in src.sample_tokens}
        missing = wanted - set(found)
        if missing:
            raise ValueError(f"{len(missing)} scored tokens are in neither the evaluation nor the training split")
        for token in frames:
            subset.add_boxes(token, found[token][token])
        return subset
    evaluate.load_gt = load_subset

    def score(preds):
        with tempfile.TemporaryDirectory() as out:
            dataset.evaluation(preds, cfg.CLASS_NAMES, output_path=out)
            summary = json.loads((Path(out) / "metrics_summary.json").read_text())
        return {"map": 100 * summary["mean_ap"], "nds": 100 * summary["nd_score"]}
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--target-traces", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(Path("experiments/phase_a_setup/2026-11-01-a5-review/inventory.json").read_text())
    settings = json.loads((args.transfer / "policy_settings.json").read_text())
    references = json.loads((args.transfer / "run.json").read_text()).get("references", {})
    groups = {}
    for key, chosen in settings.items():
        config, policy, tier, seed = key.split("|")
        groups.setdefault((config, tier), []).append((policy, seed, chosen))
    rows = []
    for (config, tier), members in sorted(groups.items()):
        run = args.target_traces / config / f"{tier}-controller_test"
        frames = json.loads((run / "run.json").read_text())["frames"]
        predictions = pickle.load((run / "predictions.pkl").open("rb"))
        by_frame = {name: {p["frame_id"]: p for p in preds} for name, preds in predictions.items()}
        spec = next(s for s in CONFIGURATIONS if s["id"] == config)
        cfg = openpcdet_config(spec)
        if spec["dataset"] == "nuscenes":
            entry = next(e for e in inventory["configs"] if e["id"] == config)
            score = nuscenes_scorer(cfg, frames, entry["precision"][tier]["data_manifest"])
        else:
            score = kitti_scorer(cfg, frames)
        memo = {}

        def evaluate_sequence(chosen):
            key = tuple(chosen[f] for f in frames)
            if key not in memo:  # most policies execute the same sequence; score each distinct one once
                memo[key] = score([by_frame[chosen[f]][f] for f in frames])
            return memo[key]
        for setting in STATIC:
            rows.append({"config": config, "tier": tier, "policy": "static_" + setting, "seed": None,
                         **evaluate_sequence({f: setting for f in frames})})
        for policy, seed, chosen in members:
            rows.append({"config": config, "tier": tier, "policy": policy, "seed": int(seed), **evaluate_sequence(chosen)})
        print(f"{config} {tier}: {len(memo)} distinct sequences scored", flush=True)
    static = {(r["config"], r["tier"], r["policy"]): r["map"] for r in rows if r["policy"].startswith("static_")}
    for r in rows:
        reference = references.get(f"{r['config']}|{r['tier']}", "cpu@0.5")
        r["drop_vs_fixed"] = static[(r["config"], r["tier"], "static_cpu@0.5")] - r["map"]
        r["reference_setting"] = reference
        r["drop_vs_reference"] = static[(r["config"], r["tier"], "static_" + reference)] - r["map"]
        r["accuracy_violation"] = r["drop_vs_reference"] >= 1.0
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("config", "tier", "policy", "seed"), k))
    with (args.transfer / "accuracy.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields); writer.writeheader(); writer.writerows(rows)
    policies = [r for r in rows if not r["policy"].startswith("static_")]
    print(f"{sum(r['accuracy_violation'] for r in policies)} accuracy violations in {len(policies)} policy groups")


if __name__ == "__main__":
    main()
