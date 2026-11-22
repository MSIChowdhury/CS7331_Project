"""W4c (STATUS 2026-11-21): FP4 linears inside the production DSVT FP16 path.

The production FP16 harness (native explicit-projection PyTorch path) gets its 64 weighted backbone_3d linears replaced
by the frozen FP4 operators of the registered DSVT FP4 lowered family (same packed weights and calibrated activation
ranges), run on the F3 glue. Everything else stays production FP16.
  python -m scripts.dsvt_production_fp4 accuracy --output DIR [--limit N]
  python -m scripts.dsvt_production_fp4 measure --output DIR [--frames 200]
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import statistics
import time
import numpy as np
import torch
from scripts.evaluate_kitti_baseline import strict_r11_3d
from scripts.run_phase0 import measure as timed
from src.pipeline import fused_lowering
from src.pipeline.active_dispatch import study_harness_from_spec
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.matrix_lowering import lowered_ops
from src.pipeline.native_dsvt import ProjectedAttention

INVENTORY = Path("experiments/phase_a_setup/2026-11-01-a5-review/inventory.json")
KITTI = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
OPERATORS = 64


class FP4Linear(torch.nn.Module):
    """A frozen FP4 MatrixOp behind an nn.Linear interface; input and output keep the production dtype."""
    def __init__(self, op):
        super().__init__()
        self.op, self.out_features = op, op.n

    def forward(self, x):
        shape = x.shape
        return self.op(x.reshape(-1, shape[-1])).reshape(*shape[:-1], self.out_features).to(x.dtype)


def harnesses():
    spec = next(s for s in CONFIGURATIONS if s["id"] == "dsvt_kitti")
    entry = next(e for e in json.loads(INVENTORY.read_text())["configs"] if e["id"] == "dsvt_kitti")
    root = Path("data/kitti").resolve()
    production = study_harness_from_spec(spec, "fp16", root, entry["precision"]["fp16"])
    hybrid = study_harness_from_spec(spec, "fp16", root, entry["precision"]["fp16"])
    family = study_harness_from_spec(spec, "fp4", root, entry["precision"]["fp4"])
    ops = {op.name: op for op in lowered_ops(family.model.backbone_3d)}
    used = []
    backbone = hybrid.model.backbone_3d
    for name, module in list(backbone.named_modules()):
        if isinstance(module, ProjectedAttention):
            label = module.label.split(":", 1)[1]  # "backbone_3d.<name>"
            mapping = {p: ops[label + "." + p] for p in ("in_proj_q", "in_proj_k", "in_proj_v", "out_proj")}
            module.project = lambda p, x, m=mapping: FP4Linear(m[p])(x)
            used += [m.name for m in mapping.values()]
    for name, module in list(backbone.named_modules()):
        if type(module) is torch.nn.Linear and ".mha." not in "." + name + ".":
            op = ops["backbone_3d." + name]
            owner, _, child = name.rpartition(".")
            (backbone.get_submodule(owner) if owner else backbone)._modules[child] = FP4Linear(op)
            used.append(op.name)
    if len(used) != OPERATORS or len(set(used)) != OPERATORS:
        raise ValueError(f"Expected {OPERATORS} FP4 linears, replaced {len(used)}")
    fused_lowering.configure_f3("fp4")
    return production, hybrid, family, used


def accuracy(args):
    torch.set_num_threads(1); torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    from scripts.evaluate_native_kitti import verify_validation
    manifest = json.loads(KITTI.read_text())
    ids = verify_validation(Path("data/kitti"), manifest, Path("/opt/OpenPCDet/data/kitti/ImageSets/val.txt"))[0]
    ids = ids[:args.limit] if args.limit else ids
    production, hybrid, _, used = harnesses()
    config = production.wrapper.config
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    dataset = KittiDataset(config.DATA_CONFIG, config.CLASS_NAMES, training=False, root_path=Path("data/kitti").resolve())
    dataset.kitti_infos = dataset.get_infos(num_workers=8, has_label=True, count_inside_pts=False, sample_id_list=ids)
    record = {"kind": "dsvt_production_fp4_accuracy", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "frames": len(ids), "fp4_operators": used, "variants": {}}
    for name, harness in (("production_fp16", production), ("production_fp16_fp4_linears", hybrid)):
        preds = []
        with torch.inference_mode():
            for frame in ids:
                raw = harness.load_frame(frame)
                out = harness.run(raw)
                pred = out if isinstance(out, list) else [out]
                meta = {"frame_id": [frame], "calib": [raw["calib"]],
                        "image_shape": torch.from_numpy(np.array([raw["image_shape"]]))}
                preds.extend(dataset.generate_prediction_dicts(meta, pred, config.CLASS_NAMES))
        text, metrics = dataset.evaluation(preds, config.CLASS_NAMES)
        (args.output / f"{name}.txt").write_text(text)
        record["variants"][name] = {"car_moderate_ap_r11": strict_r11_3d(text, "Car")["moderate"],
                                    "map_moderate_r40": float(np.mean([metrics[f"{c}_3d/moderate_R40"] for c in config.CLASS_NAMES])),
                                    "detections": int(sum(len(p["score"]) for p in preds))}
        print(name, record["variants"][name], flush=True)
        (args.output / "accuracy.json").write_text(json.dumps(record, indent=2) + "\n")


def run_measure(args):
    os.sched_setaffinity(0, {2}); torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    deadline = time.monotonic() + 3.9 * 3600
    production, hybrid, _, used = harnesses()
    frames = json.loads(KITTI.read_text())["roles"]["sweep"][:args.frames]
    rows = []
    with torch.inference_mode():
        for i, frame in enumerate(frames):
            prepared = {}
            for name, h in (("production_fp16", production), ("production_fp16_fp4_linears", hybrid)):
                raw = h.load_frame(frame)
                cached, hb, _ = h.check_frame(raw)
                prepared[name] = {kind: h.condition(raw, kind, stage, cached, hb)
                                  for kind, stage in (("full", "full"), ("ablation", "backbone"))}
            order = [(n, k) for n in prepared for k in ("full", "ablation")]
            rng.shuffle(order)
            for name, kind in order:
                wall, cuda = timed(prepared[name][kind], 10, 100, deadline)
                rows.append({"frame_id": frame, "variant": name, "measurement": kind,
                             "wall_median_ms": statistics.median(wall), "cuda_median_ms": statistics.median(cuda)})
            if (i + 1) % 10 == 0:
                print(f"frame {i + 1}/{len(frames)}", flush=True)
    import csv
    with (args.output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)
    get = {(r["frame_id"], r["variant"], r["measurement"]): r["wall_median_ms"] for r in rows}
    diff = np.array([get[(f, "production_fp16_fp4_linears", "full")] - get[(f, "production_fp16", "full")] for f in frames])
    bb = lambda v: np.array([get[(f, v, "full")] - get[(f, v, "ablation")] for f in frames])
    boot = np.random.default_rng(7331).choice(diff, (2000, len(diff))).mean(1)
    summary = {"frames": len(frames), "frame_ms": {v: float(np.mean([get[(f, v, "full")] for f in frames]))
                                                   for v in ("production_fp16", "production_fp16_fp4_linears")},
               "backbone_ms": {v: float(bb(v).mean()) for v in ("production_fp16", "production_fp16_fp4_linears")},
               "frame_diff_ms": float(diff.mean()), "frame_diff_ci95": [float(x) for x in np.percentile(boot, (2.5, 97.5))],
               "seed": args.seed, "fp4_operators": len(used)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("accuracy"); a.add_argument("--output", type=Path, required=True); a.add_argument("--limit", type=int)
    m = sub.add_parser("measure"); m.add_argument("--output", type=Path, required=True)
    m.add_argument("--frames", type=int, default=200); m.add_argument("--seed", type=int, default=7331)
    args = parser.parse_args()
    {"accuracy": accuracy, "measure": run_measure}[args.command](args)
