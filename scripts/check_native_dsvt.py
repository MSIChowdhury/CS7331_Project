"""Stage checks and operator inventory for the explicit-projection native DSVT FP16/BF16 path (W6, 2026-10-31).

Run through scripts/run_native_dsvt.py. Per tier, on the first two frozen training calibration identities:
full forward, every stage ablation and isolated NMS must be equivalent under the unchanged order-free stage
harness (fixed-order encoder; 5 mm / 0.002 repeat ceilings), with diagnostics removed. Every one of the 78
weighted operators is listed with its weight dtype, which must be the tier dtype. The detections of the fused
nn.MultiheadAttention path on the same frames are recorded beside the new ones (diagnostic, order-free).
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import torch
from src.data.kitti_manifest import sha256
from src.pipeline import fixed_order_dsvt, native_dsvt
from src.pipeline.dsvt import DSVTKitti
from src.pipeline.order_free_harness import OrderFreeStageHarness, aligned
from src.pipeline.stage_harness import validate_predictions

MANIFEST = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def weights(wrapper):
    rows = {}
    for stage in ("backbone_3d", "backbone_2d"):
        for name, module in getattr(wrapper.model, stage).named_modules():
            if isinstance(module, native_dsvt.ProjectedAttention):
                for projection, (weight, _) in module.projections.items():
                    rows[stage + "." + name + "." + projection] = weight
            elif type(module) in (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d):
                rows[stage + "." + name] = module.weight
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not (native_dsvt.installed() and fixed_order_dsvt.installed()):
        raise RuntimeError("Run through scripts/run_native_dsvt.py")
    frames = json.loads(MANIFEST.read_text())["roles"]["calibration"][:2]
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    root, tiers = Path("data/kitti").resolve(), {}
    with torch.inference_mode():
        for tier in DTYPES:
            wrapper = DSVTKitti(root, tier)
            operators = weights(wrapper)
            if set(operators) != set(wrapper.native_operators) or any(w.dtype != DTYPES[tier] for w in operators.values()):
                raise ValueError("Weighted operator inventory or dtype differs from the tier")
            native_dsvt.uninstall()
            fused = DSVTKitti(root, tier)
            native_dsvt.install()
            harness = OrderFreeStageHarness(wrapper, "dsvt", "pytorch")
            checks = []
            for frame in frames:
                raw = harness.load_frame(frame)
                _, _, n = harness.check_frame(raw)
                harness.remove_diagnostics()
                new = wrapper.run(raw)
                validate_predictions(new, len(wrapper.config.CLASS_NAMES), 7)
                old = fused.run(raw)[0]
                try:
                    paired = aligned(new[0], old)
                    difference = {k: float((paired[k] - old[k]).abs().max()) if old[k].numel() else 0.
                                  for k in ("pred_boxes", "pred_scores")}
                except AssertionError:
                    difference = "detection membership differs"
                checks.append({"frame": frame, "status": "passed", "actual_openpcdet_forward_equivalent": True,
                               "all_stage_ablations_equivalent": True, "isolated_nms_equivalent": True,
                               "diagnostic_hooks_removed": not wrapper.validation_hooks, "detections": n,
                               "numerical_check": harness.validation,
                               "fused_attention_difference_order_free": difference})
            tiers[tier] = {"status": "passed", "operators": [{"name": k, "weight_dtype": str(v.dtype),
                                                              "weight_shape": list(v.shape)}
                                                             for k, v in sorted(operators.items())],
                           "pipeline_checks": checks}
            print(tier, json.dumps({"operators": len(operators), "checks": len(checks),
                                    "fused_difference": [c["fused_attention_difference_order_free"] for c in checks]}),
                  flush=True)
            del wrapper, fused, harness; torch.cuda.empty_cache()
    args.output.mkdir(parents=True)
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
              "kind": "native_dsvt_explicit_projection_setup", "configuration": "dsvt_kitti", "pipeline": "dsvt",
              "dataset": "kitti", "precisions": list(DTYPES), "weighted_operators_per_tier": native_dsvt.OPERATORS,
              "weighted_fallbacks": [], "frames": frames, "frame_role": "frozen training calibration identities",
              "normalization": "VFE/head FP32; backbone LayerNorm/BatchNorm in the tier dtype (unchanged native policy); "
                               "attention core scaled_dot_product_attention in the tier dtype",
              "manifest_sha256": sha256(MANIFEST), "tiers": tiers,
              "implementation_sha256": {name: sha256(Path(name)) for name in (
                  "scripts/check_native_dsvt.py", "src/pipeline/dsvt.py", "src/pipeline/order_free_harness.py",
                  "src/pipeline/stage_harness.py")}}
    (args.output / "setup.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
