"""Measure DSVT LayerNorm feature drift per lowered tier on frozen training frames (W5, 2026-10-31).

Resolves the open "DSVT LayerNorm" issue with a measurement: LayerNorm stays FP32 in every tier.
For each tier of a passed setup and the first frozen training calibration identities, every 3D-backbone
LayerNorm's input/output and the 3D-backbone output are compared with the unlowered FP32 model on the
same frame (relative L2), and each LayerNorm's input, weight and output dtypes are recorded. Both runs
use the fixed-order encoder, so encoder features are bitwise identical and all drift comes from the tier.
Held-out frames are never read. Diagnostic: no threshold, nothing tuned.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import torch
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.fixed_order_dsvt import ENCODER_MEAN, install
from src.pipeline.lowered_family import base_wrapper, lowered_family_from_setup
from src.pipeline.order_free_harness import OrderFreeStageHarness


def capture(wrapper, raw):
    seen = {}
    def hook(name):
        def record(module, inputs, output):
            seen[name] = {"input": inputs[0].detach().clone(), "output": output.detach().clone(),
                          "dtypes": [str(inputs[0].dtype), str(module.weight.dtype), str(output.dtype)]}
        return record
    model = wrapper.model
    hooks = [m.register_forward_hook(hook(n)) for n, m in model.backbone_3d.named_modules()
             if isinstance(m, torch.nn.LayerNorm)]
    hooks.append(model.backbone_3d.register_forward_hook(
        lambda m, i, o: seen.__setitem__("backbone_3d", {"output": o["pillar_features"].detach().float().clone()})))
    try:
        wrapper.run(raw)
    finally:
        for h in hooks:
            h.remove()
    return seen


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setup", type=Path, required=True)
    p.add_argument("--frames", type=int, default=10)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    install()
    setup = json.loads(args.setup.read_text())
    if setup.get("dsvt_encoder_mean") != ENCODER_MEAN or setup.get("status") != "passed":
        raise ValueError("Passed fixed-order DSVT setup required")
    spec = next(s for s in CONFIGURATIONS if s["id"] == setup["configuration"])
    frames = setup["calibration_ids"][:args.frames]
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        reference = base_wrapper(spec, Path("data/kitti"), None)
        harness = OrderFreeStageHarness(reference, "dsvt", "fp32")
        wrappers = {tier: lowered_family_from_setup(args.setup, tier) for tier in setup["precisions"]}
        stats = {tier: {"per_norm": {}, "inputs": [], "outputs": [], "dtypes": set()} for tier in wrappers}
        for f in frames:
            raw = harness.load_frame(f)
            fp32 = capture(reference, raw)
            for tier, wrapper in wrappers.items():
                seen, s = capture(wrapper, raw), stats[tier]
                if set(seen) != set(fp32):
                    raise ValueError("LayerNorm set differs from the FP32 model")
                for name, value in seen.items():
                    if name == "backbone_3d":
                        continue
                    if value["output"].shape != fp32[name]["output"].shape:
                        raise ValueError("LayerNorm shape differs at " + name)
                    s["dtypes"].add(tuple(value["dtypes"]))
                    s["inputs"].append(rel(value["input"], fp32[name]["input"]))
                    out = rel(value["output"], fp32[name]["output"]); s["outputs"].append(out)
                    s["per_norm"][name] = max(s["per_norm"].get(name, 0.), out)
                s["backbone_3d"] = max(s.get("backbone_3d", 0.),
                                       rel(seen["backbone_3d"]["output"], fp32["backbone_3d"]["output"]))
                del seen
            del fp32; torch.cuda.empty_cache()
        tiers = {}
        for tier, s in stats.items():
            tiers[tier] = {"layernorms": len(s["per_norm"]), "frames": len(frames),
                           "layernorm_dtypes_input_weight_output": sorted(map(list, s["dtypes"])),
                           "layernorm_fp32": s["dtypes"] == {("torch.float32",) * 3},
                           "input_rel_l2": {"median": statistics.median(s["inputs"]), "max": max(s["inputs"])},
                           "output_rel_l2": {"median": statistics.median(s["outputs"]), "max": max(s["outputs"])},
                           "backbone_3d_output_rel_l2_max": s["backbone_3d"],
                           "per_layernorm_output_rel_l2_max": s["per_norm"]}
            print(tier, json.dumps({k: v for k, v in tiers[tier].items() if k != "per_layernorm_output_rel_l2_max"}),
                  flush=True)
    args.output.mkdir(parents=True)
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "measured",
              "kind": "dsvt_layernorm_drift", "setup_path": str(args.setup), "setup_sha256": sha256(args.setup),
              "frames": frames, "frame_role": "frozen training calibration identities",
              "reference": "Unlowered FP32 DSVT model, same frame, same fixed-order encoder",
              "metric": "relative L2 vs FP32 at each 3D-backbone LayerNorm input/output and the 3D-backbone output",
              "threshold": None, "dsvt_encoder_mean": ENCODER_MEAN, "tiers": tiers,
              "implementation_sha256": {name: sha256(Path(name)) for name in (
                  "scripts/measure_dsvt_layernorm_drift.py", "src/pipeline/fixed_order_dsvt.py",
                  "src/pipeline/lowered_family.py")}}
    (args.output / "drift.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
