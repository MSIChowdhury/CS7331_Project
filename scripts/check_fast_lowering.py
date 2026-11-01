"""Prove the operand-first glue is bitwise identical to the W2 glue on a frozen lowered family (W6, 2026-10-31).

For every tier of a passed setup and the first frozen training calibration identities: each weighted operator's
output (MatrixOp calls, or the lowered convolution/deconvolution/sparse-convolution module that owns the
operator) and the final detections are recorded with the W2 glue, then with the operand-first glue, and must be
bitwise equal. Then the deployed stage checks (forward, all stage ablations, isolated NMS) run on the
operand-first glue with the unchanged tolerances. Held-out frames are never read.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import torch
from src.data.kitti_manifest import sha256
from src.pipeline import fast_lowering, fixed_order_dsvt
from src.pipeline.lowered_family import WEIGHTED_OPERATORS, lowered_family_from_setup
from src.pipeline.matrix_lowering import LoweredConv2d, LoweredDeconv2d, MatrixOp, lowered_ops
from src.pipeline.order_free_harness import OrderFreeStageHarness
from src.pipeline.sparse_lowering import LoweredSparseConv
from src.pipeline.stage_harness import validate_predictions

OWNERS = (LoweredConv2d, LoweredDeconv2d, LoweredSparseConv)


def leaves(model):
    """Map every lowered operator name to the module whose output carries it."""
    owned = {id(m.op) for m in model.modules() if isinstance(m, OWNERS)}
    result = {m.op.name: m for m in model.modules() if isinstance(m, OWNERS)}
    result.update({m.name: m for m in model.modules() if isinstance(m, MatrixOp) and id(m) not in owned})
    return result


def record_outputs(wrapper, raw, modules):
    seen = {name: [] for name in modules}
    def hook(name):
        def capture(module, inputs, output):
            value = output.features if hasattr(output, "features") else output
            seen[name].append(value.detach().clone())
        return capture
    handles = [m.register_forward_hook(hook(n)) for n, m in modules.items()]
    try:
        predictions = wrapper.run(raw)
    finally:
        for h in handles:
            h.remove()
    return seen, predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setup", type=Path, required=True)
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.monotonic()
    setup = json.loads(args.setup.read_text())
    if setup.get("status") != "passed" or setup.get("kind") != "lowered_matched_family":
        raise ValueError("Passed lowered setup required")
    if setup["pipeline"] == "dsvt":
        fixed_order_dsvt.install()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    frames = setup["calibration_ids"][:max(args.frames, 2)]
    tiers = {}
    with torch.inference_mode():
        for tier in setup["precisions"]:
            fast_lowering.uninstall()
            wrapper = lowered_family_from_setup(args.setup, tier)
            harness = OrderFreeStageHarness(wrapper, setup["pipeline"], "lowered")
            modules = leaves(wrapper.model)
            if (set(modules) != {op.name for op in lowered_ops(wrapper.model)}
                    or len(modules) != WEIGHTED_OPERATORS[setup["configuration"]]):
                raise ValueError("Equivalence check does not cover every lowered operator")
            load = harness.load_frame if setup["dataset"] == "kitti" else wrapper.load_calibration_frame
            rows = []
            for frame in frames:
                raw = load(frame)
                fast_lowering.uninstall()
                before, old = record_outputs(wrapper, raw, modules)
                fast_lowering.install()
                after, new = record_outputs(wrapper, raw, modules)
                calls = {name: len(values) for name, values in before.items()}
                if any(calls[n] == 0 or len(after[n]) != calls[n] for n in calls):
                    raise ValueError("Operator call pattern changed between glues")
                unequal = [n for n in modules if not all(a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
                                                         for a, b in zip(before[n], after[n]))]
                same = len(old) == len(new) and all(torch.equal(x[k], y[k]) for x, y in zip(old, new) for k in x)
                if unequal or not same:
                    raise ValueError("Operand-first glue differs from W2 glue at " + str(unequal[:3]))
                rows.append({"frame": frame, "operators_bitwise_equal": len(modules), "operator_calls": sum(calls.values()),
                             "detections_bitwise_equal": True, "detections": len(old[0]["pred_scores"])})
                del before, after
            checks = []
            for frame in frames[:2]:
                raw = load(frame)
                _, _, n = harness.check_frame(raw)
                harness.remove_diagnostics()
                validate_predictions(wrapper.run(raw), len(wrapper.config.CLASS_NAMES),
                                     9 if setup["dataset"] == "nuscenes" else 7)
                checks.append({"frame": frame, "status": "passed", "actual_openpcdet_forward_equivalent": True,
                               "all_stage_ablations_equivalent": True, "isolated_nms_equivalent": True,
                               "diagnostic_hooks_removed": not wrapper.validation_hooks, "detections": n,
                               "numerical_check": harness.validation})
            tiers[tier] = {"status": "passed", "operators": len(modules), "equivalence": rows, "pipeline_checks": checks}
            print(tier, json.dumps({"frames": len(rows), "operators": len(modules)}), flush=True)
            del wrapper, harness; torch.cuda.empty_cache()
    args.output.mkdir(parents=True)
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
              "kind": "lowering_glue_equivalence", "configuration": setup["configuration"],
              "pipeline": setup["pipeline"], "dataset": setup["dataset"], "precisions": setup["precisions"],
              "setup_path": str(args.setup), "setup_sha256": sha256(args.setup), "frames": frames,
              "frame_role": "frozen training calibration identities", "lowering_glue": fast_lowering.GLUE,
              "reference_glue": "W2 matrix_lowering.py / sparse_lowering.py forward (pinned)",
              "comparison": "bitwise (torch.equal, dtype and shape) per operator call and per detection tensor",
              "tiers": tiers, "elapsed_seconds": time.monotonic() - started,
              "implementation_sha256": {name: sha256(Path(name)) for name in (
                  "scripts/check_fast_lowering.py", *fast_lowering.SOURCES, "src/pipeline/matrix_lowering.py",
                  "src/pipeline/sparse_lowering.py", "src/pipeline/lowered_family.py",
                  "src/pipeline/order_free_harness.py", "src/pipeline/stage_harness.py")}}
    if setup["pipeline"] == "dsvt":
        record["dsvt_encoder_mean"] = fixed_order_dsvt.ENCODER_MEAN
    (args.output / "glue.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
