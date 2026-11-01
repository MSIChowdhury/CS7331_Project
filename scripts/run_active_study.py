"""Active five-native-tier CLI; reuse the unchanged bounded measurement worker."""
from contextlib import contextmanager
import argparse
import json
import os
from pathlib import Path
import sys
from scripts import run_phase_b as historical
from src.data.kitti_manifest import sha256
from src.pipeline.active_scope import (
    ACTIVE_PRECISIONS, approved_scope, validate_active_inventory, require_active_study_gate)
from src.pipeline.active_precision_contract import require_active_precision_contract
from src.pipeline.active_dispatch import study_harness_from_spec

_HISTORICAL_PLAN = historical.job_plan

@contextmanager
def _five_tier_planner():
    original = historical.PRECISIONS
    historical.PRECISIONS = ACTIVE_PRECISIONS
    try:
        yield
    finally:
        historical.PRECISIONS = original

# SECOND's spconv FP16/INT8 family JIT-compiles through NVRTC (bmq:sparse-int8 = bmq:latest + this preload).
SPARSE_IMAGE, DEFAULT_IMAGE, NVRTC = "bmq:sparse-int8", "bmq:latest", "/usr/local/cuda/lib64/libnvrtc.so"
SPARSE_IMAGE_FAMILIES = {"SecondMatchedGemmBackend"}
# Set by main(): "cells" when measuring/profiling a cell, (tier, family) for one matched baseline, None to plan.
MODE = {"jobs": None}


def _factory(evidence):
    family = evidence.get("family")
    return json.loads(Path(family["path"]).read_text()).get("factory") if family else None


def _image(evidence):
    return SPARSE_IMAGE if _factory(evidence) in SPARSE_IMAGE_FAMILIES else DEFAULT_IMAGE


def matched_baselines(entry):
    """Matched FP16 baselines (decision D1) that are not the configuration's own FP16 cell."""
    own = (entry["precision"]["fp16"].get("family") or {}).get("sha256")
    baselines = {}
    for tier in ACTIVE_PRECISIONS:
        family = (entry["precision"][tier].get("matched_fp16") or {}).get("family")
        if tier != "fp16" and family and family["sha256"] != own:
            baselines.setdefault(family["sha256"], {"family": family, "for": []})["for"].append(tier)
    return list(baselines.values())


def baseline_evidence(baseline):
    """Cell-shaped evidence for a matched FP16 baseline; dispatch layers read source and family alike."""
    family = baseline["family"]
    return {"status": "passed", "family": family, "source": family["path"], "source_sha256": family["sha256"]}


def job_plan(inventory, manifest, selected):
    validate_active_inventory(inventory)
    _, scope = approved_scope()
    with _five_tier_planner():
        rows = _HISTORICAL_PLAN(inventory, manifest, selected)
    entries = {e["id"]: e for e in inventory["configs"]}
    for row in rows:
        row.update(scope=scope, docker_image=_image(entries[row["configuration"]]["precision"][row["backbone_precision"]]),
                   matched_baseline_for=None)
    if MODE["jobs"] == "cells":
        return rows
    extra = []
    for row in [r for r in rows if r["backbone_precision"] == "fp16"]:
        for baseline in matched_baselines(entries[row["configuration"]]):
            if MODE["jobs"] not in (None, (row["configuration"], baseline["family"]["sha256"])):
                continue
            extra.append({**row, "matched_baseline_for": baseline["for"], "family": baseline["family"],
                          "docker_image": _image({"family": baseline["family"]})})
    return extra if MODE["jobs"] is not None else rows + extra

def main():
    _, scope = approved_scope()
    flags = argparse.ArgumentParser(add_help=False)
    flags.add_argument('--output', type=Path)
    flags.add_argument('--run', action='store_true')
    flags.add_argument('--profile-stage')
    flags.add_argument('--config', action='append')
    flags.add_argument('--precision')
    flags.add_argument('--inventory', type=Path)
    flags.add_argument('--matched-baseline', choices=[t for t in ACTIVE_PRECISIONS if t != "fp16"],
                       help="Run the matched FP16 baseline of this tier's family instead of the FP16 cell")
    parsed, _ = flags.parse_known_args()
    harness_from_spec, baseline = study_harness_from_spec, None
    if parsed.matched_baseline:
        if parsed.precision != "fp16" or not parsed.config or len(parsed.config) != 1 or parsed.inventory is None:
            raise ValueError("--matched-baseline requires --precision fp16, one --config and --inventory")
        entry = next(e for e in json.loads(parsed.inventory.read_text())["configs"] if e["id"] == parsed.config[0])
        baseline = next((b for b in matched_baselines(entry) if parsed.matched_baseline in b["for"]), None)
        if baseline is None:
            raise ValueError("This tier compares against the configuration's own FP16 cell")
        MODE["jobs"] = (parsed.config[0], baseline["family"]["sha256"])
        def harness_from_spec(spec, precision, root, evidence):
            return study_harness_from_spec(spec, precision, root, baseline_evidence(baseline))
        sys.argv.remove('--matched-baseline'); sys.argv.remove(parsed.matched_baseline)
    elif parsed.run or parsed.profile_stage:
        MODE["jobs"] = "cells"
    if (parsed.run or parsed.profile_stage) and parsed.inventory is not None and parsed.config and parsed.precision:
        entry = next(e for e in json.loads(parsed.inventory.read_text())["configs"] if e["id"] == parsed.config[0])
        image = _image({"family": baseline["family"]} if baseline else entry["precision"][parsed.precision])
        if image == SPARSE_IMAGE and NVRTC not in os.environ.get("LD_PRELOAD", ""):
            raise ValueError("This cell is pinned to " + SPARSE_IMAGE + " (NVRTC preload)")
    replacements = {"PRECISIONS": ACTIVE_PRECISIONS, "job_plan": job_plan,
        "require_study_gate": require_active_study_gate,
        "require_precision_contract": require_active_precision_contract,
        "study_harness_from_spec": harness_from_spec}
    originals = {name: getattr(historical, name) for name in replacements}
    try:
        for name, value in replacements.items(): setattr(historical, name, value)
        result = historical.main()
        # Stamp the active entry point as well as the reused frozen worker.
        if parsed.output is not None:
            output = parsed.output / "run.json"
            if output.exists():
                record = json.loads(output.read_text())
                record["scope"] = scope
                record["active_precisions"] = list(ACTIVE_PRECISIONS)
                if baseline:
                    record["matched_baseline"] = {"for": baseline["for"], "family": baseline["family"]}
                record.setdefault("implementation_sha256", {}).update({
                    name: sha256(Path(name)) for name in (
                        "scripts/run_active_study.py", "src/pipeline/active_scope.py",
                        "src/pipeline/active_backends.py", "src/pipeline/lowered_backends.py",
                        "src/pipeline/lowered_kitti_backends.py", "src/pipeline/order_free_harness.py",
                        "src/pipeline/fixed_order_dsvt.py", "src/pipeline/fast_lowering.py",
                        "src/pipeline/native_dsvt.py", "src/pipeline/active_dispatch.py",
                        "src/pipeline/active_precision_contract.py")})
                output.write_text(json.dumps(record, indent=2) + "\n")
        return result
    finally:
        MODE["jobs"] = None
        for name, value in originals.items(): setattr(historical, name, value)

if __name__ == "__main__":
    raise SystemExit(main())
