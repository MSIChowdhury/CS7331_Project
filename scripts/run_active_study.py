"""Active five-native-tier CLI; reuse the unchanged bounded measurement worker."""
from contextlib import contextmanager
import argparse
import json
from pathlib import Path
import sys
from scripts import run_phase_b as historical
from src.data.kitti_manifest import sha256
from src.pipeline.active_scope import (
    ACTIVE_PRECISIONS, approved_scope, validate_active_inventory, require_active_study_gate)
from src.pipeline.active_precision_contract import require_active_precision_contract
from src.pipeline.fixed_order_dsvt import study_harness_from_spec

_HISTORICAL_PLAN = historical.job_plan

@contextmanager
def _five_tier_planner():
    original = historical.PRECISIONS
    historical.PRECISIONS = ACTIVE_PRECISIONS
    try:
        yield
    finally:
        historical.PRECISIONS = original

def job_plan(inventory, manifest, selected):
    validate_active_inventory(inventory)
    _, scope = approved_scope()
    with _five_tier_planner():
        rows = _HISTORICAL_PLAN(inventory, manifest, selected)
    for row in rows:
        row["scope"] = scope
    return rows

def main():
    _, scope = approved_scope()
    replacements = {"PRECISIONS": ACTIVE_PRECISIONS, "job_plan": job_plan,
        "require_study_gate": require_active_study_gate,
        "require_precision_contract": require_active_precision_contract,
        "study_harness_from_spec": study_harness_from_spec}
    originals = {name: getattr(historical, name) for name in replacements}
    try:
        for name, value in replacements.items(): setattr(historical, name, value)
        output_parser = argparse.ArgumentParser(add_help=False)
        output_parser.add_argument('--output', type=Path)
        parsed, _ = output_parser.parse_known_args()
        result = historical.main()
        # Stamp the active entry point as well as the reused frozen worker.
        if parsed.output is not None:
            output = parsed.output / "run.json"
            if output.exists():
                record = json.loads(output.read_text())
                record["scope"] = scope
                record["active_precisions"] = list(ACTIVE_PRECISIONS)
                record.setdefault("implementation_sha256", {}).update({
                    name: sha256(Path(name)) for name in (
                        "scripts/run_active_study.py", "src/pipeline/active_scope.py",
                        "src/pipeline/active_backends.py", "src/pipeline/lowered_backends.py",
                        "src/pipeline/lowered_kitti_backends.py", "src/pipeline/order_free_harness.py",
                        "src/pipeline/fixed_order_dsvt.py",
                        "src/pipeline/active_precision_contract.py")})
                output.write_text(json.dumps(record, indent=2) + "\n")
        return result
    finally:
        for name, value in originals.items(): setattr(historical, name, value)

if __name__ == "__main__":
    raise SystemExit(main())
