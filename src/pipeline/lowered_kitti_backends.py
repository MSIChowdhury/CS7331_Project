"""Active-scope dispatch for lowered KITTI raw-frame families (W4 SECOND, W5 DSVT).

lowered_backends.py is pinned by the registered PointPillars FP4 families, so it
stays unchanged; every other cell is delegated to it (and through it to the
frozen active_backends.py). Rules for both remaining configurations are fixed
here up front so W5 registration needs no further dispatcher module.
Each lowered tier compares only against its own family's FP16 (decision D1).
"""
import json
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.active_backends import require_frozen_calibration
from src.pipeline.configurations import DATASET_CONFIG_HASHES, OPENPCDET_COMMIT
from src.pipeline.lowered_backends import FACTORY, lowered_harness_from_spec
from src.pipeline.precision_contract import weighted_operator_key
from src.pipeline.study_backends import verify_record

KIND = "registered_lowered_matched_family"
RULES = {
    "second_kitti": {"precisions": ["fp16", "bf16", "fp8", "fp4"], "operators": 26,
                     "backend": "lowered-GEMM/matched-FP16-BF16-FP8-FP4"},
    "dsvt_kitti": {"precisions": ["fp16", "fp8", "int8", "fp4"], "operators": 78,
                   "backend": "lowered-GEMM/matched-FP16-FP8-INT8-FP4"},
}
VALIDATION_FRAMES = 3769


def verified_lowered_kitti_family(path, expected_sha256, spec, precision):
    """Execution registration only; measurement contracts and A5 stay separate."""
    family, _ = verify_record(path, expected_sha256)
    rule = RULES.get(spec["id"])
    expected = {"kind": KIND, "factory": FACTORY, "configuration": spec["id"], "pipeline": spec["pipeline"],
                "dataset": "kitti", "checkpoint_sha256": spec["checkpoint_sha256"],
                "config_sha256": spec["config_sha256"],
                "dataset_config_sha256": DATASET_CONFIG_HASHES[spec["dataset_config"]],
                "openpcdet_commit": OPENPCDET_COMMIT}
    if rule is None or any(family.get(key) != value for key, value in expected.items()):
        raise ValueError("Registered lowered family provenance differs from the pinned configuration")
    count = rule["operators"]
    if (family.get("precisions") != rule["precisions"] or precision not in rule["precisions"]
            or family.get("weighted_fallbacks") or family.get("weighted_operators_per_tier") != count):
        raise ValueError("Registered lowered family precision/coverage changed")
    manifest_path = Path(family["manifest_path"])
    if sha256(manifest_path) != family["manifest_sha256"]:
        raise ValueError("Registered lowered family manifest changed")
    require_frozen_calibration(family.get("calibration_ids"), json.loads(manifest_path.read_text()))
    evidence = family.get("evidence", {})
    if not {"review", "setup", "accuracy"} | {"proof_" + t for t in rule["precisions"]} <= set(evidence):
        raise ValueError("Registered lowered family evidence is incomplete")
    records = {name: verify_record(i["path"], i["sha256"])[0] for name, i in evidence.items()}
    setup, setup_sha = records["setup"], evidence["setup"]["sha256"]
    if (setup.get("kind") != "lowered_matched_family" or setup.get("configuration") != spec["id"]
            or setup.get("precisions") != rule["precisions"] or setup.get("weighted_fallbacks")
            or setup.get("weighted_operators_per_tier") != count
            or setup.get("checkpoint_sha256") != spec["checkpoint_sha256"]
            or setup.get("manifest_sha256") != family["manifest_sha256"]
            or setup.get("calibration_ids") != family["calibration_ids"]):
        raise ValueError("Registered lowered setup identity/coverage changed")
    for tier in rule["precisions"]:
        reference, checks = setup["reference_checks"].get(tier, {}), setup["pipeline_checks"].get(tier, [])
        if (reference.get("status") != "passed" or reference["max_rel_l2"] > reference["threshold_rel_l2"]
                or len(reference["operators"]) != count or len(checks) < 2 or any(
                row["status"] != "passed" or not row["actual_openpcdet_forward_equivalent"]
                or not row["all_stage_ablations_equivalent"] or not row["isolated_nms_equivalent"]
                or not row["diagnostic_hooks_removed"] for row in checks)):
            raise ValueError("Registered lowered operator/stage checks incomplete")
    if records["review"].get("status") != "passed" or setup_sha not in json.dumps(records["review"]):
        raise ValueError("Registered review does not cover this lowered setup")
    accuracy = records["accuracy"]
    if (accuracy.get("setup_sha256") != setup_sha or accuracy.get("frames") != VALIDATION_FRAMES
            or set(accuracy.get("tiers", {})) != set(rule["precisions"])
            or any(t["status"] != "passed" or t["completed_inference_frames"] != VALIDATION_FRAMES
                   for t in accuracy["tiers"].values())
            or sha256(Path(evidence["accuracy"]["path"]).parent / "results.csv") != accuracy["results_sha256"]):
        raise ValueError("Registered lowered native accuracy incomplete")
    for tier in rule["precisions"]:
        proof, kernels = records["proof_" + tier], records["proof_" + tier].get("kernels", [])
        operators = {op["name"] for op in setup["reference_checks"][tier]["operators"]}
        if (proof.get("precision") != tier or proof.get("setup_sha256") != setup_sha
                or proof.get("native_weighted_kernel_count") != count or proof.get("weighted_fallbacks")
                or {weighted_operator_key(k) for k in kernels} != operators or len(kernels) != count
                or any(not k["executed_native_instruction_sites"] or k["native_instruction_execution_sum"] <= 0
                       for k in kernels)):
            raise ValueError("Registered lowered instruction coverage incomplete")
    return family, records


def lowered_kitti_harness_from_spec(spec, precision, root, evidence):
    identity = evidence.get("family")
    if spec["id"] not in RULES or identity is None:
        return lowered_harness_from_spec(spec, precision, root, evidence)
    if evidence.get("status") != "passed":
        raise ValueError("Registered execution family is not validated")
    family, _ = verify_record(identity["path"], identity["sha256"])
    if family.get("factory") != FACTORY:
        return lowered_harness_from_spec(spec, precision, root, evidence)
    family, _ = verified_lowered_kitti_family(identity["path"], identity["sha256"], spec, precision)
    from src.pipeline.lowered_family import lowered_family_from_setup
    from src.pipeline.stage_harness import StageHarness
    wrapper = lowered_family_from_setup(family["evidence"]["setup"]["path"], precision)
    wrapper.report["registered_family_sha256"] = identity["sha256"]
    return StageHarness(wrapper, spec["pipeline"], RULES[spec["id"]]["backend"])
