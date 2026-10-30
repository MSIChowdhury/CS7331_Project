"""Active-scope dispatch for registered PointPillars families.

The frozen study_backends.py is pinned by the registered SECOND family, so it
stays unchanged; every non-PointPillars cell is delegated to it.
"""
import json
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import DATASET_CONFIG_HASHES, OPENPCDET_COMMIT
from src.pipeline.precision_contract import weighted_operator_key
from src.pipeline.study_backends import study_harness_from_spec, verify_record

POINTPILLARS_FAMILIES = {
    "visible_pointpillars_from_setup": {"setup_kind": "pointpillars_visible_float_candidate",
        "precisions": ["fp16", "bf16", "fp8"], "backend": "TRT-level1-blocks/matched-float-GEMM-deblocks"},
    "pointpillars_gemm_from_setup": {"setup_kind": None,
        "precisions": ["fp16", "int8"], "backend": "TRT-blocks/GEMM-deblocks"},
}
VALIDATION_FRAMES = {"kitti": 3769, "nuscenes": 6019}
WEIGHTED_OPERATORS = 19


def require_frozen_calibration(ids, manifest):
    heldout = set().union(*(set(manifest["roles"].get(role, [])) for role in
                            ("full_validation", "controller_validation", "controller_test")))
    if (ids != manifest["roles"]["calibration"] or len(ids) != 100 or len(set(ids)) != 100
            or not set(ids) <= set(manifest["roles"]["controller_train"]) or set(ids) & heldout):
        raise ValueError("Registered family requires the exact frozen training calibration role")


def verified_pointpillars_family(path, expected_sha256, spec, precision):
    """Execution registration only; measurement contracts and A5 stay separate."""
    family, _ = verify_record(path, expected_sha256)
    rule = POINTPILLARS_FAMILIES.get(family.get("factory"))
    expected = {
        "kind": "registered_pointpillars_matched_family", "configuration": spec["id"],
        "pipeline": "pointpillars", "dataset": spec["dataset"],
        "checkpoint_sha256": spec["checkpoint_sha256"], "config_sha256": spec["config_sha256"],
        "dataset_config_sha256": DATASET_CONFIG_HASHES[spec["dataset_config"]],
        "openpcdet_commit": OPENPCDET_COMMIT,
    }
    if (rule is None or spec["pipeline"] != "pointpillars"
            or any(family.get(key) != value for key, value in expected.items())):
        raise ValueError("Registered family provenance differs from the pinned configuration")
    if (family.get("precisions") != rule["precisions"] or precision not in rule["precisions"]
            or family.get("weighted_fallbacks") or family.get("weighted_operators_per_tier") != WEIGHTED_OPERATORS):
        raise ValueError("Registered family precision/coverage changed")
    manifest_path = Path(family["manifest_path"])
    if sha256(manifest_path) != family["manifest_sha256"]:
        raise ValueError("Registered family manifest changed")
    require_frozen_calibration(family.get("calibration_ids"), json.loads(manifest_path.read_text()))
    evidence = family.get("evidence", {})
    required = {"review", "setup", "accuracy"} | {"proof_" + tier for tier in rule["precisions"]}
    if not required <= set(evidence):
        raise ValueError("Registered family evidence is incomplete")
    records = {name: verify_record(identity["path"], identity["sha256"])[0]
               for name, identity in evidence.items()}
    setup, setup_sha = records["setup"], evidence["setup"]["sha256"]
    if (setup.get("kind") != rule["setup_kind"] or setup.get("precisions") != rule["precisions"]
            or setup.get("weighted_fallbacks") or setup.get("total_weighted_operator_count") != WEIGHTED_OPERATORS
            or setup.get("checkpoint_sha256") != spec["checkpoint_sha256"]
            or setup.get("manifest_sha256") != family["manifest_sha256"]
            or setup.get("calibration_ids") != family["calibration_ids"]):
        raise ValueError("Registered setup identity/coverage changed")
    for tier in rule["precisions"]:
        checks = setup["pipeline_checks"].get(tier, [])
        if len(checks) < 2 or any(
                row["status"] != "passed" or not row["actual_openpcdet_forward_equivalent"]
                or not row["all_stage_ablations_equivalent"] or not row["isolated_nms_equivalent"]
                or not row["diagnostic_hooks_removed"] for row in checks):
            raise ValueError("Registered deployment-stage checks incomplete")
    # Reviews link setups in differently shaped fields; require the exact digest.
    if records["review"].get("status") != "passed" or setup_sha not in json.dumps(records["review"]):
        raise ValueError("Registered review does not cover this deployed setup")
    accuracy = records["accuracy"]
    frames = VALIDATION_FRAMES[spec["dataset"]]
    if (accuracy.get("setup_sha256") != setup_sha or accuracy.get("frames") != frames
            or set(accuracy.get("tiers", {})) != set(rule["precisions"])
            or any(tier["status"] != "passed" or tier["completed_inference_frames"] != frames
                   for tier in accuracy["tiers"].values())):
        raise ValueError("Registered matched native accuracy incomplete")
    if sha256(Path(evidence["accuracy"]["path"]).parent / "results.csv") != accuracy["results_sha256"]:
        raise ValueError("Registered native accuracy ResultRows changed")
    for tier in rule["precisions"]:
        proof = records["proof_" + tier]
        kernels = proof.get("kernels", [])
        if (proof.get("precision") != tier or proof.get("setup_sha256") != setup_sha
                or proof.get("native_weighted_kernel_count") != WEIGHTED_OPERATORS or proof.get("weighted_fallbacks")
                or len(kernels) != WEIGHTED_OPERATORS
                or len({weighted_operator_key(k) for k in kernels}) != WEIGHTED_OPERATORS
                or any(not k["executed_native_instruction_sites"] or k["native_instruction_execution_sum"] <= 0
                       for k in kernels)):
            raise ValueError("Registered weighted instruction coverage incomplete")
    return family, records


def active_harness_from_spec(spec, precision, root, evidence):
    identity = evidence.get("family")
    if spec["pipeline"] != "pointpillars" or identity is None:
        return study_harness_from_spec(spec, precision, root, evidence)
    if evidence.get("status") != "passed":
        raise ValueError("Registered execution family is not validated")
    family, _ = verified_pointpillars_family(identity["path"], identity["sha256"], spec, precision)
    from src.pipeline.stage_harness import StageHarness
    from src.pipeline.pointpillars_gemm_backend import pointpillars_gemm_from_setup
    from src.pipeline.visible_pointpillars_backend import visible_pointpillars_from_setup
    factory = {"visible_pointpillars_from_setup": visible_pointpillars_from_setup,
               "pointpillars_gemm_from_setup": pointpillars_gemm_from_setup}[family["factory"]]
    wrapper = factory(family["evidence"]["setup"]["path"], precision)
    wrapper.report["registered_family_sha256"] = identity["sha256"]
    return StageHarness(wrapper, "pointpillars", POINTPILLARS_FAMILIES[family["factory"]]["backend"])
