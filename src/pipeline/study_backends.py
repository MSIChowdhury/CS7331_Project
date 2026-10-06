"""Verify and dispatch registered deployment families without changing legacy forwards."""
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import DATASET_CONFIG_HASHES, OPENPCDET_COMMIT
from src.pipeline.precision_contract import checked_json, weighted_operator_key


def verify_record(path, expected_sha256=None):
    record, identity = checked_json(path, expected_sha256)
    if record.get("status") != "passed":
        raise ValueError("Incomplete registered backend evidence: " + str(path))
    for filename, digest in record.get("implementation_sha256", {}).items():
        if sha256(Path(filename)) != digest:
            raise ValueError("Backend evidence implementation changed: " + filename)
    for artifact in record.get("artifacts", {}).values():
        if sha256(Path(artifact["path"])) != artifact["sha256"]:
            raise ValueError("Backend evidence artifact changed: " + artifact["path"])
    return record, identity


def verified_second_family(path, expected_sha256, spec, manifest_path, precision):
    """Execution registration is separate from measurement/Phase A acceptance."""
    if (spec["id"], spec["pipeline"], spec["dataset"]) != ("second_kitti", "second", "kitti"):
        raise ValueError("SECOND family cannot load another configuration")
    if precision not in ("fp16", "int8"):
        raise ValueError("SECOND family does not implement the requested precision")
    family, _ = verify_record(path, expected_sha256)
    expected = {
        "kind": "registered_second_matched_family", "factory": "SecondMatchedGemmBackend",
        "configuration": spec["id"], "pipeline": spec["pipeline"], "dataset": spec["dataset"],
        "checkpoint_sha256": spec["checkpoint_sha256"], "config_sha256": spec["config_sha256"],
        "dataset_config_sha256": DATASET_CONFIG_HASHES[spec["dataset_config"]],
        "openpcdet_commit": OPENPCDET_COMMIT, "manifest_sha256": sha256(Path(manifest_path)),
    }
    if any(family.get(key) != value for key, value in expected.items()):
        raise ValueError("Registered family provenance differs from the pinned configuration")
    if (family.get("precisions") != ["fp16", "int8"] or family.get("weighted_fallbacks")
            or family.get("weighted_operators_per_tier") != 26):
        raise ValueError("Registered family precision/coverage changed")
    manifest, _ = checked_json(manifest_path)
    ids = family.get("calibration_ids")
    heldout = set().union(*(set(manifest["roles"].get(role, [])) for role in
                            ("full_validation", "controller_validation", "controller_test")))
    if (ids != manifest["roles"]["calibration"] or len(ids) != 100 or len(set(ids)) != 100
            or not set(ids) <= set(manifest["roles"]["controller_train"]) or set(ids) & heldout):
        raise ValueError("Registered family requires the exact frozen training calibration role")
    evidence = family.get("evidence", {})
    required = {"paired_review", "setup", "accuracy", "instructions", "fp16_instructions", "runtime", "stages"}
    if not required <= set(evidence):
        raise ValueError("Registered family evidence is incomplete")
    records = {}
    for name, identity in evidence.items():
        records[name], _ = verify_record(identity["path"], identity["sha256"])
    setup = records["setup"]
    for filename, expected_digest in setup["linked_evidence_sha256"].items():
        verify_record(filename, expected_digest)
    if (setup["checkpoint_sha256"] != spec["checkpoint_sha256"]
            or setup["manifest_sha256"] != family["manifest_sha256"]
            or setup["calibration_ids"] != ids or setup["weighted_fallbacks"]
            or setup["native_weighted_operator_count"] != 26):
        raise ValueError("Registered setup identity/coverage changed")
    setup_sha = evidence["setup"]["sha256"]
    for name in ("accuracy", "instructions", "fp16_instructions", "runtime", "stages"):
        if records[name].get("setup_sha256") != setup_sha:
            raise ValueError("Registered evidence belongs to another deployed setup")
    for block in setup["blocks"]:
        for tier in ("fp16", "int8"):
            engine = block["engines"][tier]
            if sha256(Path(engine["engine_path"])) != engine["engine_sha256"]:
                raise ValueError("Registered block engine changed")
            checked_json(engine["inspector_path"], engine["inspector_sha256"])
            if engine["coverage"]["native_convolution_layers"] != 6 or engine["coverage"]["fallback_layers"]:
                raise ValueError("Registered dense native coverage incomplete")
    for tier, name in (("fp16", "fp16_instructions"), ("int8", "instructions")):
        proof = records[name]
        kernels = proof["kernels"]
        if (proof.get("precision") != tier or proof.get("native_weighted_kernel_count") != 26
                or proof.get("coverage") != {"sparse": 12, "dense_conv": 12, "deconv_gemm": 2}
                or len(kernels) != 26 or len({weighted_operator_key(k) for k in kernels}) != 26
                or any(not k["executed_native_instruction_sites"] or k["native_instruction_execution_sum"] <= 0
                       for k in kernels)):
            raise ValueError("Registered weighted instruction coverage incomplete")
    accuracy = records["accuracy"]
    if (accuracy["frames"] != 3769 or accuracy["checkpoint_sha256"] != spec["checkpoint_sha256"]
            or set(accuracy["tiers"]) != {"fp16", "int8"}
            or any(tier["status"] != "passed" or tier["completed_inference_frames"] != 3769
                   for tier in accuracy["tiers"].values())
            or accuracy["tiers"]["fp16"]["normalization"] != accuracy["tiers"]["int8"]["normalization"]):
        raise ValueError("Registered matched native accuracy incomplete")
    results = evidence["accuracy"]["path"]
    if sha256(Path(results).parent / "results.csv") != accuracy["results_sha256"]:
        raise ValueError("Registered native accuracy ResultRows changed")
    stages = records["stages"]
    if len(stages["checks"]) != 4 or any(
            not row["actual_openpcdet_forward_equivalent"] or not row["all_stage_ablations_equivalent"]
            or not row["isolated_nms_equivalent"] or not row["diagnostic_hooks_removed"]
            for row in stages["checks"]):
        raise ValueError("Registered deployment-stage checks incomplete")
    return family, records


def study_harness_from_spec(spec, precision, root, evidence):
    from src.pipeline.stage_harness import StageHarness
    if evidence.get("family") is None:
        return StageHarness.from_spec(spec, precision, root, evidence)
    identity = evidence["family"]
    if evidence.get("status") != "passed":
        raise ValueError("Registered execution family is not validated")
    family, _ = verified_second_family(identity["path"], identity["sha256"], spec,
                                      evidence["data_manifest"], precision)
    from src.pipeline.second_matched_backend import SecondMatchedGemmBackend
    wrapper = SecondMatchedGemmBackend(root, precision, family["evidence"]["setup"]["path"])
    wrapper.report["registered_family_sha256"] = identity["sha256"]
    return StageHarness(wrapper, spec["pipeline"], "spconv/TRT-blocks/GEMM-deblocks")
