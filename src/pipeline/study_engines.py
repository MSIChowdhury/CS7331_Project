"""Verify native study-engine identity before accuracy or measurement use."""
import json
from pathlib import Path
from scripts.check_backbone_precision import convolution_coverage
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import DATASET_CONFIG_HASHES, OPENPCDET_COMMIT, check_artifact

def verified_study_engine(path,spec,manifest_path,precision):
    path=Path(path);manifest_path=Path(manifest_path)
    evidence=json.loads(path.read_text());manifest=json.loads(manifest_path.read_text())
    if precision not in ("fp16","bf16","fp8","int8"):
        raise ValueError("Only verified native study tiers may load")
    expected={"pipeline":spec["pipeline"],"dataset":spec["dataset"],"requested_precision":precision,
              "checkpoint_sha256":spec["checkpoint_sha256"],"config_sha256":spec["config_sha256"],
              "dataset_config_sha256":DATASET_CONFIG_HASHES[spec["dataset_config"]],
              "openpcdet_commit":OPENPCDET_COMMIT,"manifest_sha256":sha256(manifest_path),"status":"passed"}
    if any(evidence.get(k)!=v for k,v in expected.items()):
        raise ValueError("Study engine provenance mismatch")
    if precision in ("fp8","int8"):
        ids=(evidence.get("calibration") or {}).get("ids")
        heldout = set().union(*(set(manifest["roles"].get(role, [])) for role in
                                ("full_validation", "controller_validation", "controller_test")))
        if ids!=manifest["roles"]["calibration"] or len(ids)!=100 or len(set(ids))!=100 or not set(ids)<=set(manifest["roles"]["controller_train"]) or set(ids)&heldout:
            raise ValueError("Engine requires the exact frozen training calibration role")
    engine=path.parent/"cache"/("backbone_"+precision+".engine")
    inspector=path.parent/("layers_"+precision+".json")
    if check_artifact(engine,evidence.get("engine_sha256"))["status"]!="passed":
        raise ValueError("Study engine changed")
    if check_artifact(inspector,evidence.get("inspector_sha256"))["status"]!="passed":
        raise ValueError("Inspector changed")
    coverage=convolution_coverage(json.loads(inspector.read_text()),precision)
    if coverage["native_convolution_layers"]<1 or coverage!=evidence["coverage"]:
        raise ValueError("Native weighted coverage not established")
    if not evidence.get("execution",{}).get("finite_predictions"):
        raise ValueError("Engine predictions not verified")
    return engine,evidence
