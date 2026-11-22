# Copy of review_pointpillars_gemm_backend.py (hash-pinned by the frozen review) with evidence paths as arguments,
# for the tuned-INT8 re-registration of 2026-11-22. Checks are unchanged.
"""Review matched PointPillars candidate evidence without accepting Phase B."""
import argparse
from collections import Counter
import csv
import re
from datetime import datetime, timezone
import json
from pathlib import Path
from src.data.kitti_manifest import sha256
from scripts.summarize_pointpillars_gemm_instructions import validate_coverage
from src.pipeline.precision_contract import CONTRACT_VERSION, validate_accumulator_contract


def verified(path):
    path=Path(path);record=json.loads(path.read_text())
    if record["status"]!="passed": raise ValueError("Successful evidence required: "+str(path))
    for name,expected in record.get("implementation_sha256",{}).items():
        if sha256(Path(name))!=expected: raise ValueError("Frozen implementation changed: "+name)
    for name,expected in record.get("linked_evidence_sha256",{}).items():
        if sha256(Path(name))!=expected: raise ValueError("Linked evidence changed: "+name)
    for artifact in record.get("artifacts",{}).values():
        if sha256(Path(artifact["path"]))!=artifact["sha256"]: raise ValueError("Evidence artifact changed")
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--tests",type=Path,required=True)
    p.add_argument("--setup-pattern",required=True)
    p.add_argument("--accuracy-pattern",required=True)
    p.add_argument("--proof-root",required=True)
    p.add_argument("--merged",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    tests_text=args.tests.read_text()
    passed=re.search(r"(\d+) passed",tests_text)
    if passed is None or "FAILURES" in tests_text or "ERRORS" in tests_text:
        raise ValueError("Passing regression output required")
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
        "study_results":False,"phase_b_ready":False,"measurement_contract_acceptance":"pending",
        "registry_integration":"pending; existing 12-path study inventory preserved",
        "accuracy_preservation_claim":"not supported by full native results; no new acceptance threshold or validation-based recipe selection",
        "regression_tests":{"path":str(args.tests),"sha256":sha256(args.tests),"passed":int(passed[1])},
        "configs":{}}
    evidence={}
    for dataset in ("kitti","nuscenes"):
        setup_path=Path(args.setup_pattern.format(dataset=dataset))
        accuracy_path=Path(args.accuracy_pattern.format(dataset=dataset))
        setup=verified(setup_path);accuracy=verified(accuracy_path)
        evidence[str(setup_path)]=sha256(setup_path);evidence[str(accuracy_path)]=sha256(accuracy_path)
        manifest_path=Path(setup["manifest_path"]);manifest=json.loads(manifest_path.read_text())
        if setup["manifest_sha256"]!=sha256(manifest_path) or accuracy["manifest_sha256"]!=sha256(manifest_path):
            raise ValueError("Matched manifest mismatch")
        if setup["calibration_ids"]!=manifest["roles"]["calibration"] or len(setup["calibration_ids"])!=100 or set(setup["calibration_ids"])&set(manifest["roles"]["full_validation"]):
            raise ValueError("Training calibration provenance failed")
        for name,expected in setup["input_tensor_sha256"].items():
            if sha256(Path(name))!=expected: raise ValueError("Original frozen producer input changed")
        for block in setup["blocks"]:
            for key in ("calibration_input_sha256","int8_training_output_sha256"):
                for name,expected in block[key].items():
                    if sha256(Path(name))!=expected: raise ValueError("Deployed calibration tensor changed")
        if accuracy["setup_sha256"]!=sha256(setup_path) or accuracy["checkpoint_sha256"]!=setup["checkpoint_sha256"] or accuracy["frames"]!=(3769 if dataset=="kitti" else 6019):
            raise ValueError("Complete matched accuracy provenance failed")
        results_path=accuracy_path.parent/"results.csv"
        if sha256(results_path)!=accuracy["results_sha256"]: raise ValueError("Accuracy ResultRows changed")
        config={"matched_factory":"pointpillars_gemm_from_setup","weighted_operators":19,"weighted_fallbacks":[],"tiers":{}}
        for precision in ("fp16","int8"):
            proof_path=Path(args.proof_root)/(dataset+"_"+precision)/"proof.json"
            proof=verified(proof_path);evidence[str(proof_path)]=sha256(proof_path)
            if proof["setup_sha256"]!=sha256(setup_path) or proof["precision"]!=precision or proof["dataset"]!=dataset or proof["pipeline"]!="pointpillars":
                raise ValueError("Instruction identity/provenance mismatch")
            validate_coverage(proof["kernels"],setup,precision)
            if any(k["executed_native_instruction_sites"]<=0 or k["native_instruction_execution_sum"]<=0 for k in proof["kernels"]):
                raise ValueError("Static-only instruction proof")
            for entry in setup["blocks"]+([setup["downsample"]] if dataset=="nuscenes" else []):
                row=entry["engines"][precision]
                for kind in ("engine","inspector"):
                    if sha256(Path(row[kind+"_path"]))!=row[kind+"_sha256"]: raise ValueError("Deployment engine/inspector changed")
            checks=setup["pipeline_checks"][precision]
            if len(checks)!=2 or any(c["status"]!="passed" or not all(c[k] for k in (
                    "actual_openpcdet_forward_equivalent","all_stage_ablations_equivalent",
                    "isolated_nms_equivalent","diagnostic_hooks_removed")) for c in checks):
                raise ValueError("Production/stage prerequisite failed")
            acc=accuracy["tiers"][precision]
            if acc["status"]!="passed" or acc["completed_inference_frames"]!=accuracy["frames"] or acc["normalization"]!=setup["normalization"]:
                raise ValueError("Full native accuracy or matched normalization failed")
            if dataset=="kitti":
                if len(acc["ap_r11_3d_strict"])!=3 or sum("_3d/" in k for k in acc["ap_r40"])!=9:
                    raise ValueError("Full strict KITTI class/difficulty metrics missing")
                metrics={"Car_moderate_R11":acc["ap_r11_3d_strict"]["Car"]["moderate"],
                    "all_classes_and_difficulties":True}
            else:
                summary=accuracy_path.parent/precision/"metrics_summary.json"
                if sha256(summary)!=acc["frozen_native_metrics_sha256"]: raise ValueError("Native nuScenes metric summary changed")
                metrics={"mAP":acc["map_metric"],"NDS":acc["nds"],"per_class_summary_preserved":True}
            config["tiers"][precision]={"native_backbone_precision_verified":True,"weighted_operator_count":19,
                "accumulators":proof["matrix_accumulator_operator_counts"],
                "integer_execution":dict(Counter(k["integer_weighted_execution"] for k in proof["kernels"])) if precision=="int8" else None,
                "normalization":setup["normalization"],"full_native_accuracy":metrics,
                "pipeline":"pointpillars","dataset":dataset,"precision":precision,
                "accumulator_precision":"INT32" if precision=="int8" else "per_operator",
                "accumulator_policy":{"selection":"fixed" if precision=="int8" else "backend_tactic",
                    "evidence_scope":"captured_training_frames","captured_frames":[proof["frame"]],
                    "shape_generalization":"not established","review":"pending"},
                "operator_accumulators":[{"logical_operator":k["logical_operator"],
                    "matrix_accumulator_precisions":k["matrix_accumulator_precisions"],
                    "frame":proof["frame"],"evidence":{"path":str(proof_path),"sha256":sha256(proof_path)}}
                    for k in proof["kernels"]]}
            validate_accumulator_contract(config["tiers"][precision])
            config["tiers"][precision]["accumulator_metadata_validation"]="passed"
        record["configs"]["pointpillars_"+dataset]=config
    record.update(status="passed",native_candidate_cells=4,closed_int8_weighted_fallback_cells=2,
        linked_evidence_sha256=evidence,contract_version=CONTRACT_VERSION,
        implementation_sha256={str(Path(__file__)):sha256(Path(__file__)),
            "src/pipeline/precision_contract.py":sha256(Path("src/pipeline/precision_contract.py"))},
        limitations=["Candidate setup closure, not a reviewed study measurement contract",
            "All four configs and six tiers remain committed; BF16/FP8 PointPillars deblocks and twelve unavailable cells remain",
            "Arithmetic capture covers one frozen training frame per dataset/tier; shape/tactic generalization not established",
            "INT8 activation scales are the W3b-ext tuned scales (selected on training-split frames; no held-out selection)",
            "No latency, energy, E1-E4 or Phase C result"])
    merged=Path(args.merged)
    if merged.exists(): raise FileExistsError(merged)
    rows=[];fields=None
    for dataset,count in (("kitti",36),("nuscenes",4)):
        path=Path(args.accuracy_pattern.format(dataset=dataset)).parent/"results.csv"
        with path.open(newline="") as stream:
            reader=csv.DictReader(stream);current=list(reader)
            if fields is not None and fields!=reader.fieldnames:
                raise ValueError("ResultRow schemas differ")
            fields=reader.fieldnames
        if len(current)!=count or any(r["pipeline"]!="pointpillars" or r["dataset"]!=dataset for r in current):
            raise ValueError("Complete tagged accuracy ResultRows required")
        rows.extend(current)
    with merged.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    record["merged_accuracy_results"]={"path":str(merged),"sha256":sha256(merged),"rows":len(rows)}
    (args.output/"review.json").write_text(json.dumps(record,indent=2)+"\n")
    k=record["configs"]["pointpillars_kitti"]["tiers"]
    n=record["configs"]["pointpillars_nuscenes"]["tiers"]
    lines=["# Tuned PointPillars INT8 review (re-registration 2026-11-22)","",
        "Same checks as review_pointpillars_gemm_backend.py on the tuned-INT8 setups: all 19 weighted operators execute "
        "the requested arithmetic (Nsight instruction proofs), production/stage checks pass, full native accuracy is complete.","",
        "| Tier | KITTI Car moderate AP_R11 | nuScenes mAP / NDS | KITTI INT8 execution | nuScenes INT8 execution |","|---|---|---|---|---|"]
    for t in ("fp16","int8"):
        lines.append(f"| {t} | {k[t]['full_native_accuracy']['Car_moderate_R11']:.2f} | {n[t]['full_native_accuracy']['mAP']:.2f} / "
                     f"{n[t]['full_native_accuracy']['NDS']:.2f} | {k[t]['integer_execution']} | {n[t]['integer_execution']} |")
    (args.output/"README.md").write_text("\n".join(lines)+"\n")

    print(json.dumps({"status":"passed","configs":{k:{p:v["full_native_accuracy"] for p,v in c["tiers"].items()} for k,c in record["configs"].items()}}),flush=True)


if __name__=="__main__":
    main()
