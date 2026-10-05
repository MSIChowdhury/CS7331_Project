"""Freeze SECOND backend evidence without opening the full Phase B gate."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from scripts.check_backbone_precision import convolution_coverage
from src.data.kitti_manifest import sha256
from src.pipeline.precision_contract import checked_json
from src.pipeline.configurations import CONFIGURATIONS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    base=Path("experiments/phase_a_setup")
    paths={
        "sparse":base/"2026-10-05-second-padded-int8-prototype/integration.json",
        "setup":base/"2026-10-05-second-gemm-native-int8/setup.json",
        "accuracy":base/"2026-10-05-second-matched-full-validation/accuracy.json",
        "instructions":base/"2026-10-05-second-gemm-instruction-proof/proof.json",
        "stages":base/"2026-10-05-second-gemm-stages/stages.json"}
    evidence={}
    records={}
    for name,path in paths.items():
        value,identity=checked_json(path)
        if value["status"]!="passed":
            raise ValueError("Incomplete backend evidence: "+name)
        records[name]=value
        evidence[name]=identity
        for filename,expected in value.get("implementation_sha256",{}).items():
            if sha256(Path(filename))!=expected:
                raise ValueError("Implementation changed: "+filename)
    setup,accuracy,proof,stages=(records[k] for k in ("setup","accuracy","instructions","stages"))
    sparse=records["sparse"]
    manifest_path=base/"2026-10-03-kitti-full/data_manifest.json"
    manifest=json.loads(manifest_path.read_text())
    ids=setup["calibration_ids"]
    heldout=set().union(*(set(manifest["roles"].get(role,[])) for role in
        ("full_validation","controller_validation","controller_test")))
    if (ids!=manifest["roles"]["calibration"] or len(ids)!=100 or len(set(ids))!=100
            or not set(ids)<=set(manifest["roles"]["controller_train"]) or set(ids)&heldout):
        raise ValueError("Calibration role violation")
    for value in (sparse,setup,accuracy,stages):
        if value["manifest_sha256"]!=sha256(manifest_path):
            raise ValueError("Manifest mismatch")
    for filename,expected in setup["linked_evidence_sha256"].items():
        if sha256(Path(filename))!=expected:
            raise ValueError("Linked setup changed")
    for filename,expected in setup["input_tensor_sha256"].items():
        if sha256(Path(filename))!=expected:
            raise ValueError("Calibration tensor changed")
    for block in setup["blocks"]:
        for group in ("calibration_input_sha256","int8_training_output_sha256"):
            if len(block[group])!=100:
                raise ValueError("Incomplete block calibration")
            for filename,expected in block[group].items():
                if sha256(Path(filename))!=expected:
                    raise ValueError("Block calibration changed")
        for precision,tier in block["engines"].items():
            if sha256(Path(tier["engine_path"]))!=tier["engine_sha256"]:
                raise ValueError("Block engine changed")
            details,_=checked_json(tier["inspector_path"],tier["inspector_sha256"])
            coverage=convolution_coverage(details,precision)
            if coverage!=tier["coverage"] or coverage["native_convolution_layers"]!=6 or coverage["fallback_layers"]:
                raise ValueError("Incomplete block weighted coverage")
    if (sparse["native_sparse_layer_count"]!=12 or sparse["sparse_fallback_layers"]
            or not sparse["auditor_removed"] or not sparse["validation_hooks_removed"]
            or len(sparse["frames"])!=3 or len(setup["deconv_checks"])!=6
            or setup["native_weighted_operator_count"]!=26 or setup["weighted_fallbacks"]):
        raise ValueError("Incomplete sparse/deconv coverage")
    for frame in sparse["frames"]:
        if set(frame["layers"])!=set(setup["sparse_ranges"]):
            raise ValueError("Sparse numerical coverage changed")
        if any(x["max_quantization_steps_vs_reference"]>2.01 for x in frame["layers"].values()):
            raise ValueError("Sparse numerical tolerance failed")
    if (proof["native_weighted_kernel_count"]!=26 or len(proof["kernels"])!=26
            or proof["coverage"]!={"sparse":12,"dense_conv":12,"deconv_gemm":2}):
        raise ValueError("Full weighted native instruction coverage required")
    for artifact in proof["artifacts"].values():
        if sha256(Path(artifact["path"]))!=artifact["sha256"]:
            raise ValueError("Instruction evidence changed")
    if any(not x["executed_native_instruction_sites"] or x["native_instruction_execution_sum"]<=0
           for x in proof["kernels"]):
        raise ValueError("Static or unexecuted instructions cannot verify native arithmetic")
    for value in (accuracy,proof,stages):
        if value["setup_sha256"]!=sha256(paths["setup"]):
            raise ValueError("Backend setup mismatch")
    spec=next(x for x in CONFIGURATIONS if x["id"]=="second_kitti")
    if (accuracy["frames"]!=3769 or accuracy["checkpoint_sha256"]!=spec["checkpoint_sha256"]
            or any(x["completed_inference_frames"]!=3769 or x["status"]!="passed"
                   for x in accuracy["tiers"].values()) or set(accuracy["tiers"])!={"fp16","int8"}):
        raise ValueError("Complete matched full native accuracy required")
    if accuracy["tiers"]["fp16"]["normalization"]!=accuracy["tiers"]["int8"]["normalization"]:
        raise ValueError("Unmatched normalization")
    if len(stages["checks"])!=4 or any(
        not x["actual_openpcdet_forward_equivalent"] or not x["all_stage_ablations_equivalent"]
        or not x["isolated_nms_equivalent"] or not x["diagnostic_hooks_removed"] for x in stages["checks"]):
        raise ValueError("Production-stage boundary check incomplete")
    results_path=paths["accuracy"].parent/"results.csv"
    if sha256(results_path)!=accuracy["results_sha256"]:
        raise ValueError("Accuracy ResultRows changed")
    rows=list(csv.DictReader(results_path.open()))
    if len(rows)!=36 or any(x["pipeline"]!="second" or x["dataset"]!="kitti"
                           or x["measurement"]!="accuracy" for x in rows):
        raise ValueError("Wrong ResultRows")
    tests_path=base/"2026-10-05-second-gemm-native-int8/full-tests.txt"
    if "109 passed" not in tests_path.read_text() or " failed" in tests_path.read_text():
        raise ValueError("Full regression checks incomplete")
    a,b=(accuracy["tiers"][p] for p in ("fp16","int8"))
    losses={k:b["ap_r40"][k]-a["ap_r40"][k] for k in a["ap_r40"] if "_3d/" in k}
    if len(losses)!=9:
        raise ValueError("All nine strict 3D R40 scores required")
    args.output.mkdir(parents=True)
    destination=Path("results/csvs/phase_a_second_matched_gemm_accuracy.csv")
    shutil.copy2(results_path,destination)
    summary={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed",
        "pipeline":"second","dataset":"kitti","phase_b_ready":False,
        "scope_decision":"User chose A: original four-config six-tier scope retained",
        "evidence":evidence,"new_backend":{"native_weighted_operators":26,"weighted_fallbacks":0,
            "sparse":12,"dense_conv":12,"deconv":2},
        "execution_status":"New complete SECOND INT8 candidate verified; registered study factory/contract not promoted",
        "registered_execution_cells":11,"additional_execution_candidates":1,"reviewed_measurement_contract_cells":0,
        "normalization":a["normalization"],"tests":109,"stage_checks":4,
        "Car_moderate_strict_3d_AP_R11_percent":{"fp16":a["ap_r11_3d_strict"]["Car"]["moderate"],
            "int8":b["ap_r11_3d_strict"]["Car"]["moderate"],
            "int8_minus_fp16_pp":b["ap_r11_3d_strict"]["Car"]["moderate"]-a["ap_r11_3d_strict"]["Car"]["moderate"]},
        "strict_3d_AP_R40_int8_minus_fp16_pp":losses,
        "latency":"not benchmarked","energy":"not measured","autotuners":"not started",
        "results":{"path":str(destination),"sha256":sha256(destination)},
        "tests_evidence":{"path":str(tests_path),"sha256":sha256(tests_path)},
        "implementation_sha256":{str(Path(__file__)):sha256(Path(__file__))},
        "remaining":["Register/freeze the new matched family after precision-contract review",
            "Remaining 12 unimplemented or unverified complete precision paths",
            "Per-tier signed arithmetic/accumulator/normalization/production contract and A5 review",
            "Phase B fixed-frame latency/energy/ablation/profiling sweep and E1-E4 review"],
        "limitations":["INT8 accuracy losses are retained; no validation-based calibration selection or retraining",
            "Instruction coverage is one steady training frame, not every validation shape",
            "Typed/inspection/executed arithmetic and final study acceptance remain separate",
            "FP16 instruction/accumulator acceptance for this new matched family remains pending",
            "Sparse FP16 uses upstream unpadded channels; INT8 requires channel padding and its production overhead",
            "Historical provisional FP16 normalization comparison was superseded"]}
    (args.output/"review.json").write_text(json.dumps(summary,indent=2)+"\n")
    lines=["# SECOND native INT8 backend engineering","",
        "The user selected A: preserve all four configurations and six tiers. This completes the first backend implementation step; Phase B remains gated.","",
        "The new candidate executes all 26 weighted SECOND backbone operators with native integer-8 arithmetic: 12 sparse convolutions, 12 dense convolutions and two non-overlapping transposed convolutions lowered to GEMM. No weighted FP16 fallback remains in the INT8 path. Sparse/deblock normalization, VFE and detection head remain FP32; TRT block inference BatchNorm is folded. FP16 uses the same checkpoint, logical topology and spconv/TRT-block/GEMM backend family with restored checkpoint FP32 normalization.","",
        "| Full KITTI validation (3,769 frames each) | Matched FP16 | INT8 | Difference |",
        "|---|---:|---:|---:|",
        f"| Car moderate strict 3D AP_R11 (%) | {a['ap_r11_3d_strict']['Car']['moderate']:.4f} | {b['ap_r11_3d_strict']['Car']['moderate']:.4f} | {summary['Car_moderate_strict_3d_AP_R11_percent']['int8_minus_fp16_pp']:.4f} pp |",
        f"| Pedestrian easy strict 3D AP_R40 (%) | {a['ap_r40']['Pedestrian_3d/easy_R40']:.4f} | {b['ap_r40']['Pedestrian_3d/easy_R40']:.4f} | {losses['Pedestrian_3d/easy_R40']:.4f} pp |","",
        "All nine strict 3D R40 class/difficulty metrics and complete native evaluator text are retained. INT8 is not accuracy preserving. Exactly the frozen 100 training identities supplied calibration; held-out labels did not select scales, recipe, fallback policy or checkpoint. No detector training/QAT was started.","",
        "Validation: 36 sparse layer/frame checks, six deconvolution reference checks, 26 captured weighted kernels with executed native integer matrix instructions, 109 regression tests, four actual OpenPCDet/staged/ablation/isolated-NMS checks. Diagnostic wrappers are absent from production; casts, quantization, channel/row padding, layout conversions, dequantization and concatenation remain inside forward. Fixed weights are prepared once.","",
        "The provisional baseline's half-precision sparse BatchNorm was caught and superseded. The accepted pair restores original FP32 checkpoint normalization for both tiers; tests check runtime normalization inputs and exact checkpoint state. Initial profiler filter/auxiliary-only reports remain marked unaccepted in ignored cache.","",
        "Execution evidence is 11 previously registered paths plus this new candidate. Full Phase B still requires registration/contract review, all remaining 12 complete precision implementations, accumulator/normalization/fallback policy acceptance and A5. No E1-E4, latency, energy, autotuner or new publication figure is claimed. FP16 arithmetic/accumulator acceptance and tier-specific sparse padding/algorithm costs remain explicit contract work.","",
        "Artifacts: [frozen review](review.json), [full accuracy](../2026-10-05-second-matched-full-validation/accuracy.json), [native instructions](../2026-10-05-second-gemm-instruction-proof/proof.json), [stage checks](../2026-10-05-second-gemm-stages/stages.json). Regenerable weights/engines/tensors/profiler binaries stay local in ignored caches.",""]
    (args.output/"README.md").write_text("\n".join(lines))
    print(json.dumps({"status":summary["status"],"weighted_native":26,"Car_moderate":summary["Car_moderate_strict_3d_AP_R11_percent"],
                      "tests":109,"phase_b_ready":False}),flush=True)


if __name__=="__main__":
    main()
