"""Assemble the measured Phase A backend progress without promoting incomplete contracts."""
import argparse,csv,json,re,statistics
from datetime import datetime,timezone
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.precision_contract import checked_json
from src.pipeline.study_backends import verify_record


def identity(path):
    return {"path":str(path),"sha256":sha256(path)}


def verify_engines(setup):
    for entry in setup["blocks"]+([setup["downsample"]] if "downsample" in setup else []):
        for engine in entry["engines"].values():
            for kind in ("engine","inspector"):
                if sha256(Path(engine[kind+"_path"]))!=engine[kind+"_sha256"]:
                    raise ValueError("Frozen engine/inspector changed")
            if engine["coverage"]["fallback_layers"]: raise ValueError("Weighted fallback found")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    evidence={};corrections={};feature_rows=[]
    for method in ("mse","output"):
        root=Path("experiments/phase_a_setup/2026-10-07-pp-kitti-"+method+"-int8")
        setup_path=root/"setup.json";setup,_=verify_record(setup_path);verify_engines(setup)
        for filename,digest in setup["linked_evidence_sha256"].items():
            if sha256(Path(filename))!=digest: raise ValueError("Correction evidence changed")
        train_path=root/"training_comparison.json";train=json.loads(train_path.read_text())
        if (sha256(train_path)!=setup["training_comparison_sha256"] or train["status"]!="passed"
            or train["held_out_feedback_used"] or setup["held_out_feedback_used"]):
            raise ValueError("Frozen training-only correction comparison required")
        manifest=json.loads(Path(setup["manifest_path"]).read_text())
        ids=train["diagnostic_ids"]
        heldout=set().union(*(set(manifest["roles"].get(r,[])) for r in ("full_validation","controller_validation","controller_test")))
        if (len(ids)!=32 or len(set(ids))!=32 or not set(ids)<=set(manifest["roles"]["controller_train"])
            or set(ids)&(heldout|set(setup["calibration_ids"])) or [r["frame"] for r in train["frames"]]!=ids):
            raise ValueError("Frozen disjoint diagnostic role changed")
        accepted=train["summary"][method+"_int8"]["mean"]<train["summary"]["original_entropy_int8"]["mean"]
        if accepted!=train["training_support"] or accepted!=setup["training_support"]: raise ValueError("Correction decision inconsistent")
        for row in train["frames"]:
            for policy,values in row["metrics"].items():
                if not values["finite"]: raise ValueError("Nonfinite training comparison")
                feature_rows.append({"pipeline":"pointpillars","dataset":"kitti","correction":method,
                    "frame":row["frame"],"role":"frozen_training_diagnostic","policy":policy,
                    "relative_l2":values["relative_l2"],"cosine":values["cosine"],"norm_ratio":values["norm_ratio"],
                    "encoded_input_sha256":row["encoded_input_sha256"],"held_out_feedback_used":False})
        evidence["correction_"+method+"_setup"]=identity(setup_path)
        evidence["correction_"+method+"_training"]=identity(train_path)
        corrections[method]={"training_support":accepted,"decision":"retain" if accepted else "reject before held-out AP",
            "summary":train["summary"],"native_weighted_operators_inspected":19,"held_out_accuracy_evaluated":False,
            "source":setup["correction_sources"][0]}
    csv_path=Path("results/csvs/phase_a_pointpillars_calibration_candidates.csv")
    if csv_path.exists(): raise FileExistsError(csv_path)
    with csv_path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=feature_rows[0]);writer.writeheader();writer.writerows(feature_rows)
    evidence["correction_feature_rows"]=identity(csv_path)
    prerequisite_path=Path("experiments/phase_a_setup/2026-10-07-pp-native-float-deconv-proof/proof.json")
    prerequisite,_=verify_record(prerequisite_path);evidence["deconvolution_prerequisites"]=identity(prerequisite_path)
    if prerequisite["operator_precision_pairs"]!=15: raise ValueError("Complete floating deconv arithmetic prerequisite required")
    int4_path=Path("experiments/phase_a_setup/2026-10-07-native-int4-probe/review.json")
    int4,_=verify_record(int4_path);evidence["int4_probe"]=identity(int4_path)
    configs={};accuracy_rows=[]
    for dataset in ("kitti","nuscenes"):
        setup_path=Path("experiments/phase_a_setup/2026-10-07-pp-"+dataset+"-float-backend/setup.json")
        accuracy_path=Path("experiments/phase_a_setup/2026-10-07-pp-"+dataset+"-float-accuracy/accuracy.json")
        setup,_=verify_record(setup_path);verify_engines(setup);accuracy,_=verify_record(accuracy_path)
        if accuracy["setup_sha256"]!=sha256(setup_path) or accuracy["frames"]!=(3769 if dataset=="kitti" else 6019):
            raise ValueError("Complete matching native accuracy required")
        source_csv=accuracy_path.parent/"results.csv"
        if sha256(source_csv)!=accuracy["results_sha256"]: raise ValueError("Accuracy ResultRows changed")
        with source_csv.open(newline="") as f: accuracy_rows.extend(csv.DictReader(f))
        evidence[dataset+"_setup"]=identity(setup_path);evidence[dataset+"_accuracy"]=identity(accuracy_path)
        tiers={}
        for precision in ("bf16","fp8"):
            proof_path=Path("experiments/phase_a_setup/2026-10-07-pp-float-instructions")/(dataset+"-"+precision)/"block_proof.json"
            proof,_=verify_record(proof_path);evidence[dataset+"_"+precision+"_block_proof"]=identity(proof_path)
            if proof["setup_sha256"]!=sha256(setup_path) or proof["weighted_kernel_count"]!=19 or proof["precision"]!=precision:
                raise ValueError("Matching complete scoped weighted kernel proof required")
            checks=setup["pipeline_checks"][precision]
            if len(checks)!=2 or any(not c[key] for c in checks for key in
                ("actual_openpcdet_forward_equivalent","all_stage_ablations_equivalent","isolated_nms_equivalent","diagnostic_hooks_removed")):
                raise ValueError("Complete actual production and stage prerequisites required")
            measured=accuracy["tiers"][precision]
            if measured["status"]!="passed" or measured["completed_inference_frames"]!=accuracy["frames"]:
                raise ValueError("Partial validation cannot become final accuracy")
            tiers[precision]={"inspected_weighted_operator_count":19,"executed_requested_precision_weighted_kernels":19,
                "individually_identified_weighted_operators":proof["individually_identified_weighted_operators"],
                "full_accuracy":({"Car_moderate_3d_AP_R11_percent":measured["ap_r11_3d_strict"]["Car"]["moderate"]}
                    if dataset=="kitti" else {"mAP_percent":measured["map_metric"],"NDS_percent":measured["nds"]}),
                "actual_openpcdet_forward_and_stage_checks":"passed","measurement_contract_review":"pending"}
        configs["pointpillars_"+dataset]={"validation_frames":accuracy["frames"],"tiers":tiers}
    merged=Path("results/csvs/phase_a_pointpillars_native_float_accuracy.csv")
    if merged.exists(): raise FileExistsError(merged)
    with merged.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=accuracy_rows[0]);writer.writeheader();writer.writerows(accuracy_rows)
    evidence["native_accuracy_ResultRows"]=identity(merged)
    test_path=Path("experiments/phase_a_setup/2026-10-07-pp-float-instructions/full-tests.txt")
    match=re.search(r"(\d+) passed, (\d+) warnings in ([0-9.]+)s",test_path.read_text())
    if match is None or int(match[1])!=227: raise ValueError("Complete 227-test regression result required")
    evidence["regressions"]=identity(test_path)
    inventory_path=Path("experiments/phase_a_setup/2026-10-05-second-registered-family/inventory.json")
    _,inventory_identity=checked_json(inventory_path);evidence["unchanged_execution_inventory"]=inventory_identity
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed","kind":"phase_a_backend_progress_review",
        "corrections":corrections,"native_pointpillars_candidates":configs,
        "native_deconvolution_operator_precision_pairs":15,"native_int4_status":int4["native_int4_status"],
        "regression_tests":{"passed":int(match[1]),"warnings":int(match[2]),"elapsed_seconds":float(match[3])},
        "calibration_feature_rows":len(feature_rows),"accuracy_ResultRows":len(accuracy_rows),
        "evidence":evidence,"implementation_sha256":{str(Path(__file__)):sha256(Path(__file__))},
        "phase_b_ready":False,"study_results":False,"observations_E1_E4":"not measured",
        "execution_inventory_updated":False,"registered_execution_cells":12,"reviewed_measurement_contract_cells":0,
        "blockers":["Twelve previously missing complete native precision cells remain unregistered",
            "Current signed-INT4 PTX forms widen to S8/S8; cannot count as native W4A4",
            "BF16/FP8 TensorRT foreign-node fusion hides individual internal convolution identities",
            "New PointPillars families still require dispatcher integration and reviewed comparison/tactic contracts",
            "All 24 measurement contracts and explicit A5 review remain required"]}
    (args.output/"review.json").write_text(json.dumps(record,indent=2)+"\n")
    lines=["# Phase A backend progress — 2026-10-07","",
        "Executed the next prerequisite work; Phase B remains gated.","",
        "Training-only KITTI calibration corrections (32 fixed diagnostic frames, disjoint from 100 calibration identities and held-out):","",
        "| Recipe | Mean final feature relative L2 | Decision |","|---|---:|---|",
        "| Original entropy INT8 | 0.626185 | Existing frozen comparison |",
        "| Histogram MSE range | 0.788987 | Reject before held-out AP |",
        "| Activation-only output reconstruction | 0.636901 | Reject before held-out AP |","",
        "The second correction is a narrow activation-only variant inspired by EasyQuant, using normalized squared output error; it is not a reproduction of its alternating weight/activation scale optimization or cosine objective. The histogram correction applies NVIDIA's established MSE range selection. Original weights, W8A8 semantics, frozen training identities and native coverage are retained. Neither proposal passed its predeclared training criterion; no held-out accuracy selected either recipe.","",
        "Complete PointPillars BF16/FP8 candidates retain the original detector topology and checkpoint, FP32 encoder/head and explicit deblock BN. Three TRT blocks plus native floating GEMM deblocks are used; nuScenes' downsampling convolution is separate. All required conversions, layout changes, scaling, padding, GEMM and concatenation stay inside forward. Actual OpenPCDet forward, cached-stage ablations and isolated NMS pass on two frozen training frames per candidate.","",
        "| Configuration | Precision | Full validation frames | Native accuracy |","|---|---|---:|---|"]
    for config,item in configs.items():
        for precision,tier in item["tiers"].items():
            metric=tier["full_accuracy"]
            text=(f"Car moderate 3D AP_R11 {metric['Car_moderate_3d_AP_R11_percent']:.4f}%"
                if "Car_moderate_3d_AP_R11_percent" in metric else f"mAP {metric['mAP_percent']:.4f}%, NDS {metric['NDS_percent']:.4f}%")
            lines.append(f"| {config} | {precision} | {item['validation_frames']} | {text} |")
    lines += ["","The matched KITTI FP16 baseline was 77.3253% Car moderate AP_R11. These are setup accuracy results, not speedup or Observation E1–E4. No held-out labels/AP chose a checkpoint, calibration or fallback policy.","",
        "Nsight proves 19 requested-precision weighted kernels at the expected block/deblock boundaries in each of four candidate captures, after ten warmups. TensorRT foreign nodes hide individual internal convolution names: only the three KITTI or two nuScenes deconvolutions have individually verified identities. The strict per-operator reader rejects these captures as full contracts. Block-level evidence is explicitly retained at its actual level; no identities are invented from kernel launch order.","",
        "The operator prerequisite separately proves all 15 BF16/FP8/FP4 combinations of five original transposed convolutions, with FP32 accumulation and 45 numerical frame comparisons. Numerical relative L2 versus restored-operand FP32 is 0.001604–0.001714. FP4 remains an operator prerequisite, not a complete PointPillars FP4 backbone.","",
        "Both legal signed-INT4 PTX forms (m8n8k32 and m16n8k64) compute the known positive/negative patterns correctly on SM120. Executed physical instructions are IMMA with S8/S8 operands, not S4/S4. This rules out these two implementations as native INT4 evidence; it does not prove that all possible compiler/toolchain/hardware paths lack native INT4. The four INT4 cells remain unsupported under the current contract.","",
        "All 227 Docker/GPU regressions pass (26 retained warnings). Registry remains 12/24; reviewed contracts remain 0/24. Preserve the strict native-tier requirements while resolving INT4 and fused-operator identity, completing the remaining paths and family integration, then reviewing all contracts and A5. No Phase B or replay run was started.","",
        "Artifacts: [review](review.json), [native accuracy ResultRows](../../../results/csvs/phase_a_pointpillars_native_float_accuracy.csv), [calibration feature comparisons](../../../results/csvs/phase_a_pointpillars_calibration_candidates.csv), [INT4 instruction audit](../2026-10-07-native-int4-probe/review.json), [deconvolution instruction proof](../2026-10-07-pp-native-float-deconv-proof/proof.json). Raw arrays, datasets, weights, engines and profiler binaries remain local/ignored.",""]
    (args.output/"README.md").write_text("\n".join(lines))
    print(json.dumps({"status":"passed","native_candidates":4,"rejected_training_corrections":2,
        "regressions":227,"phase_b_ready":False}),flush=True)


if __name__=="__main__": main()
