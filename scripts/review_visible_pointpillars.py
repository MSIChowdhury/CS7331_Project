"""Freeze matched-family accuracy and exact operator evidence without opening Phase B."""
import argparse,csv,json,re
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.study_backends import verify_record
from scripts.summarize_visible_pointpillars import validate_coverage

def identity(path):
    return {"path":str(path),"sha256":sha256(path)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    evidence={};configs={};csv_rows=[];accumulators=Counter()
    matrix_path=Path("experiments/phase_a_setup/2026-10-07-int4-target-matrix/review.json")
    matrix,_=verify_record(matrix_path)
    executed=[r for r in matrix["probes"] if "executed_physical_operands" in r]
    if (matrix["compiled_routes"]!=16 or matrix["sm120_executed_routes"]!=10
        or matrix["native_int4_verified"] or len(executed)!=10
        or any(r["executed_physical_operands"]!=["S8/S8"] for r in executed)):
        raise ValueError("Bounded target matrix result changed")
    for row in matrix["probes"]:
        for artifact in row["artifacts"].values():
            if sha256(Path(artifact["path"]))!=artifact["sha256"]:
                raise ValueError("Target audit artifact changed")
    evidence["int4_target_matrix"]=identity(matrix_path)
    evidence["scope_decision_prepared_not_applied"]=identity(matrix_path.parent/"DECISION.md")
    audit_path=Path("experiments/phase_a_setup/2026-10-07-trt-visibility-audit/review.json")
    verify_record(audit_path);evidence["visibility_audit"]=identity(audit_path)
    for dataset,frames in (("kitti",3769),("nuscenes",6019)):
        setup_path=Path("experiments/phase_a_setup/2026-10-07-pp-"+dataset+"-visible-family"+
            ("-v2" if dataset=="nuscenes" else ""))/"setup.json"
        accuracy_path=Path("experiments/phase_a_setup/2026-10-07-pp-"+dataset+"-visible-accuracy/accuracy.json")
        setup,_=verify_record(setup_path);accuracy,_=verify_record(accuracy_path)
        for filename,digest in setup["linked_evidence_sha256"].items(): verify_record(filename,digest)
        if (accuracy["setup_sha256"]!=sha256(setup_path) or accuracy["frames"]!=frames
            or set(accuracy["tiers"])!={"fp16","bf16","fp8"}):
            raise ValueError("Complete matching three-tier native accuracy required")
        for entry in setup["blocks"]+([setup["downsample"]] if dataset=="nuscenes" else []):
            for engine in entry["engines"].values():
                for kind in ("engine","inspector","onnx"):
                    if sha256(Path(engine[kind+"_path"]))!=engine[kind+"_sha256"]:
                        raise ValueError("Frozen engine/graph/inspector changed")
                if engine["coverage"]["fallback_layers"]: raise ValueError("Weighted fallback found")
        source_csv=accuracy_path.parent/"results.csv"
        if sha256(source_csv)!=accuracy["results_sha256"]: raise ValueError("ResultRows changed")
        with source_csv.open(newline="") as f: csv_rows.extend(csv.DictReader(f))
        tiers={}
        for precision in ("fp16","bf16","fp8"):
            proof_path=Path("experiments/phase_a_setup/2026-10-07-visible-family-proof")/(dataset+"-"+precision)/"proof.json"
            proof,_=verify_record(proof_path)
            if (proof["setup_sha256"]!=sha256(setup_path) or proof["precision"]!=precision
                or proof["native_weighted_kernel_count"]!=19 or proof["weighted_fallbacks"]
                or proof["frame"]!=setup["calibration_ids"][0] or proof["warmup_calls"]!=10
                or any(k["executed_native_instruction_sites"]<=0 or k["native_instruction_execution_sum"]<=0
                    for k in proof["kernels"])):
                raise ValueError("Actual matching complete native arithmetic required")
            validate_coverage(proof["kernels"],setup,precision)
            accumulators.update(proof["matrix_accumulator_operator_counts"])
            checks=setup["pipeline_checks"][precision]
            if len(checks)!=2 or any(not c[key] for c in checks for key in
                ("actual_openpcdet_forward_equivalent","all_stage_ablations_equivalent",
                 "isolated_nms_equivalent","diagnostic_hooks_removed")):
                raise ValueError("Production/stage prerequisites incomplete")
            measured=accuracy["tiers"][precision]
            if measured["status"]!="passed" or measured["completed_inference_frames"]!=frames:
                raise ValueError("Partial native validation rejected")
            tiers[precision]={"full_accuracy":(
                {"Car_moderate_3d_AP_R11_percent":measured["ap_r11_3d_strict"]["Car"]["moderate"]}
                if dataset=="kitti" else {"mAP_percent":measured["map_metric"],"NDS_percent":measured["nds"]}),
                "individually_identified_weighted_operators":19,
                "accumulator_operator_counts":proof["matrix_accumulator_operator_counts"],
                "native_proof":identity(proof_path),
                "comparison_policy":setup["matched_baseline_policy"],
                "shape_tactic_generalization":"not established","measurement_contract_review":"pending"}
        configs["pointpillars_"+dataset]={"validation_frames":frames,"tiers":tiers,
            "normalization":setup["normalization"],"calibration_policy":setup["calibration_policy"]}
        evidence[dataset+"_setup"]=identity(setup_path);evidence[dataset+"_accuracy"]=identity(accuracy_path)
    test_path=Path("experiments/phase_a_setup/2026-10-07-visible-family-proof/full-tests.txt")
    match=re.search(r"(\d+) passed, (\d+) warnings in ([0-9.]+)s",test_path.read_text())
    if match is None or int(match[1])!=246: raise ValueError("Complete 246-test regression result required")
    evidence["regressions"]=identity(test_path)
    old_path=Path("experiments/phase_a_setup/2026-10-07-backend-progress-review/review.json")
    verify_record(old_path);evidence["preserved_historical_review"]=identity(old_path)
    merged=Path("results/csvs/phase_a_pointpillars_visible_family_accuracy.csv")
    if merged.exists(): raise FileExistsError(merged)
    with merged.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=csv_rows[0]);writer.writeheader();writer.writerows(csv_rows)
    evidence["full_native_accuracy_ResultRows"]=identity(merged)
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed",
        "kind":"matched_pointpillars_visible_operator_review","configurations":configs,
        "native_operator_precision_pairs":114,"matrix_accumulator_operator_counts":dict(accumulators),
        "int4_audit":{"compiled_routes":16,"executed_sm120_routes":10,"native_int4_verified":False,
            "executed_physical_operands":"S8/S8","scope_revision":"prepared, awaiting explicit decision"},
        "regression_tests":{"passed":int(match[1]),"warnings":int(match[2]),"elapsed_seconds":float(match[3])},
        "accuracy_ResultRows":len(csv_rows),"evidence":evidence,
        "implementation_sha256":{str(Path(__file__)):sha256(Path(__file__))},
        "execution_inventory_updated":False,"registered_execution_cells":12,
        "reviewed_measurement_contract_cells":0,"required_current_contract_cells":24,
        "phase_b_ready":False,"study_results":False,"observations_E1_E4":"not measured",
        "blockers":["INT4 tested native paths widen to S8/S8; explicit scope decision pending",
            "Twelve missing complete native precision cells remain unregistered in the current inventory",
            "New matched PointPillars families require dispatcher integration",
            "Captured shape/tactic and comparison policies require review",
            "All 24 current measurement contracts and explicit A5 remain required"]}
    args.output.mkdir(parents=True)
    (args.output/"review.json").write_text(json.dumps(record,indent=2)+"\n")
    lines=["# Matched PointPillars operator review — 2026-10-07","",
        "TensorRT operator identity is resolved for the new frozen FP16/BF16/FP8 families. Phase B remains gated.","",
        "| Dataset | Tier | Full frames | Native accuracy | Operators individually proved |",
        "|---|---|---:|---|---:|"]
    for name,config in configs.items():
        for tier,row in config["tiers"].items():
            a=row["full_accuracy"]
            value=(f"Car moderate strict 3D AP_R11 {a['Car_moderate_3d_AP_R11_percent']:.4f}%"
                if name.endswith("kitti") else f"mAP {a['mAP_percent']:.4f}%, NDS {a['NDS_percent']:.4f}%")
            lines.append(f"| {name} | {tier} | {config['validation_frames']:,} | {value} | 19 |")
    lines += ["","All 114 operator/tier pairs have executed PC-correlated instruction counters after ten real production warmups. Dense logical identities match individual TensorRT layer names, or exact Myelin operator NVTX names inside fused groups, against SHA256-pinned inspectors. No identities are assigned by launch order. The nuScenes singleton downsampling fallback is allowed only when the SHA256-pinned ONNX graph contains exactly one static-weight convolution and no other weighted/control-flow operators; ambiguous or multi-operator groups fail closed.",
        "","Both datasets have a fresh matched FP16 baseline: all tiers use builder level 1 and identical GEMM geometry/padding. The original checkpoint, frozen training-only FP8 graphs/scales and FP32 encoder/head and explicit deblock normalization remain fixed. All deployment packing, casts, layouts, scaling and bias remain inside forward. Actual detector and stage/ablation checks passed on two training frames per tier. These setup checks and full native accuracy are not latency/energy or Observations E1–E4.",
        "","FP16 uses FP16 matrix accumulation in 33 dense operators and FP32 in five deconvolution GEMMs across the two datasets. All 76 BF16/FP8 operators use FP32 matrix accumulation. This evidence covers one frozen training frame per dataset/tier; shape/tactic generalization and formal policy review remain pending.",
        "","The bounded INT4 matrix compiled 16 routes and executed ten on SM120. All ten execute S8/S8, including both legal PTX shapes, sm_120/sm_120a, O0/O2/O3 and portable compute_80 driver JIT. Static older-target controls are not executions on those GPUs. This rejects the tested routes as native INT4, without claiming every future toolchain is unsupported.",
        "","The concrete scope options are in [DECISION.md](../2026-10-07-int4-target-matrix/DECISION.md). Neither has been applied. The current 24-cell gate, original inventory and historical source hashes are preserved. Twelve missing paths, PointPillars dispatcher integration, all measurement contracts and explicit A5 acceptance remain required.",
        "",f"Regression verification: {match[1]} passed; {match[2]} warnings. Saved {len(csv_rows)} native accuracy ResultRows to results/csvs/phase_a_pointpillars_visible_family_accuracy.csv. No new study figure is added for this prerequisite review.",""]
    (args.output/"README.md").write_text("\n".join(lines))
    print(json.dumps({"status":"passed","operator_precision_pairs":114,"tests":int(match[1]),"phase_b_ready":False}))

if __name__=="__main__": main()
