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
        setup_path=Path("experiments/phase_a_setup/2026-10-05-pp-"+dataset+"-gemm-int8/setup.json")
        accuracy_path=Path("experiments/phase_a_setup/2026-10-05-pp-"+dataset+"-gemm-accuracy/accuracy.json")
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
            proof_path=Path("experiments/phase_a_setup/2026-10-05-pp-gemm-instructions")/(dataset+"_"+precision)/"proof.json"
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
            "Large INT8 accuracy losses are retained; no validation-based recipe selection or retraining",
            "No latency, energy, E1-E4 or Phase C result"])
    merged=Path("results/csvs/phase_a_matched_pointpillars_gemm_accuracy.csv")
    if merged.exists(): raise FileExistsError(merged)
    rows=[];fields=None
    for dataset,count in (("kitti",36),("nuscenes",4)):
        path=Path("experiments/phase_a_setup/2026-10-05-pp-"+dataset+"-gemm-accuracy/results.csv")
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
    lines=[
        "# Matched PointPillars INT8 backend review","",
        "Both frozen candidates execute the requested arithmetic at all 19 weighted backbone operators, with zero weighted FP16 fallback in INT8. Numerical, production/stage, instruction and full native accuracy prerequisites pass. Accuracy preservation remains poor; this review does not accept a Phase B measurement contract. Under PRECISION_CONTRACT.md, poor accuracy does not invalidate the native implementation or authorize validation-based recipe tuning.","",
        "| Dataset / native metric (%) | Matched FP16 | Native INT8 | Delta (pp) |",
        "|---|---:|---:|---:|",
        f"| KITTI Car moderate strict 3D AP_R11 | {k['fp16']['full_native_accuracy']['Car_moderate_R11']:.4f} | {k['int8']['full_native_accuracy']['Car_moderate_R11']:.4f} | {k['int8']['full_native_accuracy']['Car_moderate_R11']-k['fp16']['full_native_accuracy']['Car_moderate_R11']:+.4f} |",
        f"| nuScenes center-distance mAP | {n['fp16']['full_native_accuracy']['mAP']:.4f} | {n['int8']['full_native_accuracy']['mAP']:.4f} | {n['int8']['full_native_accuracy']['mAP']-n['fp16']['full_native_accuracy']['mAP']:+.4f} |",
        f"| nuScenes NDS | {n['fp16']['full_native_accuracy']['NDS']:.4f} | {n['int8']['full_native_accuracy']['NDS']:.4f} | {n['int8']['full_native_accuracy']['NDS']-n['fp16']['full_native_accuracy']['NDS']:+.4f} |","",
        "KITTI evaluates all 3,769 official validation frames and retains all nine strict 3D class/difficulty results for R11 and R40. nuScenes evaluates all 6,019 validation keyframes, ten sweeps each, with complete native per-class AP/error summaries. The protocols differ and accuracy values are not compared across datasets.","",
        "Each dataset uses exactly the original 100 frozen training calibration identities, disjoint from validation. Original producer tensor hashes are rechecked; three training frames independently reproduce those inputs exactly. Each later block is calibrated on the deployed INT8 upstream outputs, with all resulting tensor hashes retained. Convolution calibration uses the existing fixed entropy recipe; deconvolutions use signed symmetric W8A8 with training input absmax/127 and per-matrix-column weight absmax/127. No validation-based recipe selection or retraining occurred.","",
        "The established non-overlapping GEMM lowering is reused for the existing ConvTranspose2d layers; detector topology is preserved. KITTI has 16 ordinary convolutions plus three GEMM deconvolutions. nuScenes has 16 block convolutions, one separately compiled downsampling convolution and two GEMM deconvolutions. Both compared tiers use the same partitions, branch topology and normalization policy. Changing block partitioning and deployed-path calibration means differences from historical mixed-precision results are not a deconvolution-only causal comparison.","",
        "| Captured candidate | Weighted operators | Observed accumulators / integer execution |",
        "|---|---:|---|",
        "| KITTI FP16 | 19 | 16 FP16 convolution accumulators; three FP32 GEMM accumulators |",
        "| KITTI INT8 | 19 | All INT32; 18 Tensor Core MMA operators and one signed SIMT dot-product operator |",
        "| nuScenes FP16 | 19 | 17 FP16 convolution accumulators; two FP32 GEMM accumulators |",
        "| nuScenes INT8 | 19 | All INT32; 19 Tensor Core MMA operators |","",
        "PC-correlated Nsight counters prove executed arithmetic on one real frozen training frame after ten warmups for each candidate. KITTI deblocks.0.0 uses IDP.4A.S8.S8; the initial MMA-only reader rejected it. The final narrow reader accepts this executed signed INT8 dot-product instruction and rejects unsigned, mixed-sign, unknown and static-only variants. Production arithmetic was unchanged. NVIDIA documents [integer dot-product instructions](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-binary-utilities/index.html#instruction-set-reference) and [dp4a signed-byte operands with 32-bit accumulation](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#integer-arithmetic-instructions-dp4a). No all-Tensor-Core claim is made for KITTI INT8.","",
        "FP32 VFE/head and explicit GEMM deblock BatchNorm preserve the pinned checkpoint. Inference BatchNorm in TRT convolutions is folded in both tiers. Casts, padding, layouts, quantization/dequantization, scales, bias, concatenation, stream coordination and normalization remain inside production forward for future timing. Independent quantized-reference checks pass on 15 real training branch/frame pairs. Actual OpenPCDet forward, all cached-stage ablations and isolated NMS agree on two training frames per dataset/tier; diagnostics are removed.","",
        f"All {record['regression_tests']['passed']} regression tests passed in Docker/GPU. Complete 19-entry per-operator accumulator records pass the existing version-2 metadata validator; acceptance and shape/tactic policy review remain pending.","",
        "Artifacts: [review](review.json), [merged accuracy ResultRows](../../../results/csvs/phase_a_matched_pointpillars_gemm_accuracy.csv), [regression output](../2026-10-05-pp-gemm-instructions/full-tests.txt), [instruction captures](../2026-10-05-pp-gemm-instructions/run.json), [KITTI full native accuracy](../2026-10-05-pp-kitti-gemm-accuracy/accuracy.json), [nuScenes full native accuracy](../2026-10-05-pp-nuscenes-gemm-accuracy/accuracy.json). Raw datasets, weights, calibration arrays, engines and profiler binaries remain local/ignored.","",
        "Phase B remains gated. The current twelve-path registry is preserved; these candidate families are not integrated into the study dispatcher yet. PointPillars BF16/FP8 deblock fallbacks, twelve unavailable precision cells, formal acceptance of all 24 contracts and A5 remain. The next engineering diagnostic should use frozen training frames to locate quantization drift; held-out AP must not select the remedy. No latency/energy, E1-E4 or replay result is claimed.","",
        "Reproduce with the pinned bmq:sparse-int8 image and repository mounted at /workspace. Use a fresh output directory for each command:","",
        "    python -m scripts.prepare_pointpillars_gemm_backend --dataset kitti --output NEW_KITTI_SETUP",
        "    python -m scripts.prepare_pointpillars_gemm_backend --dataset nuscenes --output NEW_NUSCENES_SETUP",
        "    python -m scripts.evaluate_pointpillars_gemm_backend --setup NEW_SETUP/setup.json --output NEW_ACCURACY",
        "    ncu --profile-from-start off --nvtx --nvtx-include 'regex:bmq_pointpillars_.*/' \\",
        "      --kernel-name-base function --kernel-name 'regex:(conv_kernel|gemm|xmma|Kernel2)' \\",
        "      --section InstructionStats --target-processes all -o NEW_PROOF/cache/native_TIER \\",
        "      python -m scripts.capture_pointpillars_gemm_backend --setup NEW_SETUP/setup.json --precision TIER --output NEW_PROOF/capture",
        "    python -m scripts.summarize_pointpillars_gemm_instructions --root NEW_PROOF --setup NEW_SETUP/setup.json",
        "    LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so python -m pytest -q tests","",
        "Nsight access requires SYS_ADMIN and seccomp=unconfined. The review assembler uses the canonical dataset snapshots shown above and refuses to overwrite its output or the merged ResultRow CSV.",""]
    (args.output/"README.md").write_text("\n".join(lines))

    print(json.dumps({"status":"passed","configs":{k:{p:v["full_native_accuracy"] for p,v in c["tiers"].items()} for k,c in record["configs"].items()}}),flush=True)


if __name__=="__main__":
    main()
