"""Freeze one output-reconstruction-calibrated PointPillars INT8 candidate without held-out feedback."""
import argparse,copy,hashlib,json,statistics,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from src.data.kitti_manifest import sha256
from src.pipeline.pointpillars_gemm_backend import pointpillars_gemm_from_setup
from src.pipeline.quantization_diagnostics import feature_metrics,reference_trace
from src.pipeline.stage_harness import StageHarness,validate_predictions
from src.pipeline.nonoverlap_deconv import NonOverlapDeconv
from src.pipeline.output_calibration import calibrated_ranges,build_fixed_range_engine,SOURCE,OVERRIDE_SOURCE
from scripts.diagnose_int8_calibration import diagnostic_ids


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("kitti","nuscenes"),required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True);started=time.monotonic()
    def bounded():
        if time.monotonic()-started>3.8*3600: raise TimeoutError("Stopped before four hours")
    base_path=Path("experiments/phase_a_setup/2026-10-05-pp-"+args.dataset+"-gemm-int8/setup.json")
    base=json.loads(base_path.read_text())
    fp16=pointpillars_gemm_from_setup(base_path,"fp16");old=pointpillars_gemm_from_setup(base_path,"int8")
    from src.pipeline.pointpillars import PointPillarsPilot
    from src.pipeline.nuscenes import PointPillarsNuScenes
    from src.pipeline.configurations import CONFIGURATIONS
    spec=next(s for s in CONFIGURATIONS if s["id"]=="pointpillars_"+args.dataset)
    original=(PointPillarsPilot(Path("data/kitti").resolve(),(Path("weights")/spec["checkpoint"]).resolve())
              if args.dataset=="kitti" else PointPillarsNuScenes(Path(base["manifest_path"]),"fp32"))
    for wrapper in (fp16,old,original):
        for hook in getattr(wrapper,"validation_hooks",()): hook.remove()
        wrapper.validation_hooks=[]
    manifest=json.loads(Path(base["manifest_path"]).read_text());ids=base["calibration_ids"]
    diagnostic_ids_=diagnostic_ids(manifest)
    torch.set_num_threads(1);torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    setup=copy.deepcopy(base)
    setup.update(status="running",timestamp_utc=datetime.now(timezone.utc).isoformat(),
        correction="Training-only activation range output reconstruction; fixed signed W8A8; entropy range remains a candidate",
        correction_claim="Can training-only convolution-output range selection reduce final feature drift while all 19 weighted operators remain native INT8?",
        correction_sources=[SOURCE,OVERRIDE_SOURCE],held_out_feedback_used=False,recipe_selected_before_validation=True,
        parent_setup_sha256=sha256(base_path),pipeline_checks={},deconv_checks=[],blocks=[],linked_evidence_sha256={str(base_path):sha256(base_path)},
        implementation_sha256={**base["implementation_sha256"],
            "src/pipeline/mse_calibration.py":sha256(Path("src/pipeline/mse_calibration.py")),
            "src/pipeline/output_calibration.py":sha256(Path("src/pipeline/output_calibration.py")),
            "scripts/prepare_pointpillars_output_candidate.py":sha256(Path(__file__))})
    def save(): (args.output/"setup.json").write_text(json.dumps(setup,indent=2,allow_nan=False)+"\n")
    save()
    paths=[Path(name) for name in base["blocks"][0]["calibration_input_sha256"]]
    if len(paths)!=100 or any(sha256(path)!=base["blocks"][0]["calibration_input_sha256"][str(path)] for path in paths):
        raise ValueError("Original 100-frame producer inputs changed")
    with torch.inference_mode():
        for frame,path in zip(ids[:3],paths[:3]):
            raw=original.load_frame(frame) if args.dataset=="kitti" else original.load_calibration_frame(frame)
            fresh=original.pfn(original.pillarize(raw))["spatial_features"].float()
            torch.testing.assert_close(fresh,torch.from_numpy(np.load(path)).cuda(),rtol=0,atol=0)
    output_paths=[];deconv_scales=[]
    for component in ("block_0","block_1","block_2")+(("downsample",) if args.dataset=="nuscenes" else ()):
        bounded();idx=int(component[-1]) if component.startswith("block_") else None
        entry=copy.deepcopy(base["blocks"][idx] if idx is not None else base["downsample"])
        prior_dir="block0" if component=="block_0" else component
        prior_path=Path("experiments/phase_a_setup/2026-10-07-pp-"+args.dataset+"-"+prior_dir+"-quantization/diagnosis.json")
        prior=json.loads(prior_path.read_text())
        if prior["status"]!="passed": raise ValueError("Passed scale reconstruction required")
        setup["linked_evidence_sha256"][str(prior_path)]=sha256(prior_path)
        onnx_path=Path(entry["engines"]["int8"]["engine_path"]).parents[2]/"cache"/"block.onnx"
        if sha256(onnx_path)!=entry["onnx_sha256"]: raise ValueError("Frozen graph changed")
        if idx is None: paths=output_paths[0]
        directory=args.output/component;directory.mkdir();cache=directory/"cache";cache.mkdir()
        print(args.dataset,component,"searching training convolution-output ranges",flush=True)
        overrides,selection=calibrated_ranges(onnx_path,paths,prior["entropy_scales"],cache,bounded)
        selection_path=directory/"selection.json"
        selection_path.write_text(json.dumps({"status":"frozen","dataset":args.dataset,"component":component,
            "calibration_ids":ids,"held_out_feedback_used":False,
            "objective":"Mean normalized convolution-output MSE; fixed twelve-point grid; entropy wins ties",
            "source":SOURCE,"overrides":overrides,"layers":selection},indent=2,allow_nan=False)+"\n")
        setup["linked_evidence_sha256"][str(selection_path)]=sha256(selection_path)
        engine,details,path,coverage=build_fixed_range_engine(onnx_path,prior_path.parent/"cache"/"calibration.cache",
            overrides,cache,(4,6,6)[idx] if idx is not None else 1)
        inspector=directory/"layers.json";inspector.write_text(json.dumps(details,indent=2)+"\n")
        entry["engines"]["int8"]={"engine_path":str(path),"engine_sha256":sha256(path),
            "inspector_path":str(inspector),"inspector_sha256":sha256(inspector),"coverage":coverage}
        entry["calibration_input_sha256"]={str(path):sha256(path) for path in paths}
        entry["mse_selection_path"]=str(selection_path);entry["mse_selection_sha256"]=sha256(selection_path)
        from scripts.diagnose_pointpillars_block_quantization import folded_layers,trace
        layers=folded_layers(onnx_path,{**prior["entropy_scales"],**overrides});numerical=[]
        with torch.inference_mode():
            for path in paths[:3]:
                value=torch.from_numpy(np.load(path)).cuda().float()
                actual=engine(value).clone();expected=trace(value,layers)[-1]
                error=feature_metrics(actual,expected)["relative_l2"]
                if error>0.01: raise ValueError("Native correction disagrees with quantizer model: "+str(error))
                numerical.append(error)
        entry["mean_relative_l2_vs_quantized_reference"]=statistics.mean(numerical)
        if idx is not None:
            next_paths=[];maximum=0.
            with torch.inference_mode():
                for frame,input_path in zip(ids,paths):
                    bounded();output=engine(torch.from_numpy(np.load(input_path)).cuda())
                    if not torch.isfinite(output).all(): raise ValueError("Nonfinite deployed calibration output")
                    maximum=max(maximum,float(output.abs().max()))
                    output_path=cache/("output_"+frame+".npy")
                    np.save(output_path,output.cpu().numpy());next_paths.append(output_path)
            entry["int8_training_output_sha256"]={str(path):sha256(path) for path in next_paths}
            setup["blocks"].append(entry);output_paths.append(next_paths)
            deconv_scales.append(max(maximum/127,1e-8));paths=next_paths
        else: setup["downsample"]=entry
        save();del engine
    setup["deconv_input_scales"]=deconv_scales
    with torch.inference_mode():
        for i,branch in enumerate(original.model.backbone_2d.deblocks):
            if not isinstance(branch[0],torch.nn.ConvTranspose2d): continue
            adapter=NonOverlapDeconv(branch[0],"int8",deconv_scales[i],"deblocks."+str(i)+".0")
            for frame,path in zip(ids[:3],output_paths[i][:3]):
                value=torch.from_numpy(np.load(path)).cuda()
                torch.testing.assert_close(adapter(value),adapter.quantized_reference(value),rtol=1e-5,atol=1e-4)
                setup["deconv_checks"].append({"branch":i,"frame":frame,"status":"passed",
                    "input_and_weight_dtype":"INT8","accumulator_dtype":"INT32"})
    setup["status"]="passed";save()
    new=pointpillars_gemm_from_setup(args.output/"setup.json","int8");comparisons=[]
    drift=json.loads(Path("experiments/phase_a_setup/2026-10-06-pp-"+args.dataset+"-int8-drift/diagnosis.json").read_text())
    encoded={r["frame"]:r["encoded_input_sha256"] for r in drift["frames"]}
    with torch.inference_mode():
        for frame in diagnostic_ids_:
            bounded();raw=original.load_frame(frame) if args.dataset=="kitti" else original.load_training_frame(frame)
            batch=original.pfn(original.pillarize(raw));value=batch["spatial_features"].float()
            if any(key.startswith("gt_") for key in batch): raise ValueError("Labels entered training diagnosis")
            input_hash=hashlib.sha256(value.contiguous().cpu().numpy().tobytes()).hexdigest()
            if input_hash!=encoded[frame]: raise ValueError("Frozen diagnostic encoded identity changed")
            reference=reference_trace(original.model.backbone_2d,value)["output"]
            row={"frame":frame,"encoded_input_sha256":input_hash,"metrics":{}}
            for name,wrapper in (("matched_fp16",fp16),("original_entropy_int8",old),("output_int8",new)):
                result=wrapper.model.backbone_2d({"spatial_features":value})["spatial_features_2d"]
                row["metrics"][name]=feature_metrics(result,reference)
            comparisons.append(row)
    for tier in ("fp16","int8"):
        deployed=pointpillars_gemm_from_setup(args.output/"setup.json",tier)
        harness=StageHarness(deployed,"pointpillars","TRT-blocks/GEMM-deblocks");setup["pipeline_checks"][tier]=[]
        for frame in ids[:2]:
            bounded();raw=deployed.load_frame(frame) if args.dataset=="kitti" else deployed.load_calibration_frame(frame)
            cached,_,n=harness.check_frame(raw);native,_=deployed.model(deployed.pillarize(raw))
            for left,right in zip(native,cached["head_nms"]):
                for key in ("pred_labels","pred_boxes","pred_scores"):
                    torch.testing.assert_close(left[key],right[key],rtol=0 if key=="pred_labels" else 1e-5,atol=0 if key=="pred_labels" else 1e-6)
            harness.remove_diagnostics();validate_predictions(native,len(deployed.config.CLASS_NAMES),9 if args.dataset=="nuscenes" else 7)
            setup["pipeline_checks"][tier].append({"frame":frame,"status":"passed","actual_openpcdet_forward_equivalent":True,
                "all_stage_ablations_equivalent":True,"isolated_nms_equivalent":True,
                "diagnostic_hooks_removed":not deployed.validation_hooks,"detections":n,"numerical_check":harness.validation})
        del deployed,harness
    summary={name:{"mean":statistics.mean(r["metrics"][name]["relative_l2"] for r in comparisons),
        "std":statistics.pstdev(r["metrics"][name]["relative_l2"] for r in comparisons)} for name in comparisons[0]["metrics"]}
    support=summary["output_int8"]["mean"]<summary["original_entropy_int8"]["mean"]
    train={"status":"passed","dataset":args.dataset,"pipeline":"pointpillars","diagnostic_ids":diagnostic_ids_,
        "frame_role":"Frozen training diagnostic; disjoint from calibration and held-out",
        "held_out_feedback_used":False,"criterion_predeclared":"Output-reconstruction final feature mean L2 lower than entropy",
        "training_support":support,"summary":summary,"frames":comparisons}
    (args.output/"training_comparison.json").write_text(json.dumps(train,indent=2,allow_nan=False)+"\n")
    setup.update(training_support=support,training_comparison_sha256=sha256(args.output/"training_comparison.json"),
        elapsed_seconds=time.monotonic()-started,finished_utc=datetime.now(timezone.utc).isoformat())
    save();print(json.dumps({"dataset":args.dataset,"status":"passed","training_support":support,"summary":summary}),flush=True)
    return 0 if support else 2


if __name__=="__main__":
    raise SystemExit(main())
