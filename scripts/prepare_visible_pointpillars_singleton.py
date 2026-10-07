"""Rebuild a matched FP16/BF16/FP8 family with individual TRT convolution scopes."""
import argparse,copy,json,shutil,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.pointpillars_gemm_backend import pointpillars_gemm_from_setup
from src.pipeline.visible_pointpillars_backend import visible_pointpillars_from_setup,VisibleFloatDeconv
from src.pipeline.visible_trt import compile_engine
from src.pipeline.tensorrt_backbone import TensorRTBackbone
from src.pipeline.stage_harness import StageHarness,validate_predictions
from src.pipeline.study_backends import verify_record
from scripts.check_backbone_precision import convolution_coverage


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dataset",choices=("kitti","nuscenes"),required=True)
    p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True);started=time.monotonic()
    prior_path=Path("experiments/phase_a_setup/2026-10-07-pp-"+args.dataset+"-float-backend/setup.json")
    base_path=Path("experiments/phase_a_setup/2026-10-05-pp-"+args.dataset+"-gemm-int8/setup.json")
    prior,_=verify_record(prior_path);base,_=verify_record(base_path)
    checked=pointpillars_gemm_from_setup(base_path,"fp16");del checked
    record={k:copy.deepcopy(prior[k]) for k in ("pipeline","dataset","manifest_path","manifest_sha256","calibration_ids",
        "checkpoint_sha256","config_sha256","dataset_config_sha256","openpcdet_commit","normalization")}
    record.update(timestamp_utc=datetime.now(timezone.utc).isoformat(),status="running",
        kind="pointpillars_visible_float_candidate",precisions=["fp16","bf16","fp8"],
        total_weighted_operator_count=19,weighted_fallbacks=[],blocks=[{"block":i,"engines":{}} for i in range(3)],
        deconv_input_scales={"fp16":[1.,1.,1.],"bf16":prior["deconv_input_scales"]["bf16"],"fp8":prior["deconv_input_scales"]["fp8"]},
        builder_optimization_level=1,pipeline_checks={},deconv_checks=[],
        calibration_policy="Inherit original frozen 100-training-identity FP8 graphs/scales; no recipe re-selection or held-out feedback",
        matched_baseline_policy="All three tiers use level-1 TRT blocks and identical GEMM geometry/padding; FP16 baseline rebuilt and independently evaluated",
        study_results=False,phase_b_ready=False,accuracy="not evaluated",latency="not benchmarked",
        linked_evidence_sha256={str(p):sha256(p) for p in (prior_path,base_path)},
        implementation_sha256={**prior["implementation_sha256"],**{str(p):sha256(p) for p in
            (Path(__file__),Path("src/pipeline/visible_pointpillars_backend.py"),Path("src/pipeline/visible_trt.py"))}})
    def save(): (args.output/"setup.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    def bounded():
        if time.monotonic()-started>3.8*3600: raise TimeoutError("Stopped before four hours")
    save()
    try:
        spec=next(s for s in CONFIGURATIONS if s["id"]=="pointpillars_"+args.dataset)
        wrapper=(PointPillarsPilot(Path("data/kitti").resolve(),(Path("weights")/spec["checkpoint"]).resolve())
            if args.dataset=="kitti" else PointPillarsNuScenes(Path(prior["manifest_path"]),"fp32"))
        for hook in getattr(wrapper,"validation_hooks",()): hook.remove()
        wrapper.validation_hooks=[]
        initial=list(base["blocks"][0]["calibration_input_sha256"])[:3]
        inputs=[]
        torch.set_num_threads(1);torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        with torch.inference_mode():
            for frame,filename in zip(record["calibration_ids"][:3],initial):
                if sha256(Path(filename))!=base["blocks"][0]["calibration_input_sha256"][filename]: raise ValueError("Frozen producer changed")
                raw=wrapper.load_frame(frame) if args.dataset=="kitti" else wrapper.load_calibration_frame(frame)
                actual=wrapper.pfn(wrapper.pillarize(raw))["spatial_features"].float()
                expected=torch.from_numpy(np.load(filename,allow_pickle=False)).cuda().float()
                torch.testing.assert_close(actual,expected,rtol=0,atol=0);inputs.append(actual)
        def build(parent,precision,branch,values,count):
            bounded();directory=args.output/precision/branch;cache=directory/"cache";cache.mkdir(parents=True)
            if precision=="fp16":
                source=Path(parent["engine_path"]).parents[2]/"cache"/"block.onnx"
            else: source=Path(parent["onnx_path"])
            expected=base["blocks"][int(branch[-1])]["onnx_sha256"] if precision=="fp16" and branch.startswith("block_") else (
                base["downsample"]["onnx_sha256"] if precision=="fp16" else parent["onnx_sha256"])
            if sha256(source)!=expected: raise ValueError("Frozen graph changed")
            graph=cache/"block.onnx";shutil.copyfile(source,graph)
            engine,details,path=compile_engine(graph,precision,[],cache)
            coverage=convolution_coverage(details,precision)
            if coverage["native_convolution_layers"]!=count or coverage["fallback_layers"]: raise ValueError("Native coverage incomplete")
            if count!=1 and any("ForeignNode" in row.get("Name","") for row in details["Layers"]):
                raise ValueError("Individual convolution scopes still opaque")
            inspector=directory/"layers.json";inspector.write_text(json.dumps(details,indent=2)+"\n")
            original=TensorRTBackbone(parent["engine_path"]);outputs=[];checks=[]
            with torch.inference_mode():
                for value in values:
                    actual=engine(value).clone();previous=original(value)
                    if not actual.isfinite().all(): raise ValueError("Nonfinite visible engine")
                    checks.append({"shape":list(value.shape),"relative_l2_vs_parent_on_same_boundary":float((actual-previous).norm()/previous.norm())})
                    outputs.append(actual)
            entry={"engine_path":str(path),"engine_sha256":sha256(path),"inspector_path":str(inspector),
                "inspector_sha256":sha256(inspector),"onnx_path":str(graph),"onnx_sha256":sha256(graph),
                "coverage":coverage,"builder_optimization_level":1,"mapping_policy":"Unique single-weighted-operator engine" if count==1 else "Individual TRT convolution scope","training_boundary_checks":checks}
            print(args.dataset,precision,branch,"native",count,"visible",flush=True)
            return entry,outputs
        for precision in record["precisions"]:
            values=inputs;first_outputs=None
            for i in range(3):
                parent=(base if precision=="fp16" else prior)["blocks"][i]["engines"][precision]
                entry,values=build(parent,precision,"block_"+str(i),values,(4,6,6)[i])
                record["blocks"][i]["engines"][precision]=entry
                if i==0:first_outputs=values
                with torch.inference_mode():
                    if isinstance(wrapper.model.backbone_2d.deblocks[i][0],torch.nn.ConvTranspose2d):
                        adapter=VisibleFloatDeconv(wrapper.model.backbone_2d.deblocks[i][0],precision,
                            record["deconv_input_scales"][precision][i],"deblocks."+str(i)+".0")
                        for frame,value in zip(record["calibration_ids"][:3],values):
                            actual=adapter(value);reference=adapter.quantized_reference(value)
                            error=float((actual-reference).norm()/reference.norm())
                            if error>0.005: raise ValueError("GEMM numerical check failed")
                            record["deconv_checks"].append({"precision":precision,"branch":i,"frame":frame,"relative_l2":error})
                save()
            if args.dataset=="nuscenes":
                parent=(base if precision=="fp16" else prior)["downsample"]["engines"][precision]
                entry,_=build(parent,precision,"downsample",first_outputs,1)
                record.setdefault("downsample",{"engines":{}})["engines"][precision]=entry
                save()
        record["status"]="passed";save()
        for precision in record["precisions"]:
            deployed=visible_pointpillars_from_setup(args.output/"setup.json",precision)
            harness=StageHarness(deployed,"pointpillars","TRT-level1-blocks/matched-float-GEMM-deblocks")
            record["pipeline_checks"][precision]=[]
            for frame in record["calibration_ids"][:2]:
                bounded();raw=deployed.load_frame(frame) if args.dataset=="kitti" else deployed.load_calibration_frame(frame)
                cached,_,n=harness.check_frame(raw);native,_=deployed.model(deployed.pillarize(raw))
                for left,right in zip(native,cached["head_nms"]):
                    for key in ("pred_labels","pred_boxes","pred_scores"):
                        torch.testing.assert_close(left[key],right[key],rtol=0 if key=="pred_labels" else 1e-5,atol=0 if key=="pred_labels" else 1e-6)
                harness.remove_diagnostics();validate_predictions(native,len(deployed.config.CLASS_NAMES),9 if args.dataset=="nuscenes" else 7)
                record["pipeline_checks"][precision].append({"frame":frame,"status":"passed",
                    "actual_openpcdet_forward_equivalent":True,"all_stage_ablations_equivalent":True,
                    "isolated_nms_equivalent":True,"diagnostic_hooks_removed":not deployed.validation_hooks,"detections":n})
            del deployed,harness
        record.update(status="passed",elapsed_seconds=time.monotonic()-started)
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)})
        (args.output/"error.log").write_text(traceback.format_exc())
    save();print(json.dumps({"status":record["status"],"dataset":args.dataset,"error":record.get("error")}),flush=True)
    return 0 if record["status"]=="passed" else 2


if __name__=="__main__":raise SystemExit(main())
