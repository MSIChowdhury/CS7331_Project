"""Separate activation clipping from rounding on frozen training diagnostics.

This is numerical diagnosis with unchanged scales/checkpoints, not a new
calibration recipe, low-precision implementation, accuracy or speed result.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
from scripts.diagnose_pointpillars_block_quantization import folded_layers, convolution, qdq
from scripts.diagnose_int8_calibration import diagnostic_ids
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.pointpillars_gemm_backend import pointpillars_gemm_from_setup
from src.pipeline.quantization_diagnostics import feature_metrics


def activation(value, scale, mode):
    if mode == "full":
        return qdq(value,scale)
    if mode == "clipping":
        return value.clamp(-128*scale,127*scale)
    if mode == "rounding":
        return (value/scale).round()*scale
    if mode == "none":
        return value
    raise ValueError("Unknown diagnostic")


def probe(value,layers,mode,weights=False,restore_clipping=None):
    outputs=[]
    for i,layer in enumerate(layers):
        chosen = "rounding" if mode=="full" and restore_clipping==i else mode
        value=convolution(activation(value,layer["input_scale"],chosen),layer,weights)
        outputs.append(value)
    return outputs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diagnosis",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started=time.monotonic()
    prior=json.loads(args.diagnosis.read_text())
    dataset=prior["dataset"]; component=prior["component"]
    if prior["status"]!="passed" or len(prior["frames"])!=32:
        raise ValueError("Completed original-scale reconstruction required")
    setup_path=Path("experiments/phase_a_setup/2026-10-05-pp-"+dataset+"-gemm-int8/setup.json")
    setup=json.loads(setup_path.read_text())
    manifest_path=Path(setup["manifest_path"])
    manifest=json.loads(manifest_path.read_text())
    ids=diagnostic_ids(manifest)
    if ids!=prior["diagnostic_frame_ids"] or sha256(setup_path)!=prior["setup_sha256"] or sha256(manifest_path)!=prior["manifest_sha256"]:
        raise ValueError("Frozen prerequisite links changed")
    for name,expected in prior["calibration_inputs_sha256"].items():
        if sha256(Path(name))!=expected:
            raise ValueError("Calibration tensor changed")
    drift=json.loads(Path("experiments/phase_a_setup/2026-10-06-pp-"+dataset+"-int8-drift/diagnosis.json").read_text())
    encoded={r["frame"]:r["encoded_input_sha256"] for r in drift["frames"]}
    spec=next(s for s in CONFIGURATIONS if s["id"]=="pointpillars_"+dataset)
    torch.set_num_threads(1);torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    original=(PointPillarsPilot(Path("data/kitti").resolve(),(Path("weights")/spec["checkpoint"]).resolve())
              if dataset=="kitti" else PointPillarsNuScenes(manifest_path,"fp32"))
    for hook in getattr(original,"validation_hooks",()):
        hook.remove()
    original.validation_hooks=[]
    candidate=pointpillars_gemm_from_setup(setup_path,"int8").model.backbone_2d
    index=int(component[-1]) if component.startswith("block_") else None
    entry=setup["blocks"][index] if index is not None else setup["downsample"]
    onnx_path=Path(entry["engines"]["int8"]["engine_path"]).parents[2]/"cache"/"block.onnx"
    if sha256(onnx_path)!=prior["onnx_sha256"]:
        raise ValueError("Original folded graph changed")
    layers=folded_layers(onnx_path,prior["entropy_scales"])
    record={"status":"running","timestamp_utc":datetime.now(timezone.utc).isoformat(),
            "pipeline":"pointpillars","dataset":dataset,"component":component,
            "study_results":False,"held_out_feedback_used":False,"recipe_selected":False,
            "production_changed":False,"diagnosis_path":str(args.diagnosis),
            "diagnosis_sha256":sha256(args.diagnosis),"script_sha256":sha256(Path(__file__)),
            "helper_sha256":sha256(Path("scripts/diagnose_pointpillars_block_quantization.py")),
            "diagnostic_frame_ids":ids,"frames":[],
            "interpretation":"Clipping/rounding/unbounded arithmetic are floating-point diagnostic controls; never native production paths"}
    def save():
        (args.output/"diagnosis.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    save()
    with torch.inference_mode():
        for fi,frame in enumerate(ids):
            if time.monotonic()-started>3.8*3600:
                raise TimeoutError("Stopped before four hours")
            raw=original.load_frame(frame) if dataset=="kitti" else original.load_training_frame(frame)
            batch=original.pfn(original.pillarize(raw))
            if any(k.startswith("gt_") for k in batch):
                raise ValueError("Labels entered inference")
            value=batch["spatial_features"].float()
            if hashlib.sha256(value.contiguous().cpu().numpy().tobytes()).hexdigest()!=encoded[frame]:
                raise ValueError("Encoded diagnostic identity differs from prior independent trace")
            for i in range(index or 0):
                value=candidate.engines[i](value)
            if index is None:
                value=candidate.engines[0](value)
            native=(candidate.engines[index] if index is not None else candidate.downsample)(value).clone()
            reference=probe(value,layers,"none")[-1]
            ref_trace=probe(value,layers,"none")
            item={"frame":frame,"metrics":{},"layers":[]}
            for mode,weights in (("full",True),("full",False),("clipping",False),("rounding",False),("clipping",True),("rounding",True)):
                result=probe(value,layers,mode,weights)[-1]
                item["metrics"][mode+("_with_weights" if weights else "_activations_only")]=feature_metrics(result,reference)
                if mode=="full" and weights:
                    item["metrics"]["emulated_vs_native"]=feature_metrics(result,native)
            for i,layer in enumerate(layers):
                inp=value if i==0 else ref_trace[i-1]
                scale=layer["input_scale"]
                clipped=activation(inp,scale,"clipping")
                rounded=activation(inp,scale,"rounding")
                endpoint=127*scale
                item["layers"].append({
                    "index":i,"input_scale":scale,"positive_endpoint":endpoint,
                    "absmax_to_positive_endpoint":float(inp.abs().max())/endpoint,
                    "clipping_input_error":feature_metrics(clipped,inp),
                    "rounding_input_error":feature_metrics(rounded,inp),
                    "clipping_local_output_error":feature_metrics(convolution(clipped,layer,False),ref_trace[i]),
                    "rounding_local_output_error":feature_metrics(convolution(rounded,layer,False),ref_trace[i]),
                    "clipped_input_energy_fraction":float((inp*(inp!=clipped)).square().sum()/inp.square().sum().clamp_min(1e-30)),
                    "clipping_localization":feature_metrics(probe(value,layers,"full",True,restore_clipping=i)[-1],reference)})
            record["frames"].append(item)
            if (fi+1)%8==0:
                print(dataset,component,"clipping diagnostics",fi+1,"/32",flush=True)
                save()
    record["summary"]={name:{"mean":statistics.mean(r["metrics"][name]["relative_l2"] for r in record["frames"]),
                             "std":statistics.pstdev(r["metrics"][name]["relative_l2"] for r in record["frames"])}
                       for name in record["frames"][0]["metrics"]}
    record["layer_summary"]=[]
    for i in range(len(layers)):
        row={}
        for name in ("clipping_input_error","rounding_input_error","clipping_local_output_error","rounding_local_output_error","clipping_localization"):
            row[name]=statistics.mean(r["layers"][i][name]["relative_l2"] for r in record["frames"])
        for name in ("absmax_to_positive_endpoint","clipped_input_energy_fraction","positive_endpoint"):
            row[name]=statistics.mean(r["layers"][i][name] for r in record["frames"])
        record["layer_summary"].append(row)
    record.update(status="passed",elapsed_seconds=time.monotonic()-started)
    save()
    print(json.dumps({"dataset":dataset,"component":component,"status":"passed","summary":record["summary"]}),flush=True)


if __name__=="__main__":
    main()
