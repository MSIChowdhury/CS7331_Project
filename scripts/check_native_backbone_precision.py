"""Training-frame native CUDA dtype probes for existing DSVT/SECOND backbones."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import traceback
import torch
from src.data.kitti_manifest import frame_paths,sha256,verify_files
from src.pipeline.configurations import CONFIGURATIONS,OPENPCDET_COMMIT,DATASET_CONFIG_HASHES
from src.pipeline.dsvt import DSVTKitti
from src.pipeline.second import SecondKitti
from src.pipeline.stage_harness import StageHarness,validate_predictions

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline",choices=("second","dsvt"),required=True)
    parser.add_argument("--precision",choices=("fp16","bf16"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    manifest_path=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
    manifest=json.loads(manifest_path.read_text());root=Path("data/kitti")
    ids=manifest["roles"]["calibration"][:3]
    required={p for frame in ids for p in frame_paths(frame)}
    records=[r for r in manifest["files"] if r["path"] in required]
    spec=next(s for s in CONFIGURATIONS if s["pipeline"]==args.pipeline and s["dataset"]=="kitti")
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"kind":"native_precision_setup",
            "pipeline":args.pipeline,"dataset":"kitti","requested_precision":args.precision,
            "status":"running","checkpoint_sha256":spec["checkpoint_sha256"],"config_sha256":spec["config_sha256"],
            "dataset_config_sha256":spec.get("dataset_config_sha256") or DATASET_CONFIG_HASHES[spec["dataset_config"]],
            "openpcdet_commit":OPENPCDET_COMMIT,"manifest_sha256":sha256(manifest_path),"frames":[],
            "latency":"not benchmarked","accuracy":"not evaluated","study_results":False}
    try:
        integrity=verify_files(root,records)
        if len(records)!=12 or integrity["status"]!="passed":raise ValueError("Three calibration frames lack verified inputs")
        record["input_integrity"]=integrity
        torch.set_num_threads(1);torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        wrapper=(DSVTKitti if args.pipeline=="dsvt" else SecondKitti)(root.resolve(),args.precision)
        harness=StageHarness(wrapper,args.pipeline,"pytorch/spconv" if args.pipeline=="second" else "pytorch")
        dtype=torch.float16 if args.precision=="fp16" else torch.bfloat16
        weighted={}
        handles=[]
        def capture(name):
            def hook(module,inputs):
                tensors=[v for v in inputs if isinstance(v,torch.Tensor) and v.is_floating_point()]
                if tensors:
                    if any(v.dtype!=dtype or not v.is_cuda for v in tensors):
                        raise ValueError("Weighted input dtype mismatch at "+name)
                    if any(p.dtype!=dtype or not p.is_cuda for p in module.parameters()):
                        raise ValueError("Weighted parameter dtype mismatch at "+name)
                    weighted[name]={"class":type(module).__name__,"input_dtype":str(dtype),"cuda":True}
            return hook
        for backbone in ("backbone_3d","backbone_2d"):
            for name,module in getattr(wrapper.model,backbone).named_modules():
                if isinstance(module,(torch.nn.Linear,torch.nn.Conv2d,torch.nn.ConvTranspose2d,torch.nn.MultiheadAttention)):
                    handles.append(module.register_forward_pre_hook(capture(backbone+"."+name)))
        with torch.inference_mode():
            for frame in ids:
                prediction=wrapper.run(harness.load_frame(frame))
                validate_predictions(prediction,len(wrapper.config.CLASS_NAMES))
                record["frames"].append({"frame":frame,"status":"passed","detections":len(prediction[0]["pred_scores"]),
                                         "backbone_execution":dict(wrapper.execution)})
        if not weighted:raise ValueError("No weighted native module executed")
        record.update(status="passed",backend=harness.backend,gpu=torch.cuda.get_device_name(),
                      weighted_execution=weighted,
                      scope="Native typed CUDA weighted inputs/parameters; VFE/head FP32. Tensor-core utilization and accumulator dtype not measured.")
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)},
                      scope="Probe failed in the installed backend; not proof of absence in all implementations.")
        (args.output/"error.log").write_text(traceback.format_exc())
    (args.output/"precision.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"status":record["status"],"pipeline":args.pipeline,"precision":args.precision,
                      "weighted_modules":len(record.get("weighted_execution",{})),"error":record.get("error")},indent=2))
    return 0 if record["status"]=="passed" else 2
if __name__=="__main__":
    raise SystemExit(main())
