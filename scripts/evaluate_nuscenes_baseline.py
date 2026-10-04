"""Complete native nuScenes validation with the pinned PointPillars-MultiHead checkpoint."""
import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import pickle
import time
import traceback
import torch
from src.data.kitti_manifest import sha256,verify_files
from src.pipeline.configurations import OPENPCDET_COMMIT,DATASET_CONFIG_HASHES
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.pilot_results import ResultRow
from src.pipeline.stage_harness import validate_predictions

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--backbone-precision",choices=("fp32","fp16","bf16","fp8","int8"),default="fp16")
    parser.add_argument("--engine-evidence",type=Path)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True);cache=args.output/"cache";cache.mkdir()
    started=time.monotonic();deadline=started+3.9*3600
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"kind":"phase_a_baseline_accuracy",
            "pipeline":"pointpillars","dataset":"nuscenes","backbone_precision":args.backbone_precision,
            "status":"running","latency":"not benchmarked","energy":"not measured","phase_b_ready":False}
    def save():(args.output/"accuracy.json").write_text(json.dumps(record,indent=2)+"\n")
    save()
    try:
        manifest=json.loads(args.manifest.read_text())
        integrity=verify_files(Path(manifest["root"]),manifest["files"]+manifest["tables"])
        if integrity["status"]!="passed":raise ValueError("nuScenes inputs failed integrity verification")
        torch.set_num_threads(1);torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        pipeline=PointPillarsNuScenes(args.manifest,"fp32" if args.engine_evidence else args.backbone_precision)
        if args.engine_evidence:
            from src.pipeline.study_engines import verified_study_engine
            from src.pipeline.tensorrt_backbone import TensorRTBackbone
            engine,evidence=verified_study_engine(args.engine_evidence,pipeline.spec,args.manifest,args.backbone_precision)
            pipeline.engine=TensorRTBackbone(engine)
            record.update(engine_sha256=sha256(engine),engine_evidence=str(args.engine_evidence),
                          engine_evidence_sha256=sha256(args.engine_evidence),
                          native_weighted_coverage=evidence["coverage"],calibration=evidence["calibration"])
        ids=manifest["roles"]["full_validation"]
        record.update(frames=len(ids),manifest_sha256=sha256(args.manifest),
            checkpoint_sha256=pipeline.spec["checkpoint_sha256"],config_sha256=pipeline.spec["config_sha256"],
            dataset_config_sha256=DATASET_CONFIG_HASHES[pipeline.spec["dataset_config"]],
            openpcdet_commit=OPENPCDET_COMMIT,input_integrity=integrity,gpu=torch.cuda.get_device_name(),
            tf32=False,completed_inference_frames=0,precision_scope="Dense 2D backbone only; VFE/multihead FP32",
            point_order=manifest["point_order"],checkpoint_selection="Published fixed checkpoint; no validation tuning")
        predictions=[]
        with torch.inference_mode():
            for index,token in enumerate(ids):
                if time.monotonic()>=deadline:raise TimeoutError("Stopped before four-hour evaluation boundary")
                raw=pipeline.load_frame(token);pred=pipeline.run(raw)
                validate_predictions(pred,len(pipeline.config.CLASS_NAMES),box_dimensions=9)
                predictions.extend(pipeline.dataset.generate_prediction_dicts(
                    {"frame_id":[token],"metadata":[{"token":token}]},pred,pipeline.config.CLASS_NAMES))
                if index==0 or (index+1)%250==0 or index+1==len(ids):
                    record.update(completed_inference_frames=index+1,backbone_execution=pipeline.execution)
                    save();print(json.dumps({"frames":index+1,"total":len(ids)}),flush=True)
        if [p["metadata"]["token"] for p in predictions]!=ids:raise ValueError("Prediction token mismatch")
        with (cache/"predictions.pkl").open("wb") as stream:pickle.dump(predictions,stream)
        record.update(prediction_sha256=sha256(cache/"predictions.pkl"),status="evaluating",
                      ground_truth_sha256=manifest["download_manifest_sha256"])
        save()
        text,metrics=pipeline.dataset.evaluation(predictions,pipeline.config.CLASS_NAMES,output_path=cache/"native_metrics")
        (args.output/"native_evaluation.txt").write_text(text)
        summary_path=cache/"native_metrics"/"metrics_summary.json";summary=json.loads(summary_path.read_text())
        mAP,NDS=100*summary["mean_ap"],100*summary["nd_score"]
        record.update(map_metric=mAP,nds=NDS,accuracy_metric="nuScenes center-distance mAP / NDS (%)",
                      native_metrics_sha256=sha256(summary_path))
        rows=[ResultRow("full_val",args.backbone_precision,"full","accuracy",None,None,None,0,0,
              experiment="phase_a_baseline",evaluation_mode="accuracy",pipeline="pointpillars",dataset="nuscenes",
              backend="tensorrt" if args.engine_evidence else "pytorch",map_metric=value,accuracy_metric=metric).to_dict()
              for metric,value in (("nuScenes center-distance mAP (%)",mAP),("nuScenes NDS (%)",NDS))]
        with (args.output/"results.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        record.update(status="passed",results_sha256=sha256(args.output/"results.csv"),
                      finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        print(text,flush=True)
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)})
        (args.output/"error.log").write_text(traceback.format_exc())
    save();print(json.dumps(record,indent=2),flush=True)
    return 0 if record["status"]=="passed" else 2
if __name__=="__main__":
    raise SystemExit(main())
