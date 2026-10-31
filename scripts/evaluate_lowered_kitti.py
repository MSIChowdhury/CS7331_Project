"""Full native KITTI validation of a frozen lowered family on a raw-frame configuration (W4 SECOND, W5 DSVT)."""
import argparse
from contextlib import redirect_stdout
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import time
import traceback
import numpy as np
import torch
from scripts.evaluate_native_kitti import verify_validation
from scripts.evaluate_kitti_baseline import strict_r11_3d
from src.data.kitti_manifest import sha256, verify_files
from scripts.prepare_lowered_kitti import BACKENDS
from src.pipeline.lowered_family import lowered_family_from_setup
from src.pipeline.stage_harness import validate_predictions
from src.pipeline.pilot_results import ResultRow


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setup",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True);cache=args.output/"cache";cache.mkdir()
    started=time.monotonic()
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
        "kind":"lowered_family_full_validation_accuracy",
        "phase_b_ready":False,"latency":"not benchmarked","energy":"not measured",
        "precision_scope":"Every weighted 3D and 2D backbone operator lowered to native GEMMs; normalization per setup",
        "checkpoint_selection":"Pinned published checkpoint; no held-out tuning, recipe selection or retraining","tiers":{}}
    def save(): (args.output/"accuracy.json").write_text(json.dumps(record,indent=2)+"\n")
    def bounded():
        if time.monotonic()-started>3.8*3600: raise TimeoutError("Stopped before four hours")
    save()
    try:
        setup=json.loads(args.setup.read_text());dataset_name=setup["dataset"]
        if dataset_name!="kitti" or setup.get("configuration") not in BACKENDS: raise ValueError("KITTI raw-frame lowered family required")
        backend=BACKENDS[setup["configuration"]];record.update(pipeline=setup["pipeline"],configuration=setup["configuration"])
        if (setup["status"]!="passed" or setup.get("kind")!="lowered_matched_family"
                or set(setup["pipeline_checks"])!=set(setup["precisions"])):
            raise ValueError("Passed lowered-family production prerequisites required")
        manifest_path=Path(setup["manifest_path"]);manifest=json.loads(manifest_path.read_text())
        if dataset_name=="kitti":
            ids,integrity=verify_validation(Path("data/kitti"),manifest,Path("/opt/OpenPCDet/data/kitti/ImageSets/val.txt"))
        else:
            integrity=verify_files(Path(manifest["root"]),manifest["files"]+manifest["tables"])
            if integrity["status"]!="passed": raise ValueError("Full validation input integrity failed")
            ids=manifest["roles"]["full_validation"]
            if len(ids)!=6019 or len(set(ids))!=6019: raise ValueError("Complete nuScenes validation required")
        torch.set_num_threads(1);torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        record.update(dataset=dataset_name,frames=len(ids),input_integrity=integrity,
            manifest_sha256=sha256(manifest_path),setup_path=str(args.setup),setup_sha256=sha256(args.setup),
            checkpoint_sha256=setup["checkpoint_sha256"],config_sha256=setup["config_sha256"],
            dataset_config_sha256=setup["dataset_config_sha256"],openpcdet_commit=setup["openpcdet_commit"],
            gpu=torch.cuda.get_device_name(),tf32=False,
            implementation_sha256={**setup["implementation_sha256"],str(Path(__file__)):sha256(Path(__file__)),
                "scripts/evaluate_native_kitti.py":sha256(Path("scripts/evaluate_native_kitti.py")),
                "scripts/evaluate_kitti_baseline.py":sha256(Path("scripts/evaluate_kitti_baseline.py"))})
        dataset=None;rows=[]
        for precision in setup["precisions"]:
            bounded();pipeline=lowered_family_from_setup(args.setup,precision)
            if dataset_name=="kitti" and dataset is None:
                from pcdet.datasets.kitti.kitti_dataset import KittiDataset
                dataset=KittiDataset(pipeline.config.DATA_CONFIG,pipeline.config.CLASS_NAMES,
                    training=False,root_path=Path("data/kitti").resolve())
                with (args.output/"info_preparation.log").open("w") as stream,redirect_stdout(stream):
                    dataset.kitti_infos=dataset.get_infos(num_workers=8,has_label=True,
                        count_inside_pts=False,sample_id_list=ids)
                with (cache/"validation_infos.pkl").open("wb") as stream: pickle.dump(dataset.kitti_infos,stream)
                record["ground_truth_sha256"]=sha256(cache/"validation_infos.pkl")
            if dataset_name=="nuscenes":
                dataset=pipeline.dataset;record["ground_truth_sha256"]=manifest["download_manifest_sha256"]
            tier=args.output/precision;tier.mkdir();tier_cache=tier/"cache";tier_cache.mkdir()
            evidence={"status":"running","normalization":pipeline.report["normalization"],"completed_inference_frames":0,
                "protocol":"Pinned OpenPCDet native strict IoU KITTI AP" if dataset_name=="kitti" else "nuScenes center-distance mAP / NDS"}
            record["tiers"][precision]=evidence;predictions=[]
            with torch.inference_mode():
                for i,frame in enumerate(ids):
                    bounded();raw=pipeline.load_frame(frame);pred=pipeline.run(raw)
                    validate_predictions(pred,len(pipeline.config.CLASS_NAMES),9 if dataset_name=="nuscenes" else 7)
                    meta=({"frame_id":[frame],"metadata":[{"token":frame}]} if dataset_name=="nuscenes" else
                        {"frame_id":[frame],"calib":[raw["calib"]],"image_shape":torch.from_numpy(np.array([raw["image_shape"]]))})
                    predictions.extend(dataset.generate_prediction_dicts(meta,pred,pipeline.config.CLASS_NAMES))
                    if i==0 or (i+1)%250==0 or i+1==len(ids):
                        evidence["completed_inference_frames"]=i+1;save()
                        print(json.dumps({"precision":precision,"inference_frames":i+1,"total":len(ids)}),flush=True)
            actual_ids=[p["metadata"]["token"] for p in predictions] if dataset_name=="nuscenes" else [str(p["frame_id"]) for p in predictions]
            if actual_ids!=ids: raise ValueError("Prediction ordering or membership mismatch")
            if dataset_name=="kitti" and any(not np.isfinite(p[key]).all() for p in predictions for key in ("location","dimensions","rotation_y","score","bbox")):
                raise ValueError("Nonfinite converted KITTI predictions")
            with (tier_cache/"predictions.pkl").open("wb") as stream: pickle.dump(predictions,stream)
            evidence.update(status="evaluating",prediction_sha256=sha256(tier_cache/"predictions.pkl"));save();bounded()
            kwargs={"output_path":tier_cache/"native_metrics"} if dataset_name=="nuscenes" else {}
            text,metrics=dataset.evaluation(predictions,pipeline.config.CLASS_NAMES,**kwargs)
            (tier/"native_evaluation.txt").write_text(text)
            values=[]
            if dataset_name=="kitti":
                evidence.update(ap_r40={k:float(v) for k,v in metrics.items()},
                    ap_r11_3d_strict={name:strict_r11_3d(text,name) for name in pipeline.config.CLASS_NAMES})
                for name,aps in evidence["ap_r11_3d_strict"].items():
                    values.extend(("KITTI 3D AP_R11 strict IoU",ap,name,difficulty) for difficulty,ap in aps.items())
                for key,ap in evidence["ap_r40"].items():
                    name,definition=key.split("/",1)
                    if name.endswith("_3d") and name.removesuffix("_3d") in pipeline.config.CLASS_NAMES:
                        values.append(("KITTI 3D AP_R40 strict IoU",ap,name.removesuffix("_3d"),definition.removesuffix("_R40")))
            else:
                summary_path=tier_cache/"native_metrics"/"metrics_summary.json";summary=json.loads(summary_path.read_text())
                # Retain the complete native summary, including per-class AP/error metrics.
                frozen_summary=tier/"metrics_summary.json";frozen_summary.write_text(json.dumps(summary,indent=2)+"\n")
                evidence.update(map_metric=100*summary["mean_ap"],nds=100*summary["nd_score"],
                    native_metrics_sha256=sha256(summary_path),frozen_native_metrics_sha256=sha256(frozen_summary))
                values=[("nuScenes center-distance mAP (%)",evidence["map_metric"],None,None),
                    ("nuScenes NDS (%)",evidence["nds"],None,None)]
            for metric,ap,name,difficulty in values:
                rows.append(ResultRow("full_val",precision,"full","accuracy",None,None,None,0,0,
                    experiment="phase_a_lowered_"+setup["pipeline"],evaluation_mode="accuracy",
                    pipeline=setup["pipeline"],dataset=dataset_name,backend=backend,map_metric=ap,
                    accuracy_metric=metric,metric_class=name or "",metric_difficulty=difficulty or "").to_dict())
            evidence["status"]="passed";save()
            print(json.dumps({"precision":precision,"status":"passed",
                "Car_moderate_R11":evidence.get("ap_r11_3d_strict",{}).get("Car",{}).get("moderate"),
                "mAP":evidence.get("map_metric"),"NDS":evidence.get("nds")}),flush=True)
            del pipeline;torch.cuda.empty_cache()
        with (args.output/"results.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        record.update(status="passed",results_sha256=sha256(args.output/"results.csv"),
            elapsed_seconds=time.monotonic()-started,finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)})
        (args.output/"error.log").write_text(traceback.format_exc())
    save();print(json.dumps({k:record.get(k) for k in ("status","elapsed_seconds","error")}),flush=True)
    return 0 if record["status"]=="passed" else 2


if __name__=="__main__":
    raise SystemExit(main())
