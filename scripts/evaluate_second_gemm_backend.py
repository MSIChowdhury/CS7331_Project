"""One frozen full KITTI validation per matched SECOND FP16/INT8 backend."""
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
from src.data.kitti_manifest import sha256
from src.pipeline.second_matched_backend import SecondMatchedGemmBackend
from src.pipeline.stage_harness import validate_predictions
from src.pipeline.pilot_results import ResultRow


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setup",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    cache=args.output/"cache"
    cache.mkdir()
    started=time.monotonic()
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
        "pipeline":"second","dataset":"kitti","kind":"matched_backend_full_validation_accuracy",
        "phase_b_ready":False,"latency":"not benchmarked","energy":"not measured",
        "precision_scope":"All 26 weighted backbone operators; VFE/head and explicit normalization FP32",
        "checkpoint_selection":"Pinned checkpoint; no held-out tuning, selection, or retraining",
        "tiers":{}}
    def save():
        (args.output/"accuracy.json").write_text(json.dumps(record,indent=2)+"\n")
    def bounded():
        if time.monotonic()-started>3.8*3600:
            raise TimeoutError("Stopped before four hours")
    save()
    try:
        setup=json.loads(args.setup.read_text())
        if setup["status"]!="passed" or set(setup["pipeline_checks"])!={"fp16","int8"}:
            raise ValueError("Successful two-tier production setup required")
        manifest_path=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
        manifest=json.loads(manifest_path.read_text())
        official=Path("/opt/OpenPCDet/data/kitti/ImageSets/val.txt")
        ids,integrity=verify_validation(Path("data/kitti"),manifest,official)
        torch.set_num_threads(1)
        torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        record.update(frames=len(ids),input_integrity=integrity,manifest_sha256=sha256(manifest_path),
            official_validation_split_sha256=sha256(official),setup_sha256=sha256(args.setup),
            setup_path=str(args.setup),checkpoint_sha256=setup["checkpoint_sha256"],
            gpu=torch.cuda.get_device_name(),tf32=False,
            implementation_sha256={**setup["implementation_sha256"],
                str(Path(__file__)):sha256(Path(__file__)),
                "src/pipeline/second_matched_backend.py":sha256(Path("src/pipeline/second_matched_backend.py")),
                "scripts/evaluate_native_kitti.py":sha256(Path("scripts/evaluate_native_kitti.py")),
                "scripts/evaluate_kitti_baseline.py":sha256(Path("scripts/evaluate_kitti_baseline.py"))})
        from pcdet.datasets.kitti.kitti_dataset import KittiDataset
        dataset=None
        rows=[]
        for precision in ("fp16","int8"):
            bounded()
            pipeline=SecondMatchedGemmBackend(Path("data/kitti").resolve(),precision,args.setup)
            if dataset is None:
                dataset=KittiDataset(pipeline.config.DATA_CONFIG,pipeline.config.CLASS_NAMES,
                    training=False,root_path=Path("data/kitti").resolve())
                with (args.output/"info_preparation.log").open("w") as stream,redirect_stdout(stream):
                    dataset.kitti_infos=dataset.get_infos(num_workers=8,has_label=True,
                        count_inside_pts=False,sample_id_list=ids)
                with (cache/"validation_infos.pkl").open("wb") as stream:
                    pickle.dump(dataset.kitti_infos,stream)
                record["ground_truth_sha256"]=sha256(cache/"validation_infos.pkl")
            tier=args.output/precision
            tier.mkdir()
            tier_cache=tier/"cache"
            tier_cache.mkdir()
            evidence={"status":"running","normalization":pipeline.report["normalization"],"completed_inference_frames":0,"protocol":"Pinned OpenPCDet native strict IoU KITTI AP"}
            record["tiers"][precision]=evidence
            predictions=[]
            with torch.inference_mode():
                for i,frame in enumerate(ids):
                    bounded()
                    raw=pipeline.load_frame(frame)
                    pred=pipeline.run(raw)
                    validate_predictions(pred,len(pipeline.config.CLASS_NAMES))
                    meta={"frame_id":[frame],"calib":[raw["calib"]],
                        "image_shape":torch.from_numpy(np.array([raw["image_shape"]]))}
                    predictions.extend(dataset.generate_prediction_dicts(meta,pred,pipeline.config.CLASS_NAMES))
                    if i==0 or (i+1)%250==0 or i+1==len(ids):
                        evidence["completed_inference_frames"]=i+1
                        save()
                        print(json.dumps({"precision":precision,"inference_frames":i+1,"total":len(ids)}),flush=True)
            if [str(x["frame_id"]) for x in predictions]!=ids:
                raise ValueError("Prediction ordering or membership changed")
            if any(not np.isfinite(x[key]).all() for x in predictions
                   for key in ("location","dimensions","rotation_y","score","bbox")):
                raise ValueError("Nonfinite converted predictions")
            with (tier_cache/"predictions.pkl").open("wb") as stream:
                pickle.dump(predictions,stream)
            evidence.update(status="evaluating",prediction_sha256=sha256(tier_cache/"predictions.pkl"))
            save()
            bounded()
            text,metrics=dataset.evaluation(predictions,pipeline.config.CLASS_NAMES)
            (tier/"native_evaluation.txt").write_text(text)
            evidence.update(status="passed",ap_r40={key:float(value) for key,value in metrics.items()},
                ap_r11_3d_strict={name:strict_r11_3d(text,name) for name in pipeline.config.CLASS_NAMES})
            for name,values in evidence["ap_r11_3d_strict"].items():
                for difficulty,ap in values.items():
                    rows.append(ResultRow("full_val",precision,"full","accuracy",None,None,None,0,0,
                        experiment="phase_a_matched_second_gemm",evaluation_mode="accuracy",
                        pipeline="second",dataset="kitti",backend="spconv/TRT-blocks/GEMM-deblocks",
                        map_metric=ap,accuracy_metric="KITTI 3D AP_R11 strict IoU",
                        metric_class=name,metric_difficulty=difficulty).to_dict())
            for key,ap in evidence["ap_r40"].items():
                name,definition=key.split("/",1)
                if name.endswith("_3d") and name.removesuffix("_3d") in pipeline.config.CLASS_NAMES:
                    rows.append(ResultRow("full_val",precision,"full","accuracy",None,None,None,0,0,
                        experiment="phase_a_matched_second_gemm",evaluation_mode="accuracy",
                        pipeline="second",dataset="kitti",backend="spconv/TRT-blocks/GEMM-deblocks",
                        map_metric=ap,accuracy_metric="KITTI 3D AP_R40 strict IoU",
                        metric_class=name.removesuffix("_3d"),metric_difficulty=definition.removesuffix("_R40")).to_dict())
            print(json.dumps({"precision":precision,"Car_moderate_R11":evidence["ap_r11_3d_strict"]["Car"]["moderate"]}),flush=True)
            del pipeline
            torch.cuda.empty_cache()
            save()
        with (args.output/"results.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        record.update(status="passed",results_sha256=sha256(args.output/"results.csv"),
            elapsed_seconds=time.monotonic()-started,finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)})
        (args.output/"error.log").write_text(traceback.format_exc())
    save()
    print(json.dumps({k:record.get(k) for k in ("status","elapsed_seconds","error")}),flush=True)
    return 0 if record["status"]=="passed" else 2


if __name__=="__main__":
    raise SystemExit(main())
