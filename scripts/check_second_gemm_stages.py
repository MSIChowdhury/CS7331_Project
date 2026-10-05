"""Validate actual OpenPCDet forward and every cached-stage condition for the new pair."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback
import torch
from src.data.kitti_manifest import frame_paths, sha256, verify_files
from src.pipeline.second_matched_backend import SecondMatchedGemmBackend
from src.pipeline.stage_harness import StageHarness
from src.pipeline.nms_workload import nms_workload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setup",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started=time.monotonic()
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
        "pipeline":"second","dataset":"kitti","study_results":False,"phase_b_ready":False,"checks":[]}
    def save():
        (args.output/"stages.json").write_text(json.dumps(record,indent=2)+"\n")
    save()
    try:
        setup=json.loads(args.setup.read_text())
        manifest_path=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
        manifest=json.loads(manifest_path.read_text())
        ids=manifest["roles"]["calibration"][:2]
        required={p for frame in ids for p in frame_paths(frame)}
        files=[x for x in manifest["files"] if x["path"] in required]
        if len(files)!=8 or verify_files(Path("data/kitti"),files)["status"]!="passed":
            raise ValueError("Training stage-check input integrity failed")
        record.update(setup_sha256=sha256(args.setup),manifest_sha256=sha256(manifest_path),
            training_frame_ids=ids,implementation_sha256={**setup["implementation_sha256"],
                str(Path(__file__)):sha256(Path(__file__)),
                "src/pipeline/second_matched_backend.py":sha256(Path("src/pipeline/second_matched_backend.py")),
                "src/pipeline/stage_harness.py":sha256(Path("src/pipeline/stage_harness.py")),
                "src/pipeline/nms_workload.py":sha256(Path("src/pipeline/nms_workload.py"))})
        torch.set_num_threads(1)
        torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        for precision in ("fp16","int8"):
            wrapper=SecondMatchedGemmBackend(Path("data/kitti").resolve(),precision,args.setup)
            harness=StageHarness(wrapper,"second","spconv/TRT-blocks/GEMM-deblocks")
            with torch.inference_mode():
                for frame in ids:
                    if time.monotonic()-started>3.8*3600:
                        raise TimeoutError("Stopped before four hours")
                    raw=harness.load_frame(frame)
                    cache,head_batch,detections=harness.check_frame(raw)
                    native,_=wrapper.model(wrapper.pillarize(raw))
                    for a,b in zip(native,cache["head_nms"]):
                        for key in ("pred_labels","pred_boxes","pred_scores"):
                            torch.testing.assert_close(a[key],b[key],rtol=0 if key=="pred_labels" else 1e-5,
                                atol=0 if key=="pred_labels" else 1e-6)
                    harness.remove_diagnostics()
                    record["checks"].append({"precision":precision,"frame":frame,"status":"passed",
                        "actual_openpcdet_forward_equivalent":True,"all_stage_ablations_equivalent":True,
                        "isolated_nms_equivalent":True,"diagnostic_hooks_removed":not wrapper.validation_hooks,
                        "detections":detections,"postprocessing_workload":nms_workload(head_batch,wrapper.config.MODEL.POST_PROCESSING),
                        "numerical_check":harness.validation,"normalization":wrapper.report["normalization"]})
                    save()
            del wrapper,harness
        record.update(status="passed",finished_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic()-started)
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)})
        (args.output/"error.log").write_text(traceback.format_exc())
    save()
    print(json.dumps({k:record.get(k) for k in ("status","error")}),flush=True)
    return 0 if record["status"]=="passed" else 2


if __name__=="__main__":
    raise SystemExit(main())
