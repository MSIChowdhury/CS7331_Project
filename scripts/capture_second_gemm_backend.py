"""Capture one steady real training frame after ten production warmups."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import torch
from src.data.kitti_manifest import frame_paths, sha256, verify_files
from src.pipeline.second_gemm_backend import SecondGemmBackend
from src.pipeline.stage_harness import validate_predictions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setup",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    setup=json.loads(args.setup.read_text())
    manifest_path=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
    manifest=json.loads(manifest_path.read_text())
    if sha256(manifest_path)!=setup["manifest_sha256"]:
        raise ValueError("Manifest changed")
    frame=setup["calibration_ids"][0]
    required=set(frame_paths(frame))
    files=[x for x in manifest["files"] if x["path"] in required]
    if len(files)!=4 or verify_files(Path("data/kitti"),files)["status"]!="passed":
        raise ValueError("Profile input changed")
    torch.set_num_threads(1)
    torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    wrapper=SecondGemmBackend(Path("data/kitti").resolve(),"int8",args.setup)
    raw=wrapper.load_frame(frame)
    with torch.inference_mode():
        for _ in range(10):
            wrapper.run(raw)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        predictions=wrapper.run(raw)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        validate_predictions(predictions,len(wrapper.config.CLASS_NAMES))
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed",
        "pipeline":"second","dataset":"kitti","precision":"int8","frame":frame,
        "setup_sha256":sha256(args.setup),"implementation_sha256":{**setup["implementation_sha256"],
            str(Path(__file__)):sha256(Path(__file__))},"warmup_calls":10,
        "finite_predictions":True,"study_results":False,"latency":"not benchmarked",
        "scope":"One steady real training frame; per-kernel instruction audit, not full-val arithmetic coverage"}
    (args.output/"capture.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    main()
