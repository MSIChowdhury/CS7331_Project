"""One steady frozen training frame of a lowered family tier after ten production warmups."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import torch
from src.data.kitti_manifest import sha256
from src.pipeline.lowered_family import lowered_family_from_setup
from src.pipeline.stage_harness import validate_predictions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setup",type=Path,required=True)
    p.add_argument("--precision",choices=("fp16","bf16","fp8","int8","fp4"),required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    setup=json.loads(args.setup.read_text())
    torch.set_num_threads(1);torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    wrapper=lowered_family_from_setup(args.setup,args.precision)
    frame=setup["calibration_ids"][0]
    raw=wrapper.load_frame(frame) if setup["dataset"]=="kitti" else wrapper.load_calibration_frame(frame)
    with torch.inference_mode():
        for _ in range(10): wrapper.run(raw)
        torch.cuda.synchronize();torch.cuda.profiler.start()
        try:
            predictions=wrapper.run(raw);torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        validate_predictions(predictions,len(wrapper.config.CLASS_NAMES),9 if setup["dataset"]=="nuscenes" else 7)
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed",
        "configuration":setup["configuration"],"pipeline":setup["pipeline"],"dataset":setup["dataset"],
        "precision":args.precision,"factory":"lowered_family_from_setup","frame":frame,"warmup_calls":10,
        "setup_sha256":sha256(args.setup),"manifest_sha256":setup["manifest_sha256"],
        "implementation_sha256":{**setup["implementation_sha256"],str(Path(__file__)):sha256(Path(__file__))},
        "finite_predictions":True,"diagnostic_hooks_removed":not wrapper.validation_hooks,
        "study_results":False,"phase_b_ready":False,"latency":"not benchmarked",
        "scope":"One frozen real training frame; shape/tactic generalization not established"}
    (args.output/"capture.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    main()
