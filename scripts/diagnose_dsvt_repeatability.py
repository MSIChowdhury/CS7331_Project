"""Isolate DSVT encoder repeat variation without altering inference or tolerances."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from src.data.kitti_manifest import sha256
from src.pipeline.dsvt import DSVTKitti
from src.pipeline.stage_harness import StageHarness

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    torch.set_num_threads(1); torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    wrapper=DSVTKitti(Path("data/kitti").resolve(),"fp16")
    harness=StageHarness(wrapper,"dsvt","pytorch")
    raw=harness.load_frame("000033")
    captures=[]
    def capture(module,inputs,output):
        captures.append({k:output[k].clone() for k in ("voxel_features","voxel_coords")})
    handle=wrapper.model.vfe.register_forward_hook(capture)
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
            "study_results":False,"accuracy":"not evaluated","latency":"not measured",
            "frame":"000033","precision":"fp16","diagnostic":"Native repeat vs fixed encoder features",
            "implementation_sha256":{str(p):sha256(p) for p in
                (Path(__file__).relative_to(Path.cwd()),Path("src/pipeline/dsvt.py"),Path("src/pipeline/stage_harness.py"))}}
    with torch.inference_mode():
        native=[wrapper.run(raw) for _ in range(10)]
        handle.remove()
        base=captures[0]
        record["coordinates_identical"]=all(torch.equal(c["voxel_coords"],base["voxel_coords"]) for c in captures)
        record["max_encoder_feature_abs_change"]=max(float((c["voxel_features"]-base["voxel_features"]).abs().max()) for c in captures)
        record["encoder_shape"]=list(base["voxel_features"].shape)
        def span(predictions):
            anchor=predictions[0][0]
            membership=all(p[0]["pred_boxes"].shape==anchor["pred_boxes"].shape
                           and torch.equal(p[0]["pred_labels"],anchor["pred_labels"]) for p in predictions)
            result={"membership_identical":membership}
            if membership:
                result.update({k:max(float((p[0][k]-anchor[k]).abs().max()) if anchor[k].numel() else 0.
                                     for p in predictions) for k in ("pred_boxes","pred_scores")})
            return result
        record["untouched_native_repeat"]=span(native)
        (args.output/"diagnosis.json").write_text(json.dumps(record,indent=2)+"\n")
        def frozen(module,inputs,output):
            if not torch.equal(output["voxel_coords"],base["voxel_coords"]):
                raise ValueError("Encoder coordinates changed")
            output["voxel_features"]=base["voxel_features"].clone()
            return output
        fixed_handle=wrapper.model.vfe.register_forward_hook(frozen)
        try:
            fixed_native=[wrapper.run(raw) for _ in range(10)]
            fixed_staged=[harness.run(raw) for _ in range(10)]
        finally:fixed_handle.remove()
        record["fixed_encoder_native_repeat"]=span(fixed_native)
        record["fixed_encoder_staged_repeat"]=span(fixed_staged)
        record["fixed_encoder_native_vs_staged"]=span([fixed_native[0],*fixed_staged])
        record["status"]="passed"
    (args.output/"diagnosis.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({k:v for k,v in record.items() if "repeat" in k or "change" in k or "vs_staged" in k},indent=2))

if __name__=="__main__":main()
