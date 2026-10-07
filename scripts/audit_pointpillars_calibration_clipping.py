"""Audit clipping on the exact entropy calibration tensors without changing scales."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import numpy as np
import torch
from scripts.diagnose_pointpillars_block_quantization import folded_layers, convolution
from scripts.diagnose_pointpillars_activation_clipping import activation
from src.data.kitti_manifest import sha256
from src.pipeline.quantization_diagnostics import feature_metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diagnosis",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    prior=json.loads(args.diagnosis.read_text())
    if prior["status"]!="passed" or len(prior["calibration_inputs_sha256"])!=100:
        raise ValueError("Complete frozen reconstruction required")
    dataset=prior["dataset"];component=prior["component"]
    setup_path=Path("experiments/phase_a_setup/2026-10-05-pp-"+dataset+"-gemm-int8/setup.json")
    if sha256(setup_path)!=prior["setup_sha256"]:
        raise ValueError("Frozen setup changed")
    setup=json.loads(setup_path.read_text())
    entry=setup["downsample"] if component=="downsample" else setup["blocks"][int(component[-1])]
    onnx_path=Path(entry["engines"]["int8"]["engine_path"]).parents[2]/"cache"/"block.onnx"
    if sha256(onnx_path)!=prior["onnx_sha256"]:
        raise ValueError("Frozen folded graph changed")
    layers=folded_layers(onnx_path,prior["entropy_scales"])
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    record={"status":"running","timestamp_utc":datetime.now(timezone.utc).isoformat(),
            "pipeline":"pointpillars","dataset":dataset,"component":component,
            "study_results":False,"recipe_selected":False,"held_out_feedback_used":False,
            "diagnosis_sha256":sha256(args.diagnosis),"script_sha256":sha256(Path(__file__)),
            "calibration_ids":setup["calibration_ids"],"frames":[]}
    with torch.inference_mode():
        for frame,(path,expected) in zip(setup["calibration_ids"],prior["calibration_inputs_sha256"].items()):
            if sha256(Path(path))!=expected:
                raise ValueError("Calibration identity changed")
            value=torch.from_numpy(np.load(path,allow_pickle=False)).cuda()
            row={"frame":frame,"layers":[]}
            for layer in layers:
                clipped=activation(value,layer["input_scale"],"clipping")
                row["layers"].append({"positive_endpoint":127*layer["input_scale"],
                    "clipped_fraction":float((value!=clipped).float().mean()),
                    "clipped_input_energy_fraction":float((value*(value!=clipped)).square().sum()/value.square().sum().clamp_min(1e-30)),
                    "clipping_relative_l2":feature_metrics(clipped,value)["relative_l2"],
                    "absmax_to_positive_endpoint":float(value.abs().max())/(127*layer["input_scale"])})
                value=convolution(value,layer,False)
            record["frames"].append(row)
    record["layer_summary"]=[{key:{"mean":statistics.mean(r["layers"][i][key] for r in record["frames"]),
                                  "std":statistics.pstdev(r["layers"][i][key] for r in record["frames"])}
                              for key in record["frames"][0]["layers"][i]} for i in range(len(layers))]
    record["status"]="passed"
    (args.output/"diagnosis.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"dataset":dataset,"component":component,"status":"passed","layer_summary":record["layer_summary"]}),flush=True)


if __name__=="__main__":
    main()
