"""Activation-only output reconstruction inspired by EasyQuant (not a full reproduction).

Keep weights/checkpoint and signed W8A8 fixed; choose ranges by training-only
convolution-output error with quantized upstream features. No gradients.
"""
from pathlib import Path
import numpy as np
import torch
from scripts.diagnose_pointpillars_block_quantization import convolution,folded_layers,qdq
from src.data.kitti_manifest import sha256
from src.pipeline.mse_calibration import build_fixed_range_engine,OVERRIDE_SOURCE

SOURCE="https://arxiv.org/abs/2006.16669"
MULTIPLIERS=(0.5,0.75,1.0,1.25,1.5,2.0,2.5,3.0,4.0,5.0,6.0,8.0)


def calibrated_ranges(onnx_path,paths,entropy_scales,cache,bounded,bins=4096):
    layers=folded_layers(onnx_path,entropy_scales)
    hashes={str(p):sha256(p) for p in paths};chosen=[];records=[];overrides={}
    with torch.inference_mode():
        for i,layer in enumerate(layers):
            scales=[layer["input_scale"]*m for m in MULTIPLIERS]
            scores=np.zeros(len(scales),dtype=np.float64)
            for path in paths:
                bounded()
                if sha256(path)!=hashes[str(path)]: raise ValueError("Frozen calibration input changed")
                value=torch.from_numpy(np.load(path,allow_pickle=False)).cuda().float()
                reference=value;actual=value
                for j in range(i):
                    reference=convolution(reference,layers[j],False)
                    actual=convolution(qdq(actual,chosen[j]),layers[j],True)
                expected=convolution(reference,layer,False)
                norm=float(expected.square().sum())
                if not np.isfinite(norm) or norm<=0: raise ValueError("Nonzero reference output required")
                for k,scale in enumerate(scales):
                    estimate=convolution(qdq(actual,scale),layer,True)
                    scores[k]+=float((estimate-expected).square().sum())/norm
            scores/=len(paths)
            # Entropy wins ties; then ascending multiplier order.
            order=[MULTIPLIERS.index(1.0)]+[k for k in range(len(scales)) if MULTIPLIERS[k]!=1.0]
            best=min(order,key=lambda k:scores[k]);chosen.append(scales[best])
            overrides[layer["input_tensor"]]=scales[best]
            if i==0: overrides["spatial_features"]=scales[best]
            records.append({"logical_convolution":layer["name"],"tensor":layer["input_tensor"],
                "entropy_scale":layer["input_scale"],"scale":scales[best],"positive_endpoint":127*scales[best],
                "selected_multiplier":MULTIPLIERS[best],"normalized_output_mse":float(scores[best]),
                "entropy_normalized_output_mse":float(scores[MULTIPLIERS.index(1.0)]),
                "candidate_multipliers":MULTIPLIERS,"candidate_errors":scores.tolist(),
                "input_tensor_sha256":hashes,"calibration_frames":len(paths),
                "objective":"Mean per-frame convolution/ReLU output squared error normalized by FP32 output norm squared",
                "weight_policy":"Existing per-output-channel absmax signed INT8; unchanged",
                "upstream_policy":"Previously selected INT8 quantizers; FP32 reference uses the same block-boundary input",
                "source":SOURCE})
            print("frozen output range",layer["name"],"multiplier",MULTIPLIERS[best],flush=True)
    return overrides,records
