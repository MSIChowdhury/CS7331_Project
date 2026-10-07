"""Established training-only histogram MSE calibration and TRT range overrides."""
from pathlib import Path
import json,math
import numpy as np
import tensorrt as trt
import torch
from scripts.diagnose_pointpillars_block_quantization import convolution,folded_layers
from src.data.kitti_manifest import sha256
from src.pipeline.tensorrt_backbone import TensorRTBackbone
from scripts.check_backbone_precision import convolution_coverage

SOURCE="https://github.com/NVIDIA/TensorRT/blob/main/tools/pytorch-quantization/pytorch_quantization/calib/histogram.py"
OVERRIDE_SOURCE="https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html"


def histogram_mse_range(counts,centers,entropy_scale):
    if (counts.ndim!=1 or counts.shape!=centers.shape or len(counts)<128
        or not torch.isfinite(counts).all() or not torch.isfinite(centers).all()
        or (counts<0).any() or (centers<=0).any() or (centers[1:]<=centers[:-1]).any()
        or not math.isfinite(entropy_scale) or entropy_scale<=0 or counts.sum()<=0):
        raise ValueError("Finite nonempty positive ordered histogram and scale required")
    thresholds=torch.cat((torch.tensor([127*entropy_scale],device=centers.device,dtype=centers.dtype),centers[127:]))
    losses=[]
    for chunk in thresholds.split(64):
        scales=chunk[:,None]/127
        restored=(centers[None,:]/scales).round().clamp(0,127)*scales
        losses.append(((restored-centers[None,:]).square()*counts).sum(1)/counts.sum())
    values=torch.cat(losses);index=int(values.argmin())
    return {"scale":float(thresholds[index])/127,"positive_endpoint":float(thresholds[index]),
        "histogram_mse":float(values[index]),"entropy_histogram_mse":float(values[0]),
        "candidate_count":len(thresholds),"selected_index":index}


def calibrated_ranges(onnx_path,paths,entropy_scales,cache,bounded,bins=4096):
    layers=folded_layers(onnx_path,entropy_scales);maxima=[0.]*len(layers)
    hashes={str(p):sha256(p) for p in paths}
    with torch.inference_mode():
        for path in paths:
            bounded();value=torch.from_numpy(np.load(path,allow_pickle=False)).cuda().float()
            for i,layer in enumerate(layers):
                if not torch.isfinite(value).all() or (value<0).any():
                    raise ValueError("Pinned nonnegative finite PointPillars input required")
                maxima[i]=max(maxima[i],float(value.max()))
                value=convolution(value,layer,False)
        counts=[torch.zeros(bins,device="cuda",dtype=torch.float64) for _ in layers]
        zeros=[0]*len(layers);elements=[0]*len(layers)
        for path in paths:
            bounded()
            if sha256(path)!=hashes[str(path)]: raise ValueError("Calibration tensor changed between passes")
            value=torch.from_numpy(np.load(path,allow_pickle=False)).cuda().float()
            for i,layer in enumerate(layers):
                if maxima[i]<=0: raise ValueError("Nonzero calibration activation required")
                hist=torch.histc(value,bins=bins,min=0,max=maxima[i]).double()
                z=int((value==0).sum());hist[0]-=z
                counts[i]+=hist;zeros[i]+=z;elements[i]+=value.numel()
                value=convolution(value,layer,False)
        records=[];overrides={}
        for i,layer in enumerate(layers):
            centers=(torch.arange(bins,device="cuda",dtype=torch.float64)+0.5)*(maxima[i]/bins)
            assert int(counts[i].sum())+zeros[i]==elements[i]
            selected=histogram_mse_range(counts[i],centers,layer["input_scale"])
            selected.update(logical_convolution=layer["name"],tensor=layer["input_tensor"],
                entropy_scale=layer["input_scale"],calibration_absmax=maxima[i],bins=bins,
                zero_count=zeros[i],element_count=elements[i],
                exact_zero_error_policy="Zeros omitted from objective; always exactly representable",
                input_tensor_sha256=hashes)
            archive=cache/("histogram_"+str(i)+".npz")
            np.savez(archive,counts=counts[i].cpu().numpy(),centers=centers.cpu().numpy())
            selected["histogram_sha256"]=sha256(archive)
            records.append(selected);overrides[layer["input_tensor"]]=selected["scale"]
            if i==0: overrides["spatial_features"]=selected["scale"]
    return overrides,records


class FrozenCache(trt.IInt8EntropyCalibrator2):
    def __init__(self,blob):
        super().__init__();self.blob=blob
    def get_batch_size(self): return 1
    def get_batch(self,names): raise RuntimeError("Frozen build cannot recalibrate")
    def read_calibration_cache(self): return self.blob
    def write_calibration_cache(self,cache): pass


def build_fixed_range_engine(onnx_path,entropy_cache_path,overrides,cache,count):
    logger=trt.Logger(trt.Logger.WARNING);builder=trt.Builder(logger)
    network=builder.create_network(0);parser=trt.OnnxParser(network,logger)
    if not parser.parse(onnx_path.read_bytes()): raise ValueError("Frozen ONNX parse failed")
    config=builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,2<<30)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_flag(trt.BuilderFlag.FP16);config.set_flag(trt.BuilderFlag.INT8)
    config.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
    tensors={network.get_input(i).name:network.get_input(i) for i in range(network.num_inputs)}
    for i in range(network.num_layers):
        layer=network.get_layer(i)
        for j in range(layer.num_outputs):
            tensor=layer.get_output(j);tensors[tensor.name]=tensor
    for name,scale in overrides.items():
        if name not in tensors: raise ValueError("Override tensor missing: "+name)
        tensors[name].dynamic_range=(-127*scale,127*scale)
    calibration=FrozenCache(entropy_cache_path.read_bytes());config.int8_calibrator=calibration
    blob=builder.build_serialized_network(network,config)
    if blob is None: raise RuntimeError("Fixed-range INT8 build failed")
    path=cache/"backbone_int8.engine";path.write_bytes(bytes(blob))
    engine=TensorRTBackbone(path)
    inspector=json.loads(engine.engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    coverage=convolution_coverage(inspector,"int8")
    if coverage["native_convolution_layers"]!=count or coverage["fallback_layers"]:
        raise ValueError("All requested weighted arithmetic must remain native")
    return engine,inspector,path,coverage
