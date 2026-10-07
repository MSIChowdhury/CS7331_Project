"""Frozen level-1 TensorRT builds expose individual weighted execution scopes."""
import json
import tensorrt as trt
from src.pipeline.tensorrt_backbone import TensorRTBackbone,EntropyCalibrator

def compile_engine(onnx_path,precision,paths,cache):
    logger=trt.Logger(trt.Logger.WARNING)
    builder=trt.Builder(logger)
    flags=(1<<int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)) if precision=="fp8" else 0
    network=builder.create_network(flags)
    parser=trt.OnnxParser(network,logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise ValueError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config=builder.create_builder_config()
    config.builder_optimization_level=1
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,2<<30)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
    if precision in ("fp16","bf16","int8"):config.set_flag(trt.BuilderFlag.FP16)
    if precision=="int8":
        config.set_flag(trt.BuilderFlag.INT8)
        calibrator=EntropyCalibrator(paths);config.int8_calibrator=calibrator
    if precision=="bf16":
        config.set_flag(trt.BuilderFlag.BF16)
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        for i in range(network.num_layers):
            layer=network.get_layer(i)
            if layer.type==trt.LayerType.CONVOLUTION:layer.precision=trt.bfloat16
            elif layer.type==trt.LayerType.DECONVOLUTION:
                layer.precision=trt.float16;layer.set_output_type(0,trt.float16)
    serialized=builder.build_serialized_network(network,config)
    if serialized is None:raise RuntimeError(precision+" engine build failed")
    path=cache/("backbone_"+precision+".engine");path.write_bytes(bytes(serialized))
    adapter=TensorRTBackbone(path)
    details=json.loads(adapter.engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    return adapter,details,path

