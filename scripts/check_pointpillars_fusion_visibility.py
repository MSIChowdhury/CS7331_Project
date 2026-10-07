"""Check whether a supported builder option exposes convolution identities."""
import argparse,json,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import tensorrt as trt
import torch
from scripts.check_backbone_precision import convolution_coverage
from src.data.kitti_manifest import sha256
from src.pipeline.study_backends import verify_record
from src.pipeline.tensorrt_backbone import TensorRTBackbone


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True);started=time.monotonic()
    setup_path=Path("experiments/phase_a_setup/2026-10-07-pp-kitti-float-backend/setup.json")
    setup,_=verify_record(setup_path);block=setup["blocks"][0]
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running","kind":"trt_fusion_visibility_feasibility",
        "setup_sha256":sha256(setup_path),"checks":[],"study_results":False,"phase_b_ready":False,
        "latency":"not benchmarked","accuracy":"not evaluated",
        "implementation_sha256":{str(Path(__file__)):sha256(Path(__file__))}}
    def save(): (args.output/"review.json").write_text(json.dumps(record,indent=2)+"\n")
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for precision in ("bf16","fp8"):
        parent=block["engines"][precision]
        graph=Path(parent["onnx_path"])
        if sha256(graph)!=parent["onnx_sha256"]: raise ValueError("Frozen graph changed")
        paths=[Path(p) for p in block["training_inputs"][precision]][:3]
        for path in paths:
            if sha256(path)!=block["training_inputs"][precision][str(path)]: raise ValueError("Frozen training input changed")
        original=TensorRTBackbone(parent["engine_path"])
        for level in (0,1):
            if time.monotonic()-started>600: raise TimeoutError("Ten minute visibility audit bound exceeded")
            directory=args.output/(precision+"-level"+str(level));cache=directory/"cache";cache.mkdir(parents=True)
            logger=trt.Logger(trt.Logger.WARNING);builder=trt.Builder(logger)
            flags=1<<int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if precision=="fp8" else 0
            network=builder.create_network(flags);parser=trt.OnnxParser(network,logger)
            if not parser.parse(graph.read_bytes()): raise ValueError("Frozen graph parse failed")
            config=builder.create_builder_config();config.builder_optimization_level=level
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,2<<30);config.clear_flag(trt.BuilderFlag.TF32)
            config.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
            if precision=="bf16":
                config.set_flag(trt.BuilderFlag.FP16);config.set_flag(trt.BuilderFlag.BF16)
                config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
                for i in range(network.num_layers):
                    layer=network.get_layer(i)
                    if layer.type==trt.LayerType.CONVOLUTION: layer.precision=trt.bfloat16
            blob=builder.build_serialized_network(network,config)
            if blob is None: raise RuntimeError("Visibility engine build failed")
            engine_path=cache/"engine.engine";engine_path.write_bytes(bytes(blob));engine=TensorRTBackbone(engine_path)
            details=json.loads(engine.engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
            inspector=directory/"layers.json";inspector.write_text(json.dumps(details,indent=2)+"\n")
            coverage=convolution_coverage(details,precision)
            groups=[{"name":row.get("Name"),"layer_type":row.get("LayerType"),"sublayers":len(row.get("SubLayers",[]))}
                for row in details["Layers"] if "ForeignNode" in row.get("Name","")]
            checks=[]
            with torch.inference_mode():
                for path in paths:
                    value=torch.from_numpy(np.load(path,allow_pickle=False)).cuda().float()
                    actual=engine(value);expected=original(value)
                    if not actual.isfinite().all() or actual.shape!=expected.shape: raise ValueError("Invalid comparison")
                    checks.append({"input_sha256":sha256(path),"relative_l2_vs_original":float((actual-expected).norm()/expected.norm())})
            record["checks"].append({"precision":precision,"builder_optimization_level":level,"coverage":coverage,
                "foreign_execution_groups":groups,"numerical_checks":checks,
                "engine_sha256":sha256(engine_path),"inspector_path":str(inspector),"inspector_sha256":sha256(inspector)})
            save();print(precision,level,"native",coverage["native_convolution_layers"],"groups",groups,flush=True)
    record.update(status="passed",elapsed_seconds=time.monotonic()-started);save()


if __name__=="__main__": main()
