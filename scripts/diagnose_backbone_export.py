"""Compare a cached export with native FP32/FP16 on calibration input only."""
import argparse
import copy
import json
from pathlib import Path

import tensorrt as trt
import torch

from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.tensorrt_backbone import TensorRTBackbone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = json.loads(Path("experiments/phase_0_pilot/data_manifest.json").read_text())
    pipeline = PointPillarsPilot(Path("data/kitti").resolve(), Path("weights/pointpillar.pth").resolve())
    with torch.inference_mode():
        data = pipeline.pfn(pipeline.pillarize(pipeline.load_frame(manifest["calibration_ids"][0])))
        reference = pipeline.model.backbone_2d(dict(data))["spatial_features_2d"]
        native_half = copy.deepcopy(pipeline.model.backbone_2d).half()
        native_output = native_half({"spatial_features": data["spatial_features"].half()})["spatial_features_2d"].float()
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        assert parser.parse((args.cache / "backbone.onnx").read_bytes())
        config = builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("Diagnostic FP32 engine build failed")
        path = args.cache / "diagnostic_fp32.engine"
        path.write_bytes(bytes(serialized))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            outputs = {"native_fp16": native_output}
            for tier in ("fp16", "int8", "diagnostic_fp32"):
                engine = TensorRTBackbone(path if tier == "diagnostic_fp32" else args.cache / f"backbone_{tier}.engine")
                outputs[tier] = engine(data["spatial_features"])
        stream.synchronize()
        report = {}
        for name, output in outputs.items():
            predictions = pipeline.head_nms({**data, "spatial_features_2d": output})
            report[name] = dict(shape=list(output.shape), finite=bool(torch.isfinite(output).all()),
                predicted_boxes=len(predictions[0]["pred_boxes"]),
                relative_l2=float((output-reference).norm()/reference.norm()),
                max_abs=float((output-reference).abs().max()), reference_max=float(reference.abs().max()),
                cosine=float(torch.nn.functional.cosine_similarity(output.flatten(), reference.flatten(), dim=0)))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
