"""Associate real runtime geometry, normalization and deployment boundaries for SECOND."""
import argparse
from datetime import datetime, timezone
import spconv
import tensorrt
import json
from pathlib import Path
import time
import torch
from src.data.kitti_manifest import frame_paths, sha256, verify_files
from src.pipeline.blackwell_runtime import nvrtc_identity
from src.pipeline.second_matched_backend import SecondMatchedGemmBackend, SparseFp16Boundary
from src.pipeline.padded_sparse_int8 import PaddedSparseInt8
from src.pipeline.nonoverlap_deconv import NonOverlapDeconv
from src.pipeline.stage_harness import validate_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started = time.monotonic()
    setup = json.loads(args.setup.read_text())
    manifest_path = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    ids = setup["calibration_ids"][:3]
    if (setup["calibration_ids"] != manifest["roles"]["calibration"]
            or len(setup["calibration_ids"]) != 100 or not set(ids) <= set(manifest["roles"]["controller_train"])
            or set(ids) & set(manifest["roles"]["full_validation"])
            or sha256(manifest_path) != setup["manifest_sha256"]):
        raise ValueError("Frozen training-only geometry audit required")
    required = {filename for frame in ids for filename in frame_paths(frame)}
    files = [row for row in manifest["files"] if row["path"] in required]
    if len(files) != 12 or verify_files(Path("data/kitti"), files)["status"] != "passed":
        raise ValueError("Input files changed")
    torch.set_num_threads(1)
    torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
        "pipeline": "second", "dataset": "kitti", "setup_sha256": sha256(args.setup),
        "manifest_sha256": sha256(manifest_path), "training_frame_ids": ids,
        "runtime": {"gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
                    "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                    "tensorrt": tensorrt.__version__, "spconv": spconv.__version__,
                    "nvrtc": nvrtc_identity(), "threads": 1, "seed": 7331, "tf32": False},
        "tiers": {}, "study_results": False, "phase_b_ready": False,
        "latency": "not benchmarked", "energy": "not measured",
        "implementation_sha256": {**setup["implementation_sha256"]}
    }
    for source in (Path(__file__), Path("src/pipeline/second_matched_backend.py"),
                   Path("src/pipeline/stage_harness.py"), Path("src/pipeline/blackwell_runtime.py")):
        record["implementation_sha256"][str(source)] = sha256(source)
    for tier in ("fp16", "int8"):
        wrapper = SecondMatchedGemmBackend(Path("data/kitti").resolve(), tier, args.setup)
        checkpoint = torch.load(wrapper.checkpoint, map_location="cpu", weights_only=False)["model_state"]
        normalization = []
        for name, module in wrapper.model.backbone_3d.named_modules():
            if isinstance(module, torch.nn.BatchNorm1d):
                if any(not torch.equal(value.cpu(), checkpoint["backbone_3d."+name+"."+key])
                       for key, value in module.state_dict().items()) or module.weight.dtype != torch.float32:
                    raise ValueError("Sparse normalization no longer equals FP32 checkpoint")
                normalization.append(name)
        modules = {name: module for name, module in wrapper.model.backbone_3d.named_modules()
                   if isinstance(module, (SparseFp16Boundary, PaddedSparseInt8))}
        if set(modules) != set(setup["sparse_ranges"]) or len(normalization) != 12:
            raise ValueError("Complete sparse/normalization coverage required")
        geometries = {}
        for name, module in modules.items():
            native = module.native
            weight = native.weight() if tier == "int8" else native.weight
            geometries[name] = {
                "algorithm": str(native.algo), "logical_input_channels": getattr(module, "in_channels", native.in_channels),
                "logical_output_channels": getattr(module, "out_channels", native.out_channels),
                "native_input_channels": native.in_channels, "native_output_channels": native.out_channels,
                "weight_shape": list(weight.shape), "weight_dtype": str(weight.dtype),
                "kernel": list(native.kernel_size), "stride": list(native.stride), "padding": list(native.padding),
                "dilation": list(native.dilation), "submanifold": native.subm,
                "fp32_accum_setting": native.fp32_accum,
                "accumulator_policy": "spconv default/tactic-selected; use captured instructions, not output dtype",
                "boundary_dtype": "torch.float32"
            }
            if str(native.algo) != "ConvAlgo.MaskImplicitGemm":
                raise ValueError("Compared sparse algorithm family changed")
        deconvs = {name: module for name, module in wrapper.model.backbone_2d.named_modules()
                   if isinstance(module, NonOverlapDeconv)}
        if set(deconvs) != {"deblocks.0.0", "deblocks.1.0"}:
            raise ValueError("Matched non-overlap lowering required")
        observations, handles = {}, []
        current = {"frame": None}
        def observe_native(name):
            def hook(_, inputs, output):
                source = inputs[0]
                expected = torch.qint8 if tier == "int8" else torch.float16
                if source.features.dtype != expected or output.features.dtype != expected:
                    raise ValueError("Unexpected native sparse operand/output dtype")
                observations[current["frame"]]["sparse"][name] = {
                    "input_shape": list(source.features.shape), "output_shape": list(output.features.shape),
                    "input_dtype": str(source.features.dtype), "output_dtype": str(output.features.dtype),
                    "input_coordinate_shape": list(source.indices.shape), "output_coordinate_shape": list(output.indices.shape)
                }
            return hook
        def observe_deconv(name):
            def hook(module, inputs, output):
                value = inputs[0]
                if value.dtype != torch.float32 or output.dtype != torch.float32:
                    raise ValueError("Matched deconvolution FP32 boundary changed")
                observations[current["frame"]]["deconv"][name] = {
                    "input_shape": list(value.shape), "output_shape": list(output.shape),
                    "boundary_input_dtype": str(value.dtype), "boundary_output_dtype": str(output.dtype),
                    "matrix_weight_shape": list(module.weight.shape), "matrix_weight_dtype": str(module.weight.dtype),
                    "logical_matrix_k": module.in_channels, "native_matrix_k": module.padded_in,
                    "matrix_rows": value.shape[0]*value.shape[2]*value.shape[3],
                    "native_matrix_columns": module.padded_columns, "kernel_equals_stride": list(module.kernel_size)
                }
            return hook
        try:
            for name, module in modules.items():
                handles.append(module.native.register_forward_hook(observe_native(name)))
            for name, module in deconvs.items():
                handles.append(module.register_forward_hook(observe_deconv(name)))
            for name, module in wrapper.model.backbone_3d.named_modules():
                if isinstance(module, torch.nn.BatchNorm1d):
                    def check_bn(_, inputs):
                        if inputs[0].dtype != torch.float32:
                            raise ValueError("FP32 normalization input changed")
                    handles.append(module.register_forward_pre_hook(check_bn))
            with torch.inference_mode():
                for frame in ids:
                    if time.monotonic()-started > 3.8*3600:
                        raise TimeoutError("Stopped before four hours")
                    current["frame"] = frame
                    observations[frame] = {"sparse": {}, "deconv": {}}
                    predictions = wrapper.run(wrapper.load_frame(frame))
                    validate_predictions(predictions, len(wrapper.config.CLASS_NAMES))
                    if len(observations[frame]["sparse"]) != 12 or len(observations[frame]["deconv"]) != 2:
                        raise ValueError("Incomplete runtime geometry audit")
                    observations[frame]["finite_predictions"] = True
        finally:
            for handle in handles:
                handle.remove()
        if any(module._forward_hooks or module._forward_pre_hooks
               for module in list(modules.values()) + [m.native for m in modules.values()] + list(deconvs.values())):
            raise ValueError("Diagnostic hooks remain")
        record["tiers"][tier] = {
            "sparse_geometry": geometries, "frames": observations, "diagnostic_hooks_removed": True,
            "normalization": wrapper.report["normalization"], "sparse_normalization_checkpoint_exact": True,
            "sparse_normalization_layers": normalization,
            "deblock_normalization": "Checkpoint FP32; no normalization precision change",
            "dense_normalization": "Inference BatchNorm folded into each paired TRT block",
            "weighted_fallbacks": [],
            "deployment_costs_inside_forward": [
                "Sparse input conversion/quantization, channel padding and output dequantization/slicing",
                "TRT input binding, stream coordination, reusable output clone",
                "Deconvolution matrix layout, casts/quantization, row/channel padding, GEMM, scales, bias and reshape",
                "FP32 normalization, BEV reshape and branch concatenation"
            ],
            "offline_costs": "Fixed weights/weight scales and engine build once before inference; activation transforms stay in forward",
            "precision_scope": "26 weighted backbone operations; encoder/VFE and head remain FP32"
        }
        del wrapper
    for name in setup["sparse_ranges"]:
        a, b = (record["tiers"][tier]["sparse_geometry"][name] for tier in ("fp16", "int8"))
        for key in ("algorithm", "kernel", "stride", "padding", "dilation", "submanifold",
                    "logical_input_channels", "logical_output_channels"):
            if a[key] != b[key]:
                raise ValueError("Logical topology/algorithm disagreement: " + name + "/" + key)
    record.update(status="passed", finished_utc=datetime.now(timezone.utc).isoformat(),
                  elapsed_seconds=time.monotonic()-started,
                  comparison_policy="Same logical model/checkpoint, MaskImplicitGemm sparse family, paired TRT blocks and GEMM deconvolutions; precision-specific padding/tactics are real deployment costs")
    (args.output / "audit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"status": "passed", "tiers": list(record["tiers"]),
                      "training_frames_per_tier": 3, "sparse_algorithm": "MaskImplicitGemm"}), flush=True)


if __name__ == "__main__":
    main()
