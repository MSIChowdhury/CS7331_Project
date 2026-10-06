"""Capture actual matched SECOND FP16 arithmetic without modifying deployment."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import torch
from src.data.kitti_manifest import frame_paths, sha256, verify_files
from src.pipeline.second_matched_backend import SecondMatchedGemmBackend, SparseFp16Boundary
from src.pipeline.stage_harness import validate_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    setup = json.loads(args.setup.read_text())
    manifest_path = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if sha256(manifest_path) != setup["manifest_sha256"]:
        raise ValueError("Manifest changed")
    frame = setup["calibration_ids"][0]
    files = [row for row in manifest["files"] if row["path"] in set(frame_paths(frame))]
    if len(files) != 4 or verify_files(Path("data/kitti"), files)["status"] != "passed":
        raise ValueError("Frozen capture input changed")
    torch.set_num_threads(1)
    torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    wrapper = SecondMatchedGemmBackend(Path("data/kitti").resolve(), "fp16", args.setup)
    raw = wrapper.load_frame(frame)
    boundaries = {name: module for name, module in wrapper.model.backbone_3d.named_modules()
                  if isinstance(module, SparseFp16Boundary)}
    if set(boundaries) != set(setup["sparse_ranges"]):
        raise ValueError("Twelve matched sparse adapters required")
    hooks = []
    with torch.inference_mode():
        for _ in range(10):
            wrapper.run(raw)
        torch.cuda.synchronize()
        # Labels are diagnostic only; no numerical or reference calculation is
        # inserted, and all hooks are removed before any production use.
        try:
            for name, module in boundaries.items():
                def push(_, __, label="bmq_second_sparse_fp16:" + name):
                    torch.cuda.nvtx.range_push(label)
                def pop(_, __, ___):
                    torch.cuda.nvtx.range_pop()
                hooks.append(module.register_forward_pre_hook(push))
                hooks.append(module.register_forward_hook(pop, always_call=True))
            torch.cuda.profiler.start()
            try:
                predictions = wrapper.run(raw)
                torch.cuda.synchronize()
            finally:
                torch.cuda.profiler.stop()
        finally:
            for hook in hooks:
                hook.remove()
        validate_predictions(predictions, len(wrapper.config.CLASS_NAMES))
    if any(module._forward_pre_hooks or module._forward_hooks for module in boundaries.values()):
        raise ValueError("Capture hooks leaked into production")
    implementation = dict(setup["implementation_sha256"])
    for path in (Path(__file__), Path("src/pipeline/second_matched_backend.py")):
        implementation[str(path)] = sha256(path)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
        "pipeline": "second", "dataset": "kitti", "precision": "fp16",
        "factory": "SecondMatchedGemmBackend", "frame": frame,
        "setup_sha256": sha256(args.setup), "manifest_sha256": sha256(manifest_path),
        "implementation_sha256": implementation, "warmup_calls": 10,
        "capture_hooks_removed": True, "finite_predictions": True,
        "sparse_layers": list(boundaries), "normalization": wrapper.report["normalization"],
        "study_results": False, "latency": "not benchmarked",
        "scope": "One steady frozen training frame, actual matched baseline; diagnostic NVTX labels only"
    }
    (args.output / "capture.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
