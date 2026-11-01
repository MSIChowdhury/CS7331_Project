"""One steady frozen training frame of the native DSVT FP16/BF16 path after ten production warmups (W6).

Run through scripts/run_native_dsvt.py (explicit projections, fixed-order encoder) under Nsight Compute with
--nvtx-include 'regex:bmq_native_.*/'.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import torch
from src.data.kitti_manifest import sha256
from src.pipeline import fixed_order_dsvt, native_dsvt
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.dsvt import DSVTKitti
from src.pipeline.order_free_harness import OrderFreeStageHarness
from src.pipeline.stage_harness import validate_predictions

MANIFEST = Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--precision", choices=("fp16", "bf16"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not (native_dsvt.installed() and fixed_order_dsvt.installed()):
        raise RuntimeError("Run through scripts/run_native_dsvt.py")
    args.output.mkdir(parents=True)
    spec = next(s for s in CONFIGURATIONS if s["id"] == "dsvt_kitti")
    frame = json.loads(MANIFEST.read_text())["roles"]["calibration"][0]
    torch.set_num_threads(1); torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    wrapper = DSVTKitti(Path("data/kitti").resolve(), args.precision)
    raw = OrderFreeStageHarness(wrapper, "dsvt", "pytorch").load_frame(frame)
    with torch.inference_mode():
        for _ in range(10):
            wrapper.run(raw)
        torch.cuda.synchronize(); torch.cuda.profiler.start()
        try:
            predictions = wrapper.run(raw); torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        validate_predictions(predictions, len(wrapper.config.CLASS_NAMES), 7)
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": "passed",
              "configuration": spec["id"], "pipeline": "dsvt", "dataset": "kitti", "precision": args.precision,
              "backend": "pytorch", "frame": frame, "frame_role": "frozen training calibration identity",
              "warmup_calls": 10, "checkpoint_sha256": spec["checkpoint_sha256"],
              "manifest_sha256": sha256(MANIFEST), "operators": wrapper.native_operators,
              "implementation_sha256": {name: sha256(Path(name)) for name in (
                  "scripts/capture_native_dsvt.py", "src/pipeline/dsvt.py", *native_dsvt.SOURCES,
                  *fixed_order_dsvt.SOURCES)},
              "finite_predictions": True, "study_results": False, "phase_b_ready": False,
              "latency": "not benchmarked", "scope": "One frozen real training frame; shape/tactic generalization not established"}
    (args.output / "capture.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
