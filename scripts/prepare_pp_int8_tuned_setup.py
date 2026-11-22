"""Tuned PointPillars INT8 setup (STATUS 2026-11-22, Sameer approved re-registration).

Copies the frozen matched FP16/INT8 setup (`2026-10-05-pp-<dataset>-gemm-int8/setup.json`) and replaces each INT8
TensorRT engine with the W3b-ext engine chosen by scripts/tune_pp_int8_scales.py (same ONNX, same 100 frozen training
calibration frames; activation scales x alpha selected on training-split frames only). FP16 engines, deconvolution
GEMMs and their scales are unchanged. Engine inspector and convolution coverage are regenerated; the production/stage
equivalence checks are re-run for both tiers exactly as scripts/prepare_pointpillars_gemm_backend.py runs them.
  python -m scripts.prepare_pp_int8_tuned_setup --dataset kitti --search SEARCH_JSON --output DIR
"""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import tensorrt as trt
import torch
from scripts.check_backbone_precision import convolution_coverage
from scripts.tune_pp_int8_scales import build_engine, scaled_cache
from src.data.kitti_manifest import sha256
from src.pipeline.pointpillars_gemm_backend import pointpillars_gemm_from_setup
from src.pipeline.stage_harness import StageHarness, validate_predictions
from src.pipeline.tensorrt_backbone import TensorRTBackbone


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("kitti", "nuscenes"), required=True)
    p.add_argument("--search", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path(f"experiments/phase_a_setup/2026-10-05-pp-{args.dataset}-gemm-int8/setup.json")
    original = json.loads(source.read_text())
    search = json.loads(args.search.read_text())
    if search["dataset"] != args.dataset or set(search["chosen_engines"]) != (
            {"block0", "block_1", "block_2"} | ({"downsample"} if args.dataset == "nuscenes" else set())):
        raise ValueError("A complete W3b-ext search for this dataset is required")
    record = copy.deepcopy(original)
    record.update(timestamp_utc=datetime.now(timezone.utc).isoformat(), status="running",
                  int8_calibration={"recipe": "TensorRT entropy calibration, every activation scale of each engine "
                                              "multiplied by one alpha (W3b-ext)",
                                    "alphas": search["chosen"], "selection": "training-split controller_train frames "
                                    "outside the 100 calibration frames, labels of the training split; held-out "
                                    "frames never used", "search": {"path": str(args.search), "sha256": sha256(args.search)},
                                    "source_setup": {"path": str(source), "sha256": sha256(source)}})
    record["linked_evidence_sha256"] = {**original["linked_evidence_sha256"], str(source): sha256(source),
                                        str(args.search): sha256(args.search)}
    record["implementation_sha256"] = {**original["implementation_sha256"],
                                       "scripts/prepare_pp_int8_tuned_setup.py": sha256(Path(__file__)),
                                       "scripts/tune_pp_int8_scales.py": sha256(Path("scripts/tune_pp_int8_scales.py"))}
    record["pipeline_checks"] = {}
    entries = {f"block{'_' if i else ''}{i}": record["blocks"][i] for i in range(3)}
    if args.dataset == "nuscenes":
        entries["downsample"] = record["downsample"]
    for name, entry in entries.items():
        tier = args.output / name / "int8"
        tier.mkdir(parents=True)
        engine = tier / "backbone_int8.engine"
        # Rebuild with detailed profiling verbosity (the inspector needs layer types) from the same scaled cache, and
        # require outputs bitwise equal to the engine that passed full validation, on 3 calibration inputs.
        cache = Path(f"experiments/phase_a_setup/2026-10-07-pp-{args.dataset}-{name}-quantization/cache/calibration.cache")
        onnx = Path(entry["engines"]["int8"]["engine_path"]).parents[2] / "cache" / "block.onnx"
        build_engine(onnx, scaled_cache(cache.read_text(), search["chosen"][name]), engine, detailed=True)
        adapter, validated = TensorRTBackbone(engine), TensorRTBackbone(Path(search["chosen_engines"][name]))
        inputs = sorted(entry["calibration_input_sha256"])[:3]  # this engine's own frozen calibration inputs
        if len(inputs) != 3 or not all(torch.equal(adapter(torch.from_numpy(np.load(x)).cuda()),
                                                   validated(torch.from_numpy(np.load(x)).cuda())) for x in inputs):
            raise ValueError(f"{name}: detailed rebuild differs from the validated engine")
        details = json.loads(adapter.engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
        inspector = tier / "layers.json"
        inspector.write_text(json.dumps(details, indent=2) + "\n")
        coverage = convolution_coverage(details, "int8")
        if coverage != entry["engines"]["int8"]["coverage"]:
            raise ValueError(f"{name}: INT8 coverage differs from the frozen engine")
        entry["engines"]["int8"] = {"engine_path": str(engine), "engine_sha256": sha256(engine),
                                    "inspector_path": str(inspector), "inspector_sha256": sha256(inspector),
                                    "coverage": coverage, "alpha": search["chosen"][name],
                                    "bitwise_equal_to_validated": {"engine": search["chosen_engines"][name],
                                                                   "inputs": inputs}}
        del adapter
    setup_path = args.output / "setup.json"
    save = lambda: setup_path.write_text(json.dumps(record, indent=2) + "\n")
    record["status"] = "passed"
    save()  # the factory requires a passed record; checks below fail the run if any differs
    ids = record["calibration_ids"]
    torch.set_num_threads(1); torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    try:
        checks(args, record, setup_path, ids)
    except Exception:
        record["status"] = "blocked"  # never leave a passed record behind a failed check
        save()
        raise
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save()
    print(json.dumps({"status": record["status"], "setup": str(setup_path), "sha256": sha256(setup_path)}), flush=True)


def checks(args, record, setup_path, ids):
    with torch.inference_mode():
        for precision in ("fp16", "int8"):
            deployed = pointpillars_gemm_from_setup(setup_path, precision)
            harness = StageHarness(deployed, "pointpillars", "TRT-blocks/GEMM-deblocks")
            record["pipeline_checks"][precision] = []
            for frame in ids[:2]:
                raw = deployed.load_frame(frame) if args.dataset == "kitti" else deployed.load_calibration_frame(frame)
                cached, _, n = harness.check_frame(raw)
                native, _ = deployed.model(deployed.pillarize(raw))
                for left, right in zip(native, cached["head_nms"]):
                    for key in ("pred_labels", "pred_boxes", "pred_scores"):
                        torch.testing.assert_close(left[key], right[key], rtol=0 if key == "pred_labels" else 1e-5,
                                                   atol=0 if key == "pred_labels" else 1e-6)
                harness.remove_diagnostics()
                validate_predictions(native, len(deployed.config.CLASS_NAMES), 9 if args.dataset == "nuscenes" else 7)
                record["pipeline_checks"][precision].append({
                    "frame": frame, "status": "passed", "actual_openpcdet_forward_equivalent": True,
                    "all_stage_ablations_equivalent": True, "isolated_nms_equivalent": True,
                    "diagnostic_hooks_removed": not deployed.validation_hooks, "detections": n,
                    "numerical_check": harness.validation})
            del deployed, harness


if __name__ == "__main__":
    main()  # on any failure the run exits non-zero; see guard in main

