"""W3a (STATUS 2026-11-21): which PointPillars convolution block causes the INT8 accuracy collapse.

Diagnostic only, never a study tier. Builds the frozen INT8 family (pointpillars_gemm_from_setup) and swaps the FP16
TensorRT engine of the same family in for chosen blocks; scores full validation with the same native protocol as
scripts/evaluate_pointpillars_gemm_backend.py. No recipe or scale is chosen from these results.
  python -m scripts.diagnose_pp_int8_blocks --setup SETUP --output DIR
"""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
import torch
from scripts.evaluate_native_kitti import verify_validation
from scripts.evaluate_kitti_baseline import strict_r11_3d
from src.data.kitti_manifest import sha256
from src.pipeline.pointpillars_gemm_backend import pointpillars_gemm_from_setup
from src.pipeline.tensorrt_backbone import TensorRTBackbone

# variant name -> (base precision, blocks whose engine is replaced by the family's FP16 engine)
VARIANTS = {"fp16": ("fp16", ()), "int8": ("int8", ()), "int8_fp16_block0": ("int8", (0,)),
            "int8_fp16_block1": ("int8", (1,)), "int8_fp16_block2": ("int8", (2,)),
            "int8_fp16_blocks012": ("int8", (0, 1, 2))}


def build(setup_path, setup, base, fp16_blocks, tuned=None):
    pipeline = pointpillars_gemm_from_setup(setup_path, base)
    for name, path in (tuned or {}).items():  # W3b: engines chosen by scripts/tune_pp_int8_scales.py
        if name == "downsample":
            pipeline.model.backbone_2d.downsample = TensorRTBackbone(Path(path))
        else:
            pipeline.model.backbone_2d.engines[int(name[-1])] = TensorRTBackbone(Path(path))
    for i in fp16_blocks:
        entry = setup["blocks"][i]["engines"]["fp16"]
        if sha256(Path(entry["engine_path"])) != entry["engine_sha256"]:
            raise ValueError("Frozen FP16 engine changed")
        pipeline.model.backbone_2d.engines[i] = TensorRTBackbone(Path(entry["engine_path"]))
    return pipeline


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setup", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS) + ["int8_tuned"])
    p.add_argument("--limit", type=int, help="smoke test only: first N validation frames")
    p.add_argument("--tuned", type=Path, help="W3b search.json: adds variant int8_tuned with its chosen engines")
    args = p.parse_args()
    tuned = None
    if args.tuned:
        tuned = json.loads(args.tuned.read_text())["chosen_engines"]
        VARIANTS["int8_tuned"] = ("int8", ())
        args.variants = [v for v in args.variants if v in ("fp16", "int8")] + ["int8_tuned"]
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    setup = json.loads(args.setup.read_text())
    kitti = setup["dataset"] == "kitti"
    manifest = json.loads(Path(setup["manifest_path"]).read_text())
    ids = (verify_validation(Path("data/kitti"), manifest, Path("/opt/OpenPCDet/data/kitti/ImageSets/val.txt"))[0]
           if kitti else manifest["roles"]["full_validation"])
    ids = ids[:args.limit] if args.limit else ids
    torch.set_num_threads(1); torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    record = {"kind": "pp_int8_block_diagnostic", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "dataset": setup["dataset"], "frames": len(ids), "setup": str(args.setup),
              "setup_sha256": sha256(args.setup), "script_sha256": sha256(Path(__file__)), "variants": {}}
    save = lambda: (args.output / "diagnostic.json").write_text(json.dumps(record, indent=2) + "\n")
    dataset = None
    for name in args.variants:
        if time.monotonic() - started > 3.8 * 3600:
            raise TimeoutError("Stopped before four hours")
        base, blocks = VARIANTS[name]
        pipeline = build(args.setup, setup, base, blocks, tuned if name == "int8_tuned" else None)
        if dataset is None:
            if kitti:
                from pcdet.datasets.kitti.kitti_dataset import KittiDataset
                dataset = KittiDataset(pipeline.config.DATA_CONFIG, pipeline.config.CLASS_NAMES, training=False,
                                       root_path=Path("data/kitti").resolve())
                with (args.output / "info_preparation.log").open("w") as stream, redirect_stdout(stream):
                    dataset.kitti_infos = dataset.get_infos(num_workers=8, has_label=True, count_inside_pts=False,
                                                            sample_id_list=ids)
            else:
                dataset = pipeline.dataset
        predictions = []
        with torch.inference_mode():
            for frame in ids:
                raw = pipeline.load_frame(frame)
                pred = pipeline.run(raw)
                meta = ({"frame_id": [frame], "calib": [raw["calib"]],
                         "image_shape": torch.from_numpy(np.array([raw["image_shape"]]))} if kitti else
                        {"frame_id": [frame], "metadata": [{"token": frame}]})
                predictions.extend(dataset.generate_prediction_dicts(meta, pred, pipeline.config.CLASS_NAMES))
        out = args.output / name; out.mkdir()
        kwargs = {} if kitti else {"output_path": out / "native_metrics"}
        text, metrics = dataset.evaluation(predictions, pipeline.config.CLASS_NAMES, **kwargs)
        (out / "native_evaluation.txt").write_text(text)
        if kitti:
            result = {"car_moderate_ap_r11": strict_r11_3d(text, "Car")["moderate"],
                      "map_moderate_r40": float(np.mean([metrics[f"{c}_3d/moderate_R40"] for c in pipeline.config.CLASS_NAMES]))}
        else:
            summary = json.loads((out / "native_metrics" / "metrics_summary.json").read_text())
            result = {"map": 100 * summary["mean_ap"], "nds": 100 * summary["nd_score"]}
        record["variants"][name] = {"base": base, "fp16_blocks": list(blocks), "detections":
                                    int(sum(len(p["score"]) for p in predictions)), **result}
        save()
        print(name, json.dumps(record["variants"][name]), flush=True)
        del pipeline; torch.cuda.empty_cache()
    loss_key = "car_moderate_ap_r11" if kitti else "map"
    fp16, int8 = record["variants"].get("fp16", {}).get(loss_key), record["variants"].get("int8", {}).get(loss_key)
    if fp16 is not None and int8 is not None:
        record["recovered_fraction"] = {n: (v[loss_key] - int8) / (fp16 - int8) for n, v in record["variants"].items()}
    record["elapsed_seconds"] = time.monotonic() - started
    save()
    print(json.dumps(record.get("recovered_fraction")), flush=True)


if __name__ == "__main__":
    main()
