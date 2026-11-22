"""W3b (STATUS 2026-11-21): block-targeted INT8 activation-scale search for the PointPillars INT8 family.

Per engine (block 0/1/2, nuScenes downsample), every activation scale of the October-reconstructed TensorRT entropy
cache is multiplied by one alpha and the engine is rebuilt from that cache (weights unchanged). Candidates are scored
on training-split selection frames only (controller_train minus the 100 calibration frames), with labels; held-out
frames are never used. Stage 1 tunes block 1; stage 2 (when stage 1 misses the bar) does one coordinate-descent pass
over blocks 1, 0, 2 (and downsample). Rule: best selection score; ties within 0.5 go to the alpha nearest 1.
  python -m scripts.tune_pp_int8_scales --dataset kitti --output DIR [--stage2]
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
import numpy as np
import tensorrt as trt
import torch
from scripts.evaluate_kitti_baseline import strict_r11_3d
from scripts.score_transfer_accuracy import nuscenes_scorer, openpcdet_config
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.pointpillars_gemm_backend import pointpillars_gemm_from_setup
from src.pipeline.tensorrt_backbone import TensorRTBackbone

ALPHAS = (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0)
BAR = {"kitti": 77.3253 - 3.0, "nuscenes": 44.669870186438 - 5.0}  # FP16 full validation (W3a) minus the margin
ENGINES = {"kitti": ("block0", "block_1", "block_2"), "nuscenes": ("block0", "block_1", "block_2", "downsample")}


class CacheCalibrator(trt.IInt8EntropyCalibrator2):
    """Hands TensorRT a fixed calibration cache; never calibrates."""
    def __init__(self, cache):
        super().__init__()
        self.cache = cache

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        return None

    def read_calibration_cache(self):
        return self.cache

    def write_calibration_cache(self, cache):
        pass


def scaled_cache(text, alpha):
    lines = text.splitlines()
    out = [lines[0]]
    for line in lines[1:]:
        name, encoded = line.rsplit(": ", 1)
        scale = struct.unpack(">f", bytes.fromhex(encoded))[0] * alpha
        out.append(f"{name}: {struct.pack('>f', scale).hex()}")
    return ("\n".join(out) + "\n").encode()


def build_engine(onnx_path, cache, path, detailed=False):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise ValueError("ONNX parsing failed")
    config = builder.create_builder_config()  # same flags as the original build (prepare_native_pointpillars)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_flag(trt.BuilderFlag.FP16); config.set_flag(trt.BuilderFlag.INT8)
    if detailed:  # layer types in the inspector (convolution coverage); same scales and flags
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    calibrator = CacheCalibrator(cache); config.int8_calibrator = calibrator
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("engine build failed")
    path.write_bytes(bytes(serialized))
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("kitti", "nuscenes"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage2", action="store_true", help="force stage 2 even if stage 1 meets the bar")
    p.add_argument("--alphas", type=float, nargs="+", help="W3b-ext: alpha grid for a stage-2 pass")
    p.add_argument("--init", type=Path, help="W3b-ext: start from the engines chosen in this search.json")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    setup_path = Path(f"experiments/phase_a_setup/2026-10-05-pp-{args.dataset}-gemm-int8/setup.json")
    setup = json.loads(setup_path.read_text())
    manifest = json.loads(Path(setup["manifest_path"]).read_text())
    calibration = set(manifest["roles"]["calibration"])
    frames = [f for f in manifest["roles"]["controller_train"] if f not in calibration]
    torch.set_num_threads(1); torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    pipeline = pointpillars_gemm_from_setup(setup_path, "int8")
    backbone = pipeline.model.backbone_2d
    spec = next(s for s in CONFIGURATIONS if s["id"] == "pointpillars_" + args.dataset)
    cfg = openpcdet_config(spec)
    kitti = args.dataset == "kitti"
    if kitti:
        from pcdet.datasets.kitti.kitti_dataset import KittiDataset
        dataset = KittiDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=Path("data/kitti").resolve())
        dataset.kitti_infos = dataset.get_infos(num_workers=8, has_label=True, count_inside_pts=False, sample_id_list=frames)
        load = pipeline.load_frame
        def score(preds):
            text, _ = dataset.evaluation(preds, cfg.CLASS_NAMES)
            return strict_r11_3d(text, "Car")["moderate"]
    else:
        dataset = pipeline.dataset
        scorer = nuscenes_scorer(cfg, frames, setup["manifest_path"])
        load = pipeline.load_training_frame
        score = lambda preds: scorer(preds)["map"] if any(len(p["score"]) for p in preds) else 0.0  # no boxes: 0 mAP
    raws = [load(f) for f in frames]  # disk I/O once

    def evaluate():
        preds = []
        with torch.inference_mode():
            for frame, raw in zip(frames, raws):
                pred = pipeline.run(raw)
                meta = ({"frame_id": [frame], "calib": [raw["calib"]],
                         "image_shape": torch.from_numpy(np.array([raw["image_shape"]]))} if kitti else
                        {"frame_id": [frame], "metadata": [{"token": frame}]})
                preds.extend(dataset.generate_prediction_dicts(meta, pred, cfg.CLASS_NAMES))
        return score(preds)

    def engine_dir(name):
        if name == "downsample":
            return Path(f"experiments/phase_a_setup/2026-10-05-pp-{args.dataset}-gemm-int8/downsample")
        index = int(name[-1])
        return Path(f"experiments/phase_a_setup/2026-10-05-pp-{args.dataset}-gemm-int8/block_{index}")

    def install(name, path):
        engine = TensorRTBackbone(path)
        if name == "downsample":
            backbone.downsample = engine
        else:
            backbone.engines[int(name[-1])] = engine
        return engine

    record = {"kind": "pp_int8_scale_search", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "dataset": args.dataset, "selection_frames": frames, "alphas": list(args.alphas or ALPHAS), "bar": BAR[args.dataset],
              "script_sha256": sha256(Path(__file__)), "setup_sha256": sha256(setup_path), "positive_control": {},
              "candidates": [], "chosen": {}}
    save = lambda: (args.output / "search.json").write_text(json.dumps(record, indent=2) + "\n")
    caches = {}
    for name in ENGINES[args.dataset]:
        source = Path(f"experiments/phase_a_setup/2026-10-07-pp-{args.dataset}-{name}-quantization/cache/calibration.cache")
        caches[name] = source.read_text()
        # positive control: alpha=1 rebuilt from the cache reproduces the frozen native engine exactly
        rebuilt = build_engine(engine_dir(name) / "cache" / "block.onnx", scaled_cache(caches[name], 1.0),
                               args.output / f"{name}_control.engine")
        entry = setup["downsample"] if name == "downsample" else setup["blocks"][int(name[-1])]
        native = TensorRTBackbone(Path(entry["engines"]["int8"]["engine_path"]))
        # each engine's calibration inputs: block 0 reads the encoder output, the others read the previous INT8 block
        source_dir = {"block0": Path(f"experiments/phase_a_setup/2026-10-04-pp-{args.dataset}-native-calibrated/cache"),
                      "block_1": engine_dir("block0") / "cache", "downsample": engine_dir("block0") / "cache",
                      "block_2": engine_dir("block_1") / "cache"}[name]
        inputs = sorted(source_dir.glob("calibration_*.npy" if name == "block0" else "output_*.npy"))[:3]
        control = TensorRTBackbone(rebuilt)
        exact = all(torch.equal(control(torch.from_numpy(np.load(x)).cuda()), native(torch.from_numpy(np.load(x)).cuda()))
                    for x in inputs)
        record["positive_control"][name] = {"inputs": [str(x) for x in inputs], "bitwise_equal": exact}
        save()
        if not exact or len(inputs) != 3:
            raise RuntimeError(f"{name}: alpha=1 rebuild does not reproduce the native engine")
    baseline = evaluate()
    record["baseline_int8_selection_score"] = baseline
    print("baseline", baseline, flush=True)

    def search(name, stage):
        scores = {}
        for alpha in (args.alphas or ALPHAS):
            path = build_engine(engine_dir(name) / "cache" / "block.onnx", scaled_cache(caches[name], alpha),
                                args.output / f"{stage}_{name}_alpha{alpha}.engine")
            install(name, path)
            scores[alpha] = evaluate()
            record["candidates"].append({"stage": stage, "engine": name, "alpha": alpha, "score": scores[alpha],
                                         "context": dict(record["chosen"])})
            save(); print(stage, name, alpha, round(scores[alpha], 3), flush=True)
        top = max(scores.values())  # ties within 0.5 of the best go to the alpha nearest 1
        alpha = min((a for a, v in scores.items() if v >= top - 0.5), key=lambda a: abs(math.log(a)))
        best = (alpha, scores[alpha])
        record["chosen"][name] = alpha
        install(name, args.output / f"{stage}_{name}_alpha{alpha}.engine")
        record.setdefault("chosen_engines", {})[name] = str(args.output / f"{stage}_{name}_alpha{alpha}.engine")
        record["chosen"][name] = best[0]
        return best

    if args.init:  # W3b-ext: no stage 1; install the earlier choice, then one pass over the wider grid
        prior = json.loads(args.init.read_text())
        for name, path in prior["chosen_engines"].items():
            install(name, Path(path))
        record["chosen"], record["chosen_engines"], record["init"] = dict(prior["chosen"]), dict(prior["chosen_engines"]), str(args.init)
        record["init_selection_score"] = evaluate()
        best = (None, record["init_selection_score"])
    else:
        best = search("block_1", 1)
        record["stage1"] = {"alpha": best[0], "score": best[1]}
    if args.init or best[1] < BAR[args.dataset] or args.stage2:
        for name in ("block_1", "block0", "block_2") + (("downsample",) if args.dataset == "nuscenes" else ()):
            best = search(name, 2)
        record["stage2"] = {"chosen": dict(record["chosen"]), "score": best[1]}
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save()
    print(json.dumps(record["chosen"]), flush=True)


if __name__ == "__main__":
    main()
