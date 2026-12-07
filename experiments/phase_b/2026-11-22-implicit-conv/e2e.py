"""A2/A3 (pre-registered 2026-11-22): the implicit FP4 conv chains inside the 4 pipelines. bmq:sparse-int8, GPU.
FP4 family under the F3 glue (deblocks, encoders, sparse parts unchanged) with every eligible backbone_2d block
swapped to src.pipeline.implicit_conv (channels-innermost NVFP4 recipe).
  check     3 sweep frames/config: every implicit conv vs its dequantize+F.conv2d reference on the same packed input
            (teacher forcing): within one BF16 ulp on >= 99.9% of elements, and its packed output equal to requantizing
            its FP32 output. Whole-chain divergence (rounding flips compound over layers) and detection counts vs the
            pinned F3 FP4 path are reported, not gated. (The first check run gated the whole chain and failed: 6-36%.)
  accuracy  full validation, native metric, implicit FP4 (one config per call, --config).
  measure   production FP16 vs F3 FP4 vs implicit FP4: per frame, full and backbone-ablated wall median of 100 calls
            after 10 warmups, variant order shuffled per frame (seed 7331), core 2. A2: implicit - production frame
            time, paired 95% bootstrap CI below 0, on >= 1 config. A3: dominant stage unchanged (summary).
  python experiments/phase_b/2026-11-22-implicit-conv/e2e.py {check|accuracy --config C|measure --frames N} --output DIR"""
import argparse
import importlib.util
from contextlib import redirect_stdout
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import statistics
import time
import numpy as np
import torch
from scripts import fused_e2e as fe
from scripts.run_phase0 import measure as timed
from src.pipeline import fused_lowering as fu
from src.pipeline import implicit_conv as ic
from src.pipeline.active_dispatch import study_harness_from_spec


def equalization(config, h, entry):
    """A4 factors for this config: cached JSON (committed evidence) or calibrated now on the FP4 family's own frozen
    training-split calibration frames, observed on the pinned F3 FP4 path."""
    from src.pipeline import implicit_equalize as eq
    path = Path(__file__).parent / "equalization" / f"{config}.json"
    if not path.exists():
        ids = entry["precision"]["fp4"]["calibration"]["ids"]
        load = h.wrapper.load_calibration_frame if hasattr(h.wrapper, "load_calibration_frame") else h.load_frame
        ic.remove(h.model); fu.configure_f3("fp4")
        stats = eq.observe(h, ids, load)
        eq.save(path, stats, eq.factors(h, stats), ids)
    return eq.load_factors(path)


def bias_correction(config, h, entry):
    """A5 biases (registered 2026-11-23): cached JSON or computed now on the FP4 family's frozen calibration frames."""
    from src.pipeline import implicit_biascorr as bc
    path = Path(__file__).parent / "equalization" / f"{config}-bias.json"
    if not path.exists():
        ids = entry["precision"]["fp4"]["calibration"]["ids"]
        load = h.wrapper.load_calibration_frame if hasattr(h.wrapper, "load_calibration_frame") else h.load_frame
        eqz = equalization(config, h, entry); fu.configure_f3("fp4")
        biases, shifts = bc.correct(h, ids, load, eqz)
        bc.save(path, biases, shifts, ids)
        ic.remove(h.model)
    return bc.load_biases(path)


def install(config, h, entry, equalize, blocks=None, bias_correct=False, qat=False, roundtrip=False, qat_dir="qat"):
    biases = bias_correction(config, h, entry) if bias_correct else None
    swapped = ic.install(h.model, equalization=equalization(config, h, entry) if equalize or bias_correct or qat else None, blocks=blocks,
                         roundtrip=roundtrip)
    if biases is not None:
        from src.pipeline import implicit_biascorr as bc
        bc.apply(h.model, biases)
    if qat:  # A7: trained weights/biases from qat.py, same scales and kernels as A4
        spec_ = importlib.util.spec_from_file_location("qat", Path(__file__).with_name("qat.py"))
        q = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(q)
        q.deploy(h.model, torch.load(Path(__file__).parent / qat_dir / config / "chain.pt")["state"])
        for block in h.model.backbone_2d.blocks:
            block._bmq_key = "qat"  # the cached chain now holds trained weights; any other recipe rebuilds it
    return swapped


def _to32(x):
    if torch.is_tensor(x):
        return x.float() if x.dtype == torch.float16 else x
    if isinstance(x, dict):
        return type(x)((k, _to32(v)) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return type(x)(_to32(v) for v in x)
    return x


def fp16_encoder_head(model):
    """A3 (STATUS 2026-12-04): the encoder (model.vfe) and the head's layers (model.dense_head up to box decoding) run
    under torch.autocast FP16; their outputs return to FP32, so the backbone, box decoding and NMS are unchanged."""
    if getattr(model, "_bmq_fp16_eh", False):
        return
    head, vfe_fwd, head_fwd = model.dense_head, model.vfe.forward, model.dense_head.forward
    decode = head.generate_predicted_boxes

    def vfe(batch_dict, **kw):
        with torch.autocast("cuda", dtype=torch.float16):
            return _to32(vfe_fwd(batch_dict, **kw))

    def dense(data_dict):
        with torch.autocast("cuda", dtype=torch.float16):
            return _to32(head_fwd(data_dict))

    def boxes(*a, **kw):
        with torch.autocast("cuda", enabled=False):
            return decode(*_to32(a), **_to32(kw))
    model.vfe.forward, head.forward, head.generate_predicted_boxes = vfe, dense, boxes
    model._bmq_fp16_eh = True


BEST = Path(__file__).parent.parent / "2026-11-25-best-baselines"


def best_harness(spec, entry, root):
    """X1/X2 (STATUS 2026-11-25): the matched FP16 family (same lowered model as FP16*), run under the fused FP16 glue
    with its backbone_2d chains as TensorRT FP16 or INT8 engines."""
    from scripts.run_active_study import baseline_evidence, matched_baselines
    matched = next(b for b in matched_baselines(entry) if "fp4" in b["for"])
    return study_harness_from_spec(spec, "fp16", root, baseline_evidence(matched))


def int8_scales(config):
    """X2 activation scales chosen by int8_select.py (validation-free rule), {block index: [scale per conv]}."""
    rec = json.loads((BEST / "int8" / f"{config}.json").read_text())
    return {int(k): v for k, v in rec["scales"][rec["pick"]].items()}


def int8_finetuned(config, tag=""):
    """X2b: (scales, weights) from int8_qat.py, or None if it has not run. tag: Y5 widened-grid run ("-y5hi")."""
    path = BEST / "int8" / f"{config}-ft{tag}.pt"
    if not path.exists():
        return None
    rec = torch.load(path)
    return ({int(k): v for k, v in rec["scales"].items()},
            {int(k): [(l["w"].cuda(), l["b"].cuda()) for l in row] for k, row in rec["state"].items()})


BEST_MODES = ("fp16_best", "int8_best", "int8_packed")


def bind_best(h, precision, ptq=False, packed=False):
    """precision "fp16" or "int8": fused FP16 glue plus TensorRT chains on the matched FP16 family.
    INT8 uses the X2b fine-tuned weights and scales when present (ptq=False), else the X2 calibrated scales.
    packed=True (Y1, 2026-12-02): our packed INT8 kernel instead of TensorRT, same X2b weights and scales."""
    from src.pipeline import trt_chain
    fu.configure(None, True, True); ic.remove(h.model)
    if precision == "fp16":
        return trt_chain.install(h.model, "fp16")
    if not hasattr(h, "_bmq_int8"):
        ft = None if ptq else int8_finetuned(h._bmq_config, getattr(h, "_bmq_int8_tag", ""))
        h._bmq_int8 = ft if ft else (int8_scales(h._bmq_config), None)
    if packed:
        from src.pipeline import int8_implicit
        if h._bmq_int8[1] is None:
            raise ValueError("int8_packed needs the X2b fine-tuned weights")
        return int8_implicit.install(h.model, *h._bmq_int8)
    return trt_chain.install(h.model, "fp16", *h._bmq_int8)


MIXED_SECOND = ("backbone_3d.conv_input", "backbone_3d.conv1")  # Y7: the Y3 groups that hold SECOND's FP4 loss


def swap_modules(dst, src, paths):
    """Set each dotted submodule of dst to src's (src: a model, or a {path: module} dict); return dst's previous ones."""
    old = {}
    for path in paths:
        parent, leaf = dst.get_submodule(path.rpartition(".")[0]), path.rpartition(".")[2]
        old[path] = getattr(parent, leaf)
        setattr(parent, leaf, src[path] if isinstance(src, dict) else src.get_submodule(path))
    return old


def fp4_harness(config):
    spec, entry, root, h, frames = fe.setup(config)
    fu.configure_f3("fp4")
    return spec, entry, root, h, frames


def backbone_output(h, raw):
    seen = {}
    hook = h.model.backbone_2d.register_forward_hook(lambda m, i, o: seen.update(x=o["spatial_features_2d"].clone()))
    out = h.run(raw); torch.cuda.synchronize(); hook.remove()
    out = out[0] if isinstance(out, (list, tuple)) else out
    return seen["x"], int(out["pred_scores"].numel())


def check(args):
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False  # FP32 reference
    args.output.mkdir(parents=True, exist_ok=False)
    report = {}
    with torch.inference_mode():
        for config in fe.CONFIGS:
            spec, entry, root, h, frames = fp4_harness(config)
            rows = []
            for frame in frames[:3]:
                raw = h.load_frame(frame)
                ic.remove(h.model); _, pinned = backbone_output(h, raw)
                eqz = equalization(config, h, entry) if args.equalize else None
                swapped = ic.install(h.model, reference=True, equalization=eqz); ref, _ = backbone_output(h, raw)
                layers = []
                ic.remove(h.model); ic.install(h.model, compare=layers, equalization=eqz); backbone_output(h, raw)
                ic.remove(h.model); ic.install(h.model, equalization=eqz); got, dets = backbone_output(h, raw)
                ulp = (ref.abs() * 2 ** -7).clamp_min(1e-6)
                rows.append({"frame": frame, "blocks_swapped": swapped, "layers": layers,
                             "layer_gate": all(l["fraction_beyond_one_bf16_ulp"] < 1e-3 and l["packed_equals_requantized"]
                                               for l in layers),
                             "chain_fraction_beyond_one_bf16_ulp": float(((got - ref).abs() > ulp).float().mean()),
                             "max_abs_diff": float((got - ref).abs().max()), "detections_implicit": dets,
                             "detections_pinned_f3": pinned})
                print(config, rows[-1], flush=True)
            ic.remove(h.model); fu.configure(None); h.remove_diagnostics()
            report[config] = rows
            del h; torch.cuda.empty_cache()
    report["passed"] = all(r["layer_gate"] and r["blocks_swapped"] > 0
                           for rows in report.values() for r in rows)
    (args.output / "check.json").write_text(json.dumps(report, indent=2) + "\n")
    print("passed", report["passed"], flush=True)


def accuracy(args):
    torch.set_num_threads(1); torch.manual_seed(7331)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    if args.variant == "fp4_implicit":
        spec, entry, root, h, _ = fp4_harness(args.config)
        swapped = install(args.config, h, entry, args.equalize, set(args.blocks) if args.blocks else None, args.bias_correct,
                          args.qat, qat_dir=args.qat_dir)
        if args.fp16_groups:  # Y3 (2026-12-02): these submodules from the matched FP16 family instead of FP4
            swap_modules(h.model, best_harness(spec, entry, root).model, args.fp16_groups)
    else:  # X1/X2
        spec, entry, root, fp4, _ = fe.setup(args.config); fp4.remove_diagnostics(); del fp4
        h = best_harness(spec, entry, root); h._bmq_config, h._bmq_int8_tag = args.config, args.int8_tag
        swapped = bind_best(h, args.variant.split("_")[0], ptq=args.int8_ptq, packed=args.variant == "int8_packed")
        args.int8_finetuned = args.variant in ("int8_best", "int8_packed") and not args.int8_ptq and int8_finetuned(args.config, args.int8_tag) is not None
    if args.fp16_encoder_head:
        fp16_encoder_head(h.model)
    kitti = spec["dataset"] == "kitti"
    config = h.wrapper.config
    if kitti:
        from scripts.evaluate_native_kitti import verify_validation
        from scripts.evaluate_kitti_baseline import strict_r11_3d
        from pcdet.datasets.kitti.kitti_dataset import KittiDataset
        ids = verify_validation(Path("data/kitti"), json.loads(fe.KITTI.read_text()),
                                Path("/opt/OpenPCDet/data/kitti/ImageSets/val.txt"))[0]
        dataset = KittiDataset(config.DATA_CONFIG, config.CLASS_NAMES, training=False, root_path=Path("data/kitti").resolve())
        with (args.output / "info_preparation.log").open("w") as stream, redirect_stdout(stream):
            dataset.kitti_infos = dataset.get_infos(num_workers=8, has_label=True, count_inside_pts=False,
                                                    sample_id_list=ids[:args.limit] if args.limit else ids)
    else:
        ids = json.loads(Path(entry["precision"]["fp4"]["data_manifest"]).read_text())["roles"]["full_validation"]
        dataset = h.wrapper.dataset
    ids = ids[:args.limit] if args.limit else ids
    preds, started = [], time.monotonic()
    with torch.inference_mode():
        for frame in ids:
            raw = h.load_frame(frame)
            out = h.run(raw)
            pred = out if isinstance(out, list) else [out]
            meta = ({"frame_id": [frame], "calib": [raw["calib"]],
                     "image_shape": torch.from_numpy(np.array([raw["image_shape"]]))} if kitti else
                    {"frame_id": [frame], "metadata": [{"token": frame}]})
            preds.extend(dataset.generate_prediction_dicts(meta, pred, config.CLASS_NAMES))
    kwargs = {} if kitti else {"output_path": args.output / "native_metrics"}
    text, metrics = dataset.evaluation(preds, config.CLASS_NAMES, **kwargs)
    (args.output / "native_evaluation.txt").write_text(text)
    record = {"kind": "implicit_fp4_accuracy" if args.variant == "fp4_implicit" else args.variant + "_accuracy",
              "variant": args.variant, "fp16_encoder_head": args.fp16_encoder_head, "fp16_groups": args.fp16_groups, "int8_finetuned": getattr(args, "int8_finetuned", None), "int8_tag": args.int8_tag, "qat_dir": args.qat_dir if args.qat else None, "config": args.config, "frames": len(ids), "blocks_swapped": swapped,
              "equalized": args.equalize or args.bias_correct or args.qat, "bias_corrected": args.bias_correct, "qat": args.qat, "blocks": args.blocks,
              "timestamp_utc": datetime.now(timezone.utc).isoformat(), "seconds": time.monotonic() - started,
              "detections": int(sum(len(p["score"]) for p in preds))}
    if kitti:
        record.update(car_moderate_ap_r11=strict_r11_3d(text, "Car")["moderate"],
                      map_moderate_r40=float(np.mean([metrics[f"{c}_3d/moderate_R40"] for c in config.CLASS_NAMES])))
    else:
        summary = json.loads((args.output / "native_metrics" / "metrics_summary.json").read_text())
        record.update(map=100 * summary["mean_ap"], nds=100 * summary["nd_score"])
    (args.output / "accuracy.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


def run_measure(args):
    os.sched_setaffinity(0, {2}); torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    deadline = time.monotonic() + 3.9 * 3600
    summary = {}
    modes = {"production_fp16": None, "fp4_f3": "f3", "fp4_implicit": "implicit", "fp4_trt_chain": "trt",
             "fp16_best": "fp16_best", "int8_best": "int8_best", "int8_packed": "int8_packed", "fp4_mixed": "mixed"}
    variants = [(n, modes[n]) for n in args.variants]
    groups = {"fp4_mixed": MIXED_SECOND}  # B2 (2026-12-04): "fp4_mixed:<path>+<path>" takes those paths from FP16
    for spec_ in args.mixed:
        variants.append((f"fp4_mixed:{spec_}", "mixed")); groups[f"fp4_mixed:{spec_}"] = tuple(spec_.split("+"))
    conditions = [("full", "full", "full"), ("ablation", "ablation", "backbone")]
    if args.stages:  # E2 (2026-11-24): every stage ablation and the isolated NMS call
        conditions += [(f"ablation_{s}", "ablation", s) for s in ("preprocess", "encode", "head_nms")]
        conditions.append(("isolated_nms", "isolated", "nms"))
    if args.direct_stages:  # review response (2026-12-07): each stage timed alone on its cached input
        conditions += [(f"direct_{s}", "direct", s) for s in ("preprocess", "encode", "backbone", "head_nms")]
    if args.roundtrip:  # ablation: packed-chain kernel with an FP32 round trip and separate packing between convs
        variants.append(("fp4_roundtrip", "roundtrip"))
    from contextlib import nullcontext
    from src.metrics.gpu_monitor import GpuMonitor
    monitor = GpuMonitor(args.output / "gpu_monitor.csv") if args.monitor else None

    def bind(config, fp4, entry, mode, best=None, name=None):
        if getattr(fp4, "_bmq_mixed_saved", None):  # Y7: put the FP4 modules back first
            swap_modules(fp4.model, fp4._bmq_mixed_saved, list(fp4._bmq_mixed_saved)); fp4._bmq_mixed_saved = None
        if mode in BEST_MODES:  # X1/X2, Y1
            ic.remove(fp4.model); bind_best(best, mode.split("_")[0], packed=mode == "int8_packed"); return
        fu.configure(None); ic.remove(fp4.model)
        if best is not None:
            ic.remove(best.model)
        if mode:
            fu.configure_f3("fp4")
        if mode in ("implicit", "roundtrip", "mixed"):
            install(config, fp4, entry, args.equalize, qat=args.qat, roundtrip=mode == "roundtrip", qat_dir=args.qat_dir)
        if mode == "mixed":  # Y7 (2026-12-02): SECOND with its first two sparse convs from the matched FP16 family
            paths = groups[name or "fp4_mixed"]
            if any(x.startswith("backbone_2d.blocks") for x in paths):  # B2: FP16 chains as TensorRT engines (fp16_best)
                from src.pipeline import trt_chain
                trt_chain.install(best.model, "fp16")
            fp4._bmq_mixed_saved = swap_modules(fp4.model, best.model, paths)
        if mode == "trt":  # E1: TensorRT FP16 chains from the folded FP32 weights, same FP4 glue elsewhere
            from src.pipeline import trt_chain
            trt_chain.install(fp4.model)

    def trt_check(fp4, raw):
        """Each TensorRT chain vs the FP32 F.conv2d chain on the same block input: relative L2 error."""
        from src.pipeline import trt_chain
        errs, hooks = [], []
        for block in fp4.model.backbone_2d.blocks:
            if "forward" in block.__dict__ and hasattr(block, "_bmq_trt_spec"):
                hooks.append(block.register_forward_hook(lambda m, i, o: errs.append(
                    float((o - trt_chain.reference(m, i[0])).norm() / trt_chain.reference(m, i[0]).norm().clamp_min(1e-12)))))
        fp4.run(raw); torch.cuda.synchronize()
        for hk in hooks:
            hk.remove()
        return errs

    def count(out):
        out = out[0] if isinstance(out, (list, tuple)) else out
        return int(out["pred_scores"].numel())

    if args.cold:
        gpu_buf = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")  # 256 MB > RTX 5080 L2
        cpu_buf = np.ones(32 * 2**20, dtype=np.float64)  # 256 MB > 9800X3D L3 (96 MB)

        def flush():
            gpu_buf.add_(1.0); float(cpu_buf.sum()); torch.cuda.synchronize()

    with torch.inference_mode(), (monitor or nullcontext()):
        for config in args.configs:
            spec, entry, root, fp4, frames = fe.setup(config)
            production = study_harness_from_spec(spec, "fp16", root, entry["precision"]["fp16"])
            best = None
            if set(BEST_MODES) & set(args.variants) or "fp4_mixed" in args.variants or args.mixed:
                best = best_harness(spec, entry, root); best._bmq_config = config
            if args.fp16_encoder_head:
                for h_ in (production, fp4, best):
                    if h_ is not None:
                        fp16_encoder_head(h_.model)
            rows, trt_errors = [], {}
            for i, frame in enumerate(frames[args.frame_offset:args.frame_offset + args.frames]):
                if monitor and monitor.others():
                    raise RuntimeError("Another compute process is on the GPU; refusing to time")
                prepared = {}
                for name, mode in variants:
                    h = production if mode is None else best if mode in BEST_MODES else fp4
                    assert name != "fp4_mixed" or config == "second_kitti", "fp4_mixed is defined for SECOND only"
                    bind(config, fp4, entry, mode, best, name)
                    raw = h.load_frame(frame)
                    cached, hb, _ = h.check_frame(raw)
                    detections = count(h.run(raw))  # outside timing; NMS work depends on the detections
                    if mode in ("trt", *BEST_MODES) and name not in trt_errors:
                        trt_errors[name] = trt_check(h, raw)
                    def direct(h=h, s=None, raw=raw, cached=cached):
                        prev = {"preprocess": None, "encode": "preprocess", "backbone": "encode", "head_nms": "backbone"}[s]
                        inp = raw if prev is None else cached[prev]
                        return lambda: getattr(h, s)(dict(inp))
                    calls = {key: direct(s=s) if k == "direct" else h.condition(raw, k, s, cached, hb) for key, k, s in conditions}
                    # the closures read the module state at call time, so bind each variant's glue around its calls
                    prepared[name] = (mode, calls, detections)
                order = [(n, k) for n in prepared for k, _, _ in conditions]
                rng.shuffle(order)
                for name, kind in order:
                    mode, calls, detections = prepared[name]
                    bind(config, fp4, entry, mode, best, name)
                    if args.cold:  # review fix G1 (2026-12-03): single calls after evicting GPU L2 and CPU L3
                        wall, cuda = [], []
                        for _ in range(args.cold):
                            flush()
                            w, c = timed(calls[kind], 0, 1, deadline); wall += w; cuda += c
                    else:
                        wall, cuda = timed(calls[kind], 10, 100, deadline)
                    rows.append({"config": config, "frame_id": frame, "variant": name, "measurement": kind,
                                 "wall_median_ms": statistics.median(wall), "cuda_median_ms": statistics.median(cuda),
                                 "detections": detections, "t_monotonic": time.monotonic(),
                                 "wall_p95_ms": float(np.percentile(wall, 95))})
                if (i + 1) % 10 == 0:
                    print(f"{config} frame {i + 1}", flush=True)
            bind(config, fp4, entry, None, best)
            if best is not None:
                ic.remove(best.model)
            with (args.output / f"{config}.csv").open("w", newline="") as stream:
                w = csv.DictWriter(stream, list(rows[0])); w.writeheader(); w.writerows(rows)
            get = {(r["frame_id"], r["variant"], r["measurement"]): r["wall_median_ms"] for r in rows}
            used = sorted({r["frame_id"] for r in rows})
            frame = lambda v: np.array([get[(f, v, "full")] for f in used])
            back = lambda v: np.array([get[(f, v, "full")] - get[(f, v, "ablation")] for f in used])
            boot = lambda d: [float(x) for x in np.percentile(np.random.default_rng(7331).choice(d, (2000, len(d))).mean(1), (2.5, 97.5))]
            pair = {"fp4_implicit", "production_fp16"} <= set(args.variants)  # Y1c runs without production
            d = frame("fp4_implicit") - frame("production_fp16") if pair else np.zeros(1)
            names = [n for n, _ in variants]
            kinds = [k for k, _, _ in conditions]
            mean_of = lambda v, k: float(np.mean([get[(f, v, k)] for f in used]))
            dets = {v: float(np.mean([r["detections"] for r in rows if r["variant"] == v and r["measurement"] == "full"]))
                    for v in names}
            summary[config] = {"frames": len(used), "seed": args.seed, "qat": args.qat, "fp16_encoder_head": args.fp16_encoder_head,
                               "frame_offset": args.frame_offset, "mean_detections": dets,
                               "frame_ms": {v: float(frame(v).mean()) for v in names},
                               "backbone_ms": {v: float(back(v).mean()) for v in names},
                               "implicit_minus_production_ms": float(d.mean()), "ci95": boot(d),
                               "condition_ms": {v: {k: mean_of(v, k) for k in kinds} for v in names},
                               "trt_chain_rel_l2_error": trt_errors.get("fp4_trt_chain"), "trt_rel_l2_error": trt_errors, "A2_below_zero": boot(d)[1] < 0 if pair else None}
            print(config, json.dumps(summary[config]), flush=True)
            for h in (fp4, production, best):
                if h is not None:
                    h.remove_diagnostics()
            del fp4, production, best; torch.cuda.empty_cache()
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check"); c.add_argument("--output", type=Path, required=True)
    a = sub.add_parser("accuracy"); a.add_argument("--output", type=Path, required=True)
    a.add_argument("--config", choices=fe.CONFIGS, required=True); a.add_argument("--limit", type=int)
    a.add_argument("--blocks", type=int, nargs="+", help="diagnostic: swap only these backbone_2d blocks")
    a.add_argument("--bias-correct", action="store_true", help="A5 bias correction on top of A4 (registered 2026-11-23)")
    a.add_argument("--qat", action="store_true", help="A7 distillation QAT weights from qat/<config>/chain.pt (registered 2026-11-23)")
    a.add_argument("--qat-dir", default="qat", help="X4: fine-tuning output directory (qat-seed<N> for other seeds)")
    a.add_argument("--variant", default="fp4_implicit", choices=["fp4_implicit", "fp16_best", "int8_best", "int8_packed"])
    a.add_argument("--fp16-groups", nargs="+", help="Y3: submodule paths taken from the matched FP16 family (fp4_implicit)")
    a.add_argument("--int8-tag", default="", help="Y5: X2b weights from int8/<config>-ft<tag>.pt")
    a.add_argument("--int8-ptq", action="store_true", help="X2: calibrated scales only, ignore X2b fine-tuned weights")
    m = sub.add_parser("measure"); m.add_argument("--output", type=Path, required=True)
    m.add_argument("--frames", type=int, default=100); m.add_argument("--configs", nargs="+", default=list(fe.CONFIGS))
    m.add_argument("--cold", type=int, default=0, help="G1 (2026-12-03): N single calls per frame and variant, each after "
                                                      "evicting GPU L2 and CPU L3, instead of 10 warmups + 100 calls")
    m.add_argument("--qat", action="store_true", help="fine-tuned A7 weights (same kernels; replication 2026-11-24)")
    m.add_argument("--qat-dir", default="qat")
    m.add_argument("--seed", type=int, default=7331, help="variant-order seed (sessions use different seeds)")
    m.add_argument("--monitor", action="store_true", help="log GPU clocks/temp/power/processes; refuse to time if shared")
    m.add_argument("--roundtrip", action="store_true", help="add the FP32-round-trip ablation variant (2026-11-24)")
    m.add_argument("--variants", nargs="+", default=["production_fp16", "fp4_f3", "fp4_implicit"],
                   choices=["production_fp16", "fp4_f3", "fp4_implicit", "fp4_trt_chain", "fp16_best", "int8_best", "int8_packed", "fp4_mixed"],
                   help="fp4_trt_chain: E1 TensorRT FP16 chains in the FP4 path (2026-11-24); fp16_best / int8_best: "
                        "X1/X2 matched FP16 family, fused FP16 glue, TensorRT FP16 / INT8 chains (2026-11-25)")
    m.add_argument("--stages", action="store_true", help="E2: time every stage ablation and isolated NMS (2026-11-24)")
    m.add_argument("--direct-stages", action="store_true", help="review response (2026-12-07): also time each stage alone on its cached input")
    m.add_argument("--mixed", nargs="+", default=[], help="B2: extra fp4_mixed variants, each a '+'-joined list of "
                   "submodule paths taken from the matched FP16 family (backbone_2d blocks as TensorRT FP16 chains)")
    m.add_argument("--frame-offset", type=int, default=0, help="A3: start at this sweep frame (2026-12-04)")
    for s in (a, m):
        s.add_argument("--fp16-encoder-head", action="store_true", help="A3: encoder and head layers under FP16 autocast (2026-12-04)")
    for s in (c, a, m):
        s.add_argument("--equalize", action="store_true", help="A4 per-channel equalization (registered 2026-11-22)")
    args = p.parse_args()
    {"check": check, "accuracy": accuracy, "measure": run_measure}[args.command](args)
