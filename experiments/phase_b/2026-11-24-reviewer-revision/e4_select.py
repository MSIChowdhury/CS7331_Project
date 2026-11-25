"""E4 (registered 2026-11-24, STATUS): validation-free per-configuration choice among the three packed-FP4 weight sets
(unequalized, A4 equalized, A7 fine-tuned). Same rule and frames as A6 (implicit-conv/select_recipe.py): on the 50
training-split selection frames held out of fine-tuning, the relative MSE of the backbone output (spatial_features_2d)
against the matched FP16 family on the same frame; pick the lowest mean. No validation frame is read.
Caveat: the same 50 frames chose the fine-tuning learning rate. bmq:sparse-int8, GPU.
  python experiments/phase_b/2026-11-24-reviewer-revision/e4_select.py   (writes e4_select.json)"""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
from scripts import fused_e2e as fe
from scripts.run_active_study import baseline_evidence, matched_baselines
from src.pipeline import fused_lowering as fu
from src.pipeline import implicit_conv as ic
from src.pipeline.active_dispatch import study_harness_from_spec

HERE = Path(__file__).parent
IMPL = HERE.parent / "2026-11-22-implicit-conv"
spec_ = importlib.util.spec_from_file_location("e2e", IMPL / "e2e.py")
e2e = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(e2e)
spec_ = importlib.util.spec_from_file_location("qat", IMPL / "qat.py")
qat = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(qat)
RECIPES = {"unequalized": dict(equalize=False), "equalized": dict(equalize=True), "fine_tuned": dict(equalize=True, qat=True)}
ap = argparse.ArgumentParser(); ap.add_argument("--qat-dir", default="qat")  # X4: qat-seed<N>
ap.add_argument("--output", default="e4_select.json"); args = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
result = {}
with torch.inference_mode():
    for config in fe.CONFIGS:
        spec, entry, root, fp4, _ = fe.setup(config)
        matched = next(b for b in matched_baselines(entry) if "fp4" in b["for"])
        fp16 = study_harness_from_spec(spec, "fp16", root, baseline_evidence(matched))
        _, _, ids, load = qat.frames_for(config, fp4, spec, entry)  # the selection frames, disjoint from training
        assert len(ids) == 50, (config, len(ids))
        fu.configure(None)
        refs = [e2e.backbone_output(fp16, load(f))[0].cpu() for f in ids]
        errs = {}
        for recipe, kw in RECIPES.items():
            fu.configure_f3("fp4"); ic.remove(fp4.model)
            for block in fp4.model.backbone_2d.blocks:
                block.__dict__.pop("_bmq_key", None)  # rebuild the cached chain for each recipe
            e2e.install(config, fp4, entry, **kw, qat_dir=args.qat_dir)
            errs[recipe] = [float(((e2e.backbone_output(fp4, load(f))[0].cpu() - r) ** 2).mean() / (r ** 2).mean())
                            for f, r in zip(ids, refs)]
            ic.remove(fp4.model); fu.configure(None)
        pick = min(errs, key=lambda k: np.mean(errs[k]))
        result[config] = {"frames": len(ids), "rel_mse": {k: float(np.mean(v)) for k, v in errs.items()}, "pick": pick}
        print(config, json.dumps(result[config]), flush=True)
        for h in (fp4, fp16):
            h.remove_diagnostics()
        del fp4, fp16; torch.cuda.empty_cache()
(HERE / args.output).write_text(json.dumps(result, indent=2) + "\n")
