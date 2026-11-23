"""A6 (registered 2026-11-23): validation-free choice between the A4 (equalized) and A5 (+ bias correction) recipes.
Per config, on the first 50 controller_train frames (training split, disjoint from calibration and held-out roles):
relative MSE of the backbone output (spatial_features_2d) of each implicit recipe against the matched FP16* family
on the same frame; pick the lower mean. bmq:sparse-int8, GPU.
  python experiments/phase_b/2026-11-22-implicit-conv/select_recipe.py > experiments/phase_b/2026-11-22-implicit-conv/select_recipe.txt"""
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import torch
from scripts import fused_e2e as fe
from scripts.run_active_study import baseline_evidence, matched_baselines
from src.pipeline import fused_lowering as fu
from src.pipeline import implicit_conv as ic
from src.pipeline.active_dispatch import study_harness_from_spec

HERE = Path(__file__).parent
spec_ = importlib.util.spec_from_file_location("e2e", HERE / "e2e.py")
e2e = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(e2e)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
result = {}
with torch.inference_mode():
    for config in (sys.argv[1:] or fe.CONFIGS):
        spec, entry, root, fp4, _ = fe.setup(config)
        matched = next(b for b in matched_baselines(entry) if "fp4" in b["for"])
        fp16 = study_harness_from_spec(spec, "fp16", root, baseline_evidence(matched))
        if spec["dataset"] == "nuscenes":
            ids = json.loads(Path(entry["precision"]["fp4"]["data_manifest"]).read_text())["roles"]["controller_train"][:50]
            load = fp4.wrapper.load_training_frame
        else:
            roles = json.loads(fe.KITTI.read_text())["roles"]
            held = set(roles["calibration"]) | set(roles["full_validation"]) | set(roles["controller_validation"]) | set(roles["controller_test"])
            ids = [f for f in roles["controller_train"] if f not in held][:50]
            load = fp4.load_frame
        assert len(ids) == 50, (config, len(ids))
        refs = []
        fu.configure(None)
        for f in ids:
            refs.append(e2e.backbone_output(fp16, load(f))[0].cpu())  # GPU memory (DSVT OOM on first run)
        errs = {}
        for recipe, bias in (("A4", False), ("A5", True)):
            fu.configure_f3("fp4"); ic.remove(fp4.model)
            e2e.install(config, fp4, entry, True, bias_correct=bias)
            errs[recipe] = [float(((e2e.backbone_output(fp4, load(f))[0].cpu() - r) ** 2).mean() / (r ** 2).mean())
                            for f, r in zip(ids, refs)]
            ic.remove(fp4.model); fu.configure(None)
        pick = min(errs, key=lambda k: np.mean(errs[k]))
        result[config] = {"frames": len(ids), "rel_mse": {k: float(np.mean(v)) for k, v in errs.items()}, "pick": pick}
        print(config, json.dumps(result[config]), flush=True)
        for h in (fp4, fp16):
            h.remove_diagnostics()
        del fp4, fp16; torch.cuda.empty_cache()
out = HERE / "select_recipe.json"
prior = json.loads(out.read_text()) if out.exists() else {}
out.write_text(json.dumps({**prior, **result}, indent=2) + "\n")
