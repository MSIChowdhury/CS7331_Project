"""B0 (pre-registered 2026-11-22, written before any B timing): the FP4-selective layer set each backbone gets from the
committed width break-even model (scripts/fp4_breakeven_model.py, fitted exactly as `predict` fits it, on the
2026-11-16 sweep). A layer is FP4 iff the model's predicted pack+GEMM speedup over FP16* is > 1 for its observed
(M, N, K). -> selection.json
  python experiments/phase_b/2026-11-22-selective-fp4/select.py"""
import json
from pathlib import Path
from scripts.fp4_breakeven_model import KERNELS, fit, speedup

rows = json.loads(Path("experiments/phase_b/2026-11-16-fp4-breakeven/sweep.json").read_text())["rows"]
params = {k: fit(rows, k)[0] for k in KERNELS}
out = {}
for r in (r for r in rows if r["observed"]):
    s = float(speedup(params, r["m"], r["n"], r["k"]))
    for config in r["configs"]:
        out.setdefault(config, []).append({"m": r["m"], "n": r["n"], "k": r["k"], "predicted_speedup": s, "fp4": bool(s > 1)})
summary = {c: {"shapes": len(v), "fp4_shapes": int(sum(x["fp4"] for x in v)),
               "max_predicted_speedup": max(x["predicted_speedup"] for x in v)} for c, v in out.items()}
print(json.dumps(summary, indent=2))
Path(__file__).with_name("selection.json").write_text(json.dumps({"params": params, "summary": summary, "shapes": out},
                                                                  indent=2, default=float) + "\n")
