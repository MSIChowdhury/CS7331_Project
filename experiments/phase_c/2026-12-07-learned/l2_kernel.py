"""L2 (STATUS 2026-12-07, pre-registered): learned FP4 pack+GEMM speedup prediction against the analytical width model.
Nadaraya-Watson kernel regression on standardized (log2 M, log2 N, log2 K), target log speedup (FP16 GEMM over FP32-input
pack + FP4 GEMM, CUDA medians), bandwidth by leave-one-out on the training rows. Test A: train on sweep.json, score with
scripts/fp4_breakeven_model.py check on the 2026-11-16 held-out shapes. Test B: train on sweep + confirmation runs,
score X6 FP32 with the same three criteria. CPU.  -> l2_prediction_A.json, l2_check_A.txt, l2_results.json"""
import json
import math
import statistics
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scripts import fp4_breakeven_model as bm

HERE = Path(__file__).parent
BE = Path("experiments/phase_b/2026-11-16-fp4-breakeven")
X6 = Path("experiments/phase_b/2026-11-25-best-baselines")
DENSE = range(64, 8193, 64)


def rows_sweep(path):
    return [((r["m"], r["n"], r["k"]), r["fp16_mm"]["cuda_median_ms"] / r["fp4_pack_gemm"]["cuda_median_ms"])
            for r in json.loads(path.read_text())["rows"]]


class NW:
    def __init__(self, data):
        shapes = {}
        for s, v in data:
            shapes.setdefault(s, []).append(v)
        self.X = np.log2(np.array(list(shapes), float))
        self.y = np.log(np.array([statistics.median(v) for v in shapes.values()]))
        self.mu, self.sd = self.X.mean(0), self.X.std(0)
        Z = (self.X - self.mu) / self.sd
        d2 = ((Z[:, None] - Z[None]) ** 2).sum(-1)
        def loo(h):
            w = np.exp(-d2 / (2 * h * h)); np.fill_diagonal(w, 0)
            return np.mean(np.abs(w @ self.y / (w.sum(1) + 1e-300) - self.y))
        grid = np.logspace(-2, 1, 40)
        self.h = float(grid[np.argmin([loo(h) for h in grid])])
        self.Z = Z

    def __call__(self, m, n, k):
        z = (np.log2([m, n, k]) - self.mu) / self.sd
        w = np.exp(-((self.Z - z) ** 2).sum(1) / (2 * self.h ** 2))
        return float(np.exp(w @ self.y / (w.sum() + 1e-300)))


def prediction(model, held_out):
    mk = sorted({(m, k) for m, _, k in held_out})
    return {"kind": "l2_learned_prediction", "bandwidth": model.h, "criteria": bm.CRITERIA, "held_out": held_out,
            "predicted_speedup": {f"{m},{n},{k}": model(m, n, k) for m, n, k in held_out},
            "predicted_breakeven_n": {f"{m},{k}": bm.breakeven_n([(n, model(m, n, k)) for n in DENSE]) for m, k in mk}}


def score(pred, measured):
    """The three registered criteria, as fp4_breakeven_model.check, on {"m,n,k": [speedups]}."""
    c = pred["criteria"]; signs, ratios = [], []
    for key, p in pred["predicted_speedup"].items():
        s = statistics.median(measured[key]); ratios.append(abs(math.log(s / p)))
        if abs(p - 1) >= c["sign_margin"]:
            signs.append((p > 1) == (s > 1))
    be = {}
    for mk, p in pred["predicted_breakeven_n"].items():
        m, k = mk.split(",")
        be[mk] = (p, bm.breakeven_n([(int(key.split(",")[1]), statistics.median(v)) for key, v in measured.items()
                                     if key.split(",")[0] == m and key.split(",")[2] == k]))
    c3 = all(p and b and max(p, b) / min(p, b) <= c["breakeven_factor"] for p, b in be.values())
    return {"sign": [sum(signs), len(signs)], "sign_pass": all(signs), "median_ratio_error": math.exp(statistics.median(ratios)),
            "ratio_pass": math.exp(statistics.median(ratios)) <= c["median_ratio_error"], "breakeven": be, "breakeven_pass": c3,
            "criteria_passed": int(all(signs)) + int(math.exp(statistics.median(ratios)) <= c["median_ratio_error"]) + int(c3)}


res = {}
# Test A: same training data as the analytical model, scored by its registered checker
sweep = rows_sweep(BE / "sweep.json")
A = NW(sweep)
held_A = json.loads((BE / "prediction.json").read_text())["held_out"]
pa = prediction(A, [tuple(x) for x in held_A])
(HERE / "l2_prediction_A.json").write_text(json.dumps(pa, indent=1) + "\n")
runs = [BE / f"confirm-{i}.json" for i in (1, 2, 3)]
bm.check(SimpleNamespace(prediction=HERE / "l2_prediction_A.json", runs=runs, output=HERE / "l2_check_A.txt"))
meas_A = {}
for r in runs:
    for row in json.loads(r.read_text())["rows"]:
        if row["held_out"]:
            meas_A.setdefault(f"{row['m']},{row['n']},{row['k']}", []).append(row["fp16_mm"]["cuda_median_ms"] / row["fp4_pack_gemm"]["cuda_median_ms"])
res["A"] = {"learned": score(pa, meas_A), "analytical": score(json.loads((BE / "prediction.json").read_text()), meas_A), "bandwidth": A.h}
# Test B: train on everything measured with the FP32 packer before X6, score X6 FP32
conf = [x for r in runs for x in rows_sweep(r)]
B = NW(sweep + conf)
x6p = json.loads((X6 / "x6_prediction.json").read_text())
held_B = [tuple(x) for x in x6p["held_out"]]
pb = prediction(B, held_B)
meas_B = {}
for i in (1, 2, 3):
    for row in json.loads((X6 / f"x6-run{i}.json").read_text())["rows"]:
        meas_B.setdefault(f"{row['m']},{row['n']},{row['k']}", []).append(row["fp16_mm"] / row["pack32_gemm"])
ana_B = {"criteria": x6p["criteria"], "predicted_speedup": x6p["predicted_speedup"]["fp32"], "predicted_breakeven_n": x6p["predicted_breakeven_n"]["fp32"]}
res["B"] = {"learned": score(pb, meas_B), "analytical": score(ana_B, meas_B), "bandwidth": B.h}
res["L2_holds"] = all(res[t]["learned"]["criteria_passed"] >= res[t]["analytical"]["criteria_passed"] for t in "AB")
(HERE / "l2_results.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
for t in "AB":
    for who in ("learned", "analytical"):
        r = res[t][who]
        print(t, who, "sign", r["sign"], "ratio err", round(r["median_ratio_error"], 3), "crossover", {k: (v[0] and round(v[0]), v[1] and round(v[1])) for k, v in r["breakeven"].items()}, "passed", r["criteria_passed"])
print("L2_holds", res["L2_holds"])
