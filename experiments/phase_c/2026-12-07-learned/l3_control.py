"""L3 (STATUS 2026-12-07, pre-registered): prediction-driven point-budget control on the clean B traces. Per frame, k-NN
(knn.py) predicts latency and true positives at each budget from the frame's cheap features (features.json, trained on
the train frames); the controller takes the budget with the largest predicted reward -latency + lambda * TP. k, sigma and
the best static budget chosen on validation; scored on the 500 test frames, net of feature extraction and decision time
(measured here, CPU core 2, one thread). Oracle: per-frame best budget in hindsight. CPU.  -> l3_results.json"""
import csv
import json
import os
import time
from pathlib import Path
import numpy as np
import knn

HERE = Path(__file__).parent
B = Path("experiments/phase_c/2026-12-07-point-budget-clean")
FJ = json.loads((HERE / "features.json").read_text())
FEAT, EXTRACT = FJ["frames"], FJ["extract_ms_median"]
TP = json.loads((B / "frame_tp.json").read_text())
BUDGETS, TIERS, LAMBDAS = ("1.0", "0.75", "0.5", "0.25"), ("fp16", "int8", "fp4"), (1.0, 5.0, 10.0)


def load(tier, role):
    lat = {}
    for r in csv.DictReader((B / "traces" / f"{tier}-controller_{role}" / "results.csv").open()):
        lat[(r["frame_id"], r["budget"])] = float(r["latency_median_ms"])
    fr = sorted({f for f, _ in lat})
    L = np.array([[lat[(f, b)] for b in BUDGETS] for f in fr])
    T = np.array([[TP[f"{tier}|{role}"][f][b] for b in BUDGETS] for f in fr], float)
    return np.array([FEAT[f] for f in fr]), L, T


def run(tier, lam):
    (Xtr, Ltr, Ttr), (Xva, Lva, Tva), (Xte, Lte, Tte) = (load(tier, r) for r in ("train", "validation", "test"))
    sc = knn.Scaler(Xtr); Ytr = np.concatenate([Ltr, Ttr], 1)
    R = lambda L, T: -L + lam * T
    def choose(X, kg):
        P = knn.predict(sc(Xtr), Ytr, sc(X), *kg)
        return np.argmax(R(P[:, :4], P[:, 4:]), 1)
    kg = max(((k, g) for k in knn.KS for g in knn.SIGMAS), key=lambda kg: R(Lva, Tva)[np.arange(len(Xva)), choose(Xva, kg)].mean())
    t = time.perf_counter()
    for i in range(len(Xte)):
        choose(Xte[i:i + 1], kg)
    decide_ms = 1e3 * (time.perf_counter() - t) / len(Xte)
    pick = choose(Xte, kg)
    static = int(np.argmax(R(Lva, Tva).mean(0)))
    rte = R(Lte, Tte)
    s, o = rte[:, static].mean(), rte.max(1).mean()
    pred = rte[np.arange(len(Xte)), pick].mean() - EXTRACT - decide_ms
    return {"k_sigma": kg, "static_budget": BUDGETS[static], "static_reward": s, "oracle_reward": o, "oracle_headroom_ms": o - s,
            "predictive_reward_net": pred, "predictive_minus_static": pred - s, "recovered_share": (pred - s) / (o - s) if o > s else None,
            "overhead_ms": EXTRACT + decide_ms, "decide_ms": decide_ms, "gross_minus_static": pred + EXTRACT + decide_ms - s,
            "budget_shares": {b: float((pick == i).mean()) for i, b in enumerate(BUDGETS)}}


os.sched_setaffinity(0, {2})
out = {}
for lam in LAMBDAS:
    for tier in TIERS:
        r = run(tier, lam); out[f"{lam}|{tier}"] = r
        print(lam, tier, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "budget_shares"})
cells = [v for v in out.values() if v["oracle_headroom_ms"] >= 1.0]
out["headroom_cells"] = [k for k, v in out.items() if isinstance(v, dict) and v.get("oracle_headroom_ms", 0) >= 1.0]
out["L3a_holds"] = bool(sum(v["predictive_minus_static"] > 0 for v in cells) >= 3)
out["L3b_mean_recovered"] = float(np.mean([v["recovered_share"] for v in cells]))
out["L3b_holds"] = out["L3b_mean_recovered"] >= 0.25
(HERE / "l3_results.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
print({k: out[k] for k in ("headroom_cells", "L3a_holds", "L3b_mean_recovered", "L3b_holds")})
