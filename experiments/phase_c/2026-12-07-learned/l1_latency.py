"""L1 (STATUS 2026-12-07, pre-registered): learned per-frame latency prediction. Per (config, precision, NMS setting):
k-NN (knn.py, k and sigma chosen on validation MAE) vs the train mean and OLS on the same cheap features (features.json),
scored by test MAE of full-frame latency. PP KITTI 5 precisions; SECOND and DSVT FP4. CPU.  -> l1_results.json"""
import csv
import json
from pathlib import Path
import numpy as np
import knn

HERE = Path(__file__).parent
FEAT = json.loads((HERE / "features.json").read_text())["frames"]
SETS = {"pointpillars_kitti": (Path("experiments/phase_c/2026-11-21-f3-controller-inputs/traces"), ("fp16", "bf16", "fp8", "int8", "fp4")),
        "second_kitti": (Path("experiments/phase_c/2026-11-21-f3-transfer-targets/second_kitti"), ("fp4",)),
        "dsvt_kitti": (Path("experiments/phase_c/2026-11-21-f3-transfer-targets/dsvt_kitti"), ("fp4",))}


def load(d, tier, role):
    lat = {}
    for r in csv.DictReader((d / f"{tier}-controller_{role}" / "results.csv").open()):
        if r["measurement"] == "full":
            lat[(r["frame_id"], r["setting"])] = float(r["latency_median_ms"])
    return lat


def xy(lat, setting):
    fr = sorted({f for f, s in lat if s == setting})
    return np.array([FEAT[f] for f in fr]), np.array([lat[(f, setting)] for f in fr])


def ols(Xtr, ytr, Xte):
    A = np.c_[Xtr, np.ones(len(Xtr))]
    w = np.linalg.lstsq(A, ytr, rcond=None)[0]
    return np.c_[Xte, np.ones(len(Xte))] @ w


out = {}
for config, (d, tiers) in SETS.items():
    for tier in tiers:
        tr, va, te = (load(d, tier, r) for r in ("train", "validation", "test"))
        settings = sorted({s for _, s in te} & {s for _, s in tr} & {s for _, s in va})  # train/validation omit the default
        rows = {}
        for s in settings:
            (Xtr, ytr), (Xva, yva), (Xte, yte) = xy(tr, s), xy(va, s), xy(te, s)
            sc = knn.Scaler(Xtr)
            best = min(((k, g) for k in knn.KS for g in knn.SIGMAS),
                       key=lambda kg: np.abs(knn.predict(sc(Xtr), ytr, sc(Xva), *kg) - yva).mean())
            pk = knn.predict(sc(Xtr), ytr, sc(Xte), *best)
            rows[s] = {"n_test": len(yte), "k_sigma": best, "mae_knn": float(np.abs(pk - yte).mean()),
                       "mae_const": float(np.abs(ytr.mean() - yte).mean()), "mae_ols": float(np.abs(ols(Xtr, ytr, Xte) - yte).mean()),
                       "test_sd": float(yte.std()), "test_mean": float(yte.mean())}
        m = {k: float(np.mean([r[k] for r in rows.values()])) for k in ("mae_knn", "mae_const", "mae_ols", "test_sd", "test_mean")}
        out[f"{config}|{tier}"] = {"settings": rows, "mean": m, "knn_below_const": m["mae_knn"] < m["mae_const"],
                                    "knn_le_ols": m["mae_knn"] <= m["mae_ols"]}
        print(config, tier, {k: round(v, 4) for k, v in m.items()})
pp = [v for k, v in out.items() if k.startswith("pointpillars_kitti")]
out["L1a_holds"] = all(v["knn_below_const"] for v in pp)
out["L1b_holds"] = sum(v["knn_le_ols"] for v in pp) >= 3
out["L1c_holds"] = all(out[k]["knn_below_const"] for k in ("second_kitti|fp4", "dsvt_kitti|fp4"))
(HERE / "l1_results.json").write_text(json.dumps(out, indent=1) + "\n")
print({k: out[k] for k in ("L1a_holds", "L1b_holds", "L1c_holds")})
