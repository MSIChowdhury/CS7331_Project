"""N1-b and N1-c on the point-budget traces (STATUS 2026-12-03 N1, pre-registered). CPU.
  python experiments/phase_c/2026-12-03-precision-invariance/n1_budget.py
Same state, reward, learners and hyperparameters as b_eval.py. Writes n1_budget.json."""
import importlib.util
import json
from pathlib import Path
import random
import statistics
import numpy as np

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("b_eval", HERE.parent / "2026-12-03-point-budget" / "b_eval.py")
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)  # also sets learners.ACTIONS to the budgets
LAMBDAS, PERM = (1.0, 5.0, 10.0), 1000
import os
SEEDS = int(os.environ.get("SEEDS", 5))  # N2-d reruns with SEEDS=20
OUT = "n1_budget.json" if SEEDS == 5 else f"n2d_budget_{SEEDS}seeds.json"


def main():
    data = {(t, r): B.load(t, r) for t in B.TIERS for r in ("train", "validation", "test")}
    train_lat = [v for t in B.TIERS for v in data[(t, "train")][0].values()]
    train_pts = [v for t in B.TIERS for v in data[(t, "train")][1].values()]
    mu, sd = (np.mean(train_lat), np.std(train_lat)), (np.mean(train_pts), np.std(train_pts))
    vec = lambda tier, b, prev, pts: np.array([float(tier == t) for t in B.ALL_TIERS] + [float(b == x) for x in B.BUDGETS]
                                              + [0.0, (prev - mu[0]) / sd[0], (pts - mu[1]) / sd[1]])
    tp = lambda tier, role, f, b: B.TP[f"{tier}|{role}"][f][str(b)]
    r = lambda tier, role, f, b, lam: B.reward(data[(tier, role)][0][(f, b)], 0.0) + lam * tp(tier, role, f, b)

    def episode(tier, role, frames, policy, lam):
        lat, pts, _ = data[(tier, role)]
        b, prev = 1.0, statistics.median(lat[(f, 1.0)] for f in frames)
        state, total = vec(tier, b, prev, pts[frames[0]]), []
        for i, f in enumerate(frames):
            action, overhead, _ = policy.act(state, list(B.ACTIONS))
            b = (action or ("budget", 1.0))[1]
            rew = r(tier, role, f, b, lam)
            terminal = i == len(frames) - 1
            nstate = None if terminal else vec(tier, b, lat[(f, b)], pts[frames[i + 1]])
            upd = policy.update(state, ("budget", b), rew, nstate, terminal, [] if terminal else list(B.ACTIONS))
            total.append(rew - overhead - upd)
            state = nstate
        return statistics.mean(total)

    cont = np.array([vec(t, 1.0, data[(t, "train")][0][(f, 1.0)], data[(t, "train")][1][f])[10:]
                     for t in B.TIERS for f in data[(t, "train")][2]])
    edges = [np.quantile(cont[:, i], (0.25, 0.5, 0.75)) for i in range(cont.shape[1])]
    dim = len(vec(B.TIERS[0], 1.0, 0.0, 0.0))
    test = data[("fp16", "test")][2]
    out, rng = {"N1b": {}, "N1c": {}}, random.Random(7331)
    for lam in LAMBDAS:
        best = {t: [max(B.BUDGETS, key=lambda b: r(t, "test", f, b, lam)) for f in test] for t in B.TIERS}
        for t in ("fp4", "int8"):
            agree = statistics.mean(a == c for a, c in zip(best[t], best["fp16"]))
            null = []
            for _ in range(PERM):
                sh = best["fp16"][:]; rng.shuffle(sh)
                null.append(statistics.mean(a == c for a, c in zip(best[t], sh)))
            out["N1b"][f"{lam}|{t}"] = {"agreement": agree, "null_mean": statistics.mean(null),
                                        "p": sum(n >= agree for n in null) / PERM}
            print("N1b", lam, t, {k: round(v, 3) for k, v in out["N1b"][f"{lam}|{t}"].items()}, flush=True)

        def train(kind, seed, tiers):
            common = dict(gamma=B.GAMMA, alpha=B.ALPHA, epsilon=0.02, seed=seed)
            agent = B.learners.TableQ(edges=edges, **common) if kind == "table" else \
                B.learners.FastKernelQ(dim=dim, sigma=0.5, k=25, radius=B.RADIUS, **common)
            agent.offline, agent.epsilon = True, B.OFFLINE_EPSILON
            for epoch in range(B.EPOCHS):
                for tier in tiers:
                    episode(tier, "train", B.order(data[(tier, "train")][2], tier, f"pre{seed}-{epoch}"), agent, lam)
                agent.repair()
            agent.offline, agent.epsilon = False, 0.02
            return agent
        for kind in ("table", "kernel"):
            for name, tiers in (("all", B.TIERS), ("fp16_only", ("fp16",))):
                vals = [episode("fp4", "test", B.order(test, "fp4", f"eval{s}"), train(kind, s, tiers), lam) for s in range(SEEDS)]
                out["N1c"][f"{kind}|{lam}|{name}"] = statistics.mean(vals)
                out["N1c"][f"{kind}|{lam}|{name}|seeds"] = vals
            loss = out["N1c"][f"{kind}|{lam}|all"] - out["N1c"][f"{kind}|{lam}|fp16_only"]
            a, f = out["N1c"][f"{kind}|{lam}|all|seeds"], out["N1c"][f"{kind}|{lam}|fp16_only|seeds"]
            boot = sorted(statistics.mean(rng.choice(a) for _ in a) - statistics.mean(rng.choice(f) for _ in f) for _ in range(2000))
            out["N1c"][f"{kind}|{lam}|loss_ms"] = loss
            out["N1c"][f"{kind}|{lam}|loss_ci95"] = [boot[49], boot[1949]]
            print("N1c", kind, lam, round(loss, 4), [round(boot[49], 3), round(boot[1949], 3)], flush=True)
    out["verdicts"] = {"N1b_fp4_lambdas_above_null": [lam for lam in LAMBDAS if out["N1b"][f"{lam}|fp4"]["p"] < 0.05],
                       **{f"N1c_{k}_lambdas_within_0.05": sum(out["N1c"][f"{k}|{lam}|loss_ms"] <= 0.05 for lam in LAMBDAS)
                          for k in ("table", "kernel")}}
    print(out["verdicts"])
    (HERE / OUT).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
