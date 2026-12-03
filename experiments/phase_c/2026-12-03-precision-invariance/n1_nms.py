"""N1-a and N1-c on the NMS controller traces (STATUS 2026-12-03 N1, pre-registered). CPU.
  python experiments/phase_c/2026-12-03-precision-invariance/n1_nms.py
Reuses the A episode (accuracy term at lambda 0 = the base environment) so the learners, features and hyperparameters
are those of the reported F3 evaluation. Writes n1_nms.json."""
import importlib.util
import json
from pathlib import Path
import random
import statistics
import numpy as np

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("a_eval", HERE.parent / "2026-12-03-accuracy-reward" / "a_eval.py")
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
SEEDS, PERM = 5, 1000


def main():
    roles = {r: A.Traces([A.INPUTS / "traces" / f"{t}-controller_{r}" for t in A.TIERS]) for r in ("train", "validation", "test")}
    quality = A.Quality([A.INPUTS / "calibration" / t for t in A.TIERS])
    switch_ms = statistics.median(json.loads((A.INPUTS / "calibration" / t / "run.json").read_text())["switch_cost_ms"]
                                  for t in A.TIERS)
    frames = {r: roles[r].frames[A.TIERS[0]] for r in roles}
    test = frames["test"]
    ok = {t: [s for s in A.SETTINGS if quality.eligible(t, s)] for t in A.TIERS}
    rew = lambda t, f, s: A.reward(roles["test"].latency(t, f, s), quality.drop[(t, s)])
    best = {t: [max(ok[t], key=lambda s: rew(t, f, s)) for f in test] for t in A.TIERS}
    out = {"N1a": {}, "N1c": {}}
    rng = random.Random(7331)
    for t in A.TIERS[1:]:
        agree = statistics.mean(a == b for a, b in zip(best[t], best["fp16"]))
        null = []
        for _ in range(PERM):
            sh = best["fp16"][:]; rng.shuffle(sh)
            null.append(statistics.mean(a == b for a, b in zip(best[t], sh)))
        out["N1a"][t] = {"agreement": agree, "null_mean": statistics.mean(null), "p": sum(n >= agree for n in null) / PERM,
                         "share_reference_best": statistics.mean(s == A.FIXED for s in best[t])}
        print("N1a", t, {k: round(v, 3) for k, v in out["N1a"][t].items()}, flush=True)

    features = A.Features(roles["train"], A.TIERS, frames["train"], quality)
    cont = np.array([features.vector(t, A.FIXED, {"prev_total_ms": roles["train"].latency(t, f, A.FIXED),
                                                  "prev_share": roles["train"].share(t, f, A.FIXED)},
                                     roles["train"].points[f])[10:] for t in A.TIERS for f in frames["train"]])
    edges = [np.quantile(cont[:, i], (0.25, 0.5, 0.75)) for i in range(cont.shape[1])]
    dim = len(features.vector(A.TIERS[0], A.FIXED, features.initial(A.TIERS[0], A.FIXED), 0.0))

    def learner(kind, seed, tiers):
        common = dict(gamma=A.GAMMA, alpha=A.ALPHA, epsilon=0.02, seed=seed)
        agent = A.TableQ(edges=edges, **common) if kind == "table" else \
            A.FastKernelQ(dim=dim, sigma=0.5, k=25, radius=A.RADIUS, **common)
        agent.offline, agent.epsilon = True, A.OFFLINE_EPSILON
        for epoch in range(A.EPOCHS):
            for tier in tiers:
                A.episode(roles["train"], "train", quality, features, tier,
                          A.order(frames["train"], tier, f"pre{seed}-{epoch}"), agent, 0.0, switch_ms)
            agent.repair()
        agent.offline, agent.epsilon = False, 0.02
        return agent

    for kind in ("table", "kernel"):
        for train_set, tiers in (("all", A.TIERS), ("fp16_only", ("fp16",))):
            for seed in range(SEEDS):
                agent = learner(kind, seed, tiers)
                for t in A.TIERS[1:]:
                    rec = A.episode(roles["test"], "test", quality, features, t, A.order(test, t, f"eval{seed}"), agent, 0.0, switch_ms)
                    out["N1c"].setdefault(f"{kind}|{t}|{train_set}", []).append(
                        statistics.mean(r["reward"] - r["overhead"] for r in rec))
    summary = {}
    for kind in ("table", "kernel"):
        for t in A.TIERS[1:]:
            a, b = statistics.mean(out["N1c"][f"{kind}|{t}|all"]), statistics.mean(out["N1c"][f"{kind}|{t}|fp16_only"])
            summary[f"{kind}|{t}"] = {"all_tiers": a, "fp16_only": b, "loss_ms": a - b}
            print("N1c", kind, t, {k: round(v, 4) for k, v in summary[f"{kind}|{t}"].items()}, flush=True)
    out["N1c_summary"] = summary
    out["verdicts"] = {"N1a_tiers_above_null": sum(v["p"] < 0.05 for v in out["N1a"].values()),
                       **{f"N1c_{k}_tiers_within_0.05": sum(summary[f"{k}|{t}"]["loss_ms"] <= 0.05 for t in A.TIERS[1:])
                          for k in ("table", "kernel")}}
    print(out["verdicts"])
    (HERE / "n1_nms.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
