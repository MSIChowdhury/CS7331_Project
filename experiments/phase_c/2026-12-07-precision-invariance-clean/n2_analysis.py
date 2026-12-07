"""N2-a, N2-b, N2-c (STATUS 2026-12-03 N2, pre-registered). CPU, after n2_traces/ is recorded.
  python experiments/phase_c/2026-12-07-precision-invariance-clean/n2_analysis.py
Writes n2_results.json."""
import json
from pathlib import Path
import random
import statistics
import numpy as np
from scripts.run_controllers import EPOCHS, OFFLINE_EPSILON, RADIUS, ALPHA, GAMMA, order
from src.autotuner.env import (ACTIONS, FIXED, SETTINGS, Features, Quality, Traces, apply, fallback_action, label,
                               reward)
from src.autotuner.learners import FastKernelQ, TableQ

HERE = Path(__file__).parent
NEW = HERE / "n2_traces"
PP = Path("experiments/phase_c/2026-11-21-f3-controller-inputs")
T = Path("experiments/phase_c/2026-11-21-f3-transfer-targets")
CONFIGS, SEEDS, PERM = ("second_kitti", "pointpillars_nuscenes", "dsvt_kitti"), 5, 1000
rng = random.Random(7331)


def best_settings(traces, quality, tier, frames):
    ok = [s for s in SETTINGS if quality.eligible(tier, s)]
    return [max(ok, key=lambda s: reward(traces.latency(tier, f, s), quality.drop[(tier, s)])) for f in frames]


def agreement(a, b):
    obs = statistics.mean(x == y for x, y in zip(a, b))
    null = []
    for _ in range(PERM):
        sh = b[:]; rng.shuffle(sh)
        null.append(statistics.mean(x == y for x, y in zip(a, sh)))
    return {"agreement": obs, "null_mean": statistics.mean(null), "p": sum(n >= obs for n in null) / PERM}


def headroom_pct(traces, quality, tier, frames):
    ok = [s for s in SETTINGS if quality.eligible(tier, s)]
    best = min(statistics.mean(traces.latency(tier, f, s) for f in frames) for s in ok)
    floor = statistics.mean(min(traces.latency(tier, f, s) for s in ok) for f in frames)
    return 100 * (best - floor) / best


def episode(traces, quality, features, tier, frames, policy, switch_ms):
    """env.run_episode with the learners' act/update interface (as A's episode at lambda 0); returns mean net reward."""
    setting, out = FIXED, []
    previous = features.initial(tier, setting)
    eligible = lambda s: [a for a in ACTIONS if quality.eligible(tier, apply(s, a))]
    state = features.vector(tier, setting, previous, traces.points.get(frames[0], 0.0))
    for t, frame in enumerate(frames):
        action, overhead, _ = policy.act(state, eligible(setting))
        action = action or fallback_action(setting)
        nxt = apply(setting, action)
        latency = traces.latency(tier, frame, nxt) + (switch_ms if nxt != setting else 0.0)
        r = reward(latency, quality.drop[(tier, nxt)])
        terminal = t == len(frames) - 1
        previous = {"prev_total_ms": latency, "prev_share": traces.share(tier, frame, nxt)}
        nstate = None if terminal else features.vector(tier, nxt, previous, traces.points.get(frames[t + 1], 0.0))
        upd = policy.update(state, action, r, nstate, terminal, [] if terminal else eligible(nxt))
        out.append(r - overhead - upd)
        setting, state = nxt, nstate
    return statistics.mean(out)


def main():
    res = {}
    # N2-a: repeat vs cross-precision agreement on the repeated 100 PP KITTI test frames
    q = Quality([PP / "calibration" / t for t in ("fp16", "bf16", "fp8", "int8", "fp4")])
    orig = Traces([PP / "traces" / f"{t}-controller_test" for t in ("fp16", "bf16", "fp8", "int8", "fp4")])
    rep = Traces([NEW / "pointpillars_kitti" / "fp16-controller_test"])
    frames = rep.frames["fp16"]
    b16 = best_settings(orig, q, "fp16", frames)
    a = {"frames": len(frames), "R_rep": agreement(best_settings(rep, q, "fp16", frames), b16)}
    for t in ("bf16", "fp8", "int8", "fp4"):
        a[f"R_x_{t}"] = agreement(best_settings(orig, q, t, frames), b16)
    a["verdict_tiers_within_0.05"] = [t for t in ("bf16", "fp8", "fp4")
                                     if a[f"R_x_{t}"]["agreement"] >= a["R_rep"]["agreement"] - 0.05]
    a["median_abs_repeat_diff_ms"] = {label(s): statistics.median(abs(orig.latency("fp16", f, s) - rep.latency("fp16", f, s))
                                                                for f in frames) for s in SETTINGS}
    a["mean_repeat_diff_ms"] = {label(s): statistics.mean(rep.latency("fp16", f, s) - orig.latency("fp16", f, s)
                                for f in frames) for s in SETTINGS}
    a["headroom_pct_original"] = headroom_pct(orig, q, "fp16", frames)
    a["headroom_pct_repeat"] = headroom_pct(rep, q, "fp16", frames)
    old_run = json.loads((PP / "traces" / "fp16-controller_test" / "run.json").read_text())
    new_run = json.loads((NEW / "pointpillars_kitti" / "fp16-controller_test" / "run.json").read_text())
    a["backend_original"], a["backend_repeat"] = old_run.get("backend"), new_run.get("backend")
    res["N2a"] = a
    print("N2a", json.dumps(a, default=str)[:1500], flush=True)

    # N2-b and N2-c per configuration
    res["N2b"], res["N2c"] = {}, {}
    for c in CONFIGS:
        q = Quality([T / c / "fp16-calibration", T / c / "fp4-calibration"])
        test = Traces([T / c / "fp16-controller_test", T / c / "fp4-controller_test"])
        tf = test.frames["fp16"]
        res["N2b"][c] = agreement(best_settings(test, q, "fp4", tf), best_settings(test, q, "fp16", tf))
        res["N2b"][c]["share_reference_best_fp16"] = statistics.mean(s == FIXED for s in best_settings(test, q, "fp16", tf))
        print("N2b", c, {k: round(v, 3) for k, v in res["N2b"][c].items()}, flush=True)

        train = Traces([NEW / c / "fp16-controller_train", T / c / "fp4-controller_train"])
        trf = train.frames["fp4"]
        assert train.frames["fp16"] == trf, "FP16 and FP4 train frames differ"
        features = Features(train, ("fp16", "fp4"), trf, q)
        cont = np.array([features.vector(t, FIXED, {"prev_total_ms": train.latency(t, f, FIXED),
                                                    "prev_share": train.share(t, f, FIXED)}, train.points[f])[10:]
                         for t in ("fp16", "fp4") for f in trf])
        edges = [np.quantile(cont[:, i], (0.25, 0.5, 0.75)) for i in range(cont.shape[1])]
        dim = len(features.vector("fp16", FIXED, features.initial("fp16", FIXED), 0.0))
        switch_ms = statistics.median(json.loads((T / c / f"{t}-calibration" / "run.json").read_text())["switch_cost_ms"]
                                      for t in ("fp16", "fp4"))
        ff = test.frames["fp4"]
        for kind in ("table", "kernel"):
            vals = {}
            for src in ("fp16", "fp4"):
                vals[src] = []
                for seed in range(SEEDS):
                    common = dict(gamma=GAMMA, alpha=ALPHA, epsilon=0.02, seed=seed)
                    agent = TableQ(edges=edges, **common) if kind == "table" else \
                        FastKernelQ(dim=dim, sigma=0.5, k=25, radius=RADIUS, **common)
                    agent.offline, agent.epsilon = True, OFFLINE_EPSILON
                    for epoch in range(EPOCHS):
                        episode(train, q, features, src, order(trf, src, f"pre{seed}-{epoch}"), agent, switch_ms)
                        agent.repair()
                    agent.offline, agent.epsilon = False, 0.02
                    vals[src].append(episode(test, q, features, "fp4", order(ff, "fp4", f"eval{seed}"), agent, switch_ms))
            loss = statistics.mean(vals["fp4"]) - statistics.mean(vals["fp16"])
            res["N2c"][f"{c}|{kind}"] = {"fp4_trained": statistics.mean(vals["fp4"]),
                                         "fp16_trained": statistics.mean(vals["fp16"]), "loss_ms": loss, "seeds": vals}
            print("N2c", c, kind, round(loss, 4), flush=True)
    res["verdicts"] = {
        "N2a_tiers_within_0.05_of_repeat": res["N2a"]["verdict_tiers_within_0.05"],
        "N2b_configs_above_null": [c for c in CONFIGS if res["N2b"][c]["p"] < 0.05],
        **{f"N2c_{k}_configs_within_0.05": [c for c in CONFIGS if res["N2c"][f"{c}|{k}"]["loss_ms"] <= 0.05]
           for k in ("table", "kernel")}}
    print(json.dumps(res["verdicts"]))
    (HERE / "n2_results.json").write_text(json.dumps(res, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
