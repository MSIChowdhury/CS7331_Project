"""A (STATUS 2026-12-03, pre-registered): controllers with an accuracy-aware reward on the PP KITTI traces (CPU).
  python experiments/phase_c/2026-12-03-accuracy-reward/a_eval.py
Reward r = base reward (latency, drop and deadline penalties, unchanged) + lambda * TP_f of the executed threshold
(frame_tp.json). Same traces, roles, safety lookup, features, kernel hyperparameters (sigma 0.5, k 25, epsilon 0.02,
chosen on validation in 2026-11-21-f3-controller-evaluation) and table epsilon as the reported F3 evaluation.
Policies per lambda: best static setting (chosen on validation), per-frame hindsight oracle (upper bound: per-frame best
eligible setting, no one-knob or switch constraint), binned TQL and fast kernel TQL (pretrained on train, online on
test, 5 seeds). A3: random mixture with the learner's own fraction of frames at threshold 0.3. Writes a_results.json
and a_settings.json (executed settings for test-mAP scoring by a_map.py)."""
import json
from pathlib import Path
import random
import statistics
import numpy as np
from scripts.run_controllers import EPOCHS, OFFLINE_EPSILON, RADIUS, ALPHA, GAMMA, order
from src.autotuner.env import ACTIONS, FIXED, SETTINGS, TIERS, Features, Quality, Traces, apply, fallback_action, label, reward
from src.autotuner.learners import FastKernelQ, TableQ

HERE = Path(__file__).parent
INPUTS = Path("experiments/phase_c/2026-11-21-f3-controller-inputs")
LAMBDAS, SEEDS, DRAWS = (0.05, 0.2, 1.0), 5, 1000
TP = json.loads((HERE / "frame_tp.json").read_text())


def tp(tier, role, frame, setting):
    return TP[f"{tier}|{role}"][frame][str(setting[1])]


def episode(traces, role, quality, features, tier, frames, policy, lam, switch_ms, learn=True):
    """env.run_episode with the accuracy term added to the reward."""
    setting, records = FIXED, []
    previous = features.initial(tier, setting)
    eligible = lambda s: [a for a in ACTIONS if quality.eligible(tier, apply(s, a))]
    state = features.vector(tier, setting, previous, traces.points.get(frames[0], 0.0))
    for t, frame in enumerate(frames):
        choices = eligible(setting)
        action, overhead, _ = policy.act(state, choices)
        if action is None:
            action = fallback_action(setting)
        nxt = apply(setting, action)
        latency = traces.latency(tier, frame, nxt) + (switch_ms if nxt != setting else 0.0)
        r = reward(latency, quality.drop[(tier, nxt)]) + lam * tp(tier, role, frame, nxt)
        terminal = t == len(frames) - 1
        previous = {"prev_total_ms": latency, "prev_share": traces.share(tier, frame, nxt)}
        nstate = None if terminal else features.vector(tier, nxt, previous, traces.points.get(frames[t + 1], 0.0))
        upd = policy.update(state, action, r, nstate, terminal, [] if terminal else eligible(nxt)) if learn else 0.0
        records.append({"frame": frame, "setting": nxt, "latency": latency, "reward": r, "overhead": overhead + upd,
                        "tp": tp(tier, role, frame, nxt)})
        setting, state = nxt, nstate
    return records


def main():
    roles = {r: Traces([INPUTS / "traces" / f"{t}-controller_{r}" for t in TIERS]) for r in ("train", "validation", "test")}
    quality = Quality([INPUTS / "calibration" / t for t in TIERS])
    switch_ms = statistics.median(json.loads((INPUTS / "calibration" / t / "run.json").read_text())["switch_cost_ms"]
                                  for t in TIERS)
    frames = {r: roles[r].frames[TIERS[0]] for r in roles}
    features = Features(roles["train"], TIERS, frames["train"], quality)
    cont = np.array([features.vector(t, FIXED, {"prev_total_ms": roles["train"].latency(t, f, FIXED),
                                                "prev_share": roles["train"].share(t, f, FIXED)},
                                     roles["train"].points[f])[10:] for t in TIERS for f in frames["train"]])
    edges = [np.quantile(cont[:, i], (0.25, 0.5, 0.75)) for i in range(cont.shape[1])]
    dim = len(features.vector(TIERS[0], FIXED, features.initial(TIERS[0], FIXED), 0.0))

    def frame_reward(role, tier, f, s, lam):
        return reward(roles[role].latency(tier, f, s), quality.drop[(tier, s)]) + lam * tp(tier, role, f, s)

    out, settings = {}, {}
    for lam in LAMBDAS:
        def learner(kind, seed):
            common = dict(gamma=GAMMA, alpha=ALPHA, epsilon=0.02, seed=seed)
            agent = TableQ(edges=edges, **common) if kind == "table" else \
                FastKernelQ(dim=dim, sigma=0.5, k=25, radius=RADIUS, **common)
            agent.offline, agent.epsilon = True, OFFLINE_EPSILON
            for epoch in range(EPOCHS):
                for tier in TIERS:
                    episode(roles["train"], "train", quality, features, tier,
                            order(frames["train"], tier, f"pre{seed}-{epoch}"), agent, lam, switch_ms)
                agent.repair()
            agent.offline, agent.epsilon = False, 0.02
            return agent
        agents = {(k, s): learner(k, s) for k in ("table", "kernel") for s in range(SEEDS)}
        for tier in TIERS:
            ok = [s for s in SETTINGS if quality.eligible(tier, s)]
            static = max(ok, key=lambda s: statistics.mean(frame_reward("validation", tier, f, s, lam)
                                                           for f in frames["validation"]))
            test = frames["test"]
            row = {"best_static": label(static),
                   "static_reward": statistics.mean(frame_reward("test", tier, f, static, lam) for f in test),
                   "oracle_reward": statistics.mean(max(frame_reward("test", tier, f, s, lam) for s in ok) for f in test),
                   "static_tp": sum(tp(tier, "test", f, static) for f in test),
                   "static_latency": statistics.mean(roles["test"].latency(tier, f, static) for f in test)}
            row["oracle_gain"] = row["oracle_reward"] - row["static_reward"]
            for kind in ("table", "kernel"):
                runs = []
                for seed in range(SEEDS):
                    rec = episode(roles["test"], "test", quality, features, tier, order(test, tier, f"eval{seed}"),
                                  agents[(kind, seed)], lam, switch_ms)
                    settings[f"{kind}|{lam}|{tier}|{seed}"] = {r["frame"]: label(r["setting"]) for r in rec}
                    low = [r["frame"] for r in rec if r["setting"][1] == 0.3]
                    rng = random.Random(f"{kind}{lam}{tier}{seed}")
                    draws = [sum(tp(tier, "test", f, ("cpu", 0.3 if f in pick else 0.5)) for f in test)
                             for pick in (set(rng.sample(test, len(low))) for _ in range(DRAWS))]
                    own = sum(r["tp"] for r in rec)
                    runs.append({"reward": statistics.mean(r["reward"] for r in rec),
                                 "overhead_ms": statistics.mean(r["overhead"] for r in rec),
                                 "latency_ms": statistics.mean(r["latency"] for r in rec), "tp": own,
                                 "share_low": len(low) / len(rec), "mix_tp_mean": statistics.mean(draws),
                                 "mix_p": sum(d >= own for d in draws) / DRAWS})
                m = {k: statistics.mean(r[k] for r in runs) for k in runs[0]}
                m["net_minus_static"] = m["reward"] - m["overhead_ms"] - row["static_reward"]
                m["beats_mix"] = sum(r["mix_p"] < 0.05 for r in runs)
                row[kind] = m
            out[f"{lam}|{tier}"] = row
            print(lam, tier, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                                         if not isinstance(v, dict)}),
                  {k: {a: round(b, 3) for a, b in row[k].items()} for k in ("table", "kernel")}, flush=True)
    summary = {}
    for lam in LAMBDAS:
        rows = [out[f"{lam}|{t}"] for t in TIERS]
        summary[str(lam)] = {"A1_oracle_gain_ms": [r["oracle_gain"] for r in rows],
                             "A1_holds": any(r["oracle_gain"] > 0.18 for r in rows),
                             "A2_kernel_tiers_won": sum(r["kernel"]["net_minus_static"] > 0 for r in rows),
                             "A2_table_tiers_won": sum(r["table"]["net_minus_static"] > 0 for r in rows),
                             "A3_kernel_tiers": sum(r["kernel"]["beats_mix"] >= 3 for r in rows)}
    print(json.dumps(summary, indent=1))
    (HERE / "a_results.json").write_text(json.dumps({"rows": out, "summary": summary}, indent=1) + "\n")
    (HERE / "a_settings.json").write_text(json.dumps(settings) + "\n")


if __name__ == "__main__":
    main()
