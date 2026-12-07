"""B (STATUS 2026-12-03, pre-registered): point-budget controllers on the recorded PP KITTI traces (CPU).
  python experiments/phase_c/2026-12-07-point-budget-clean/b_eval.py
Actions set the next frame's budget b in {1.0, 0.75, 0.5, 0.25}. Reward r = -latency_ms + lambda * TP_f (deadline
penalty as in env.reward; no accuracy lookup mask). State: tier one-hot (5 slots, as the NMS controllers), budget
one-hot, a zero pad to 10 one-hot slots, then the previous frame's latency and the current frame's raw point count,
standardized on train. Same learners and hyperparameters as A (binned TQL; fast kernel TQL, sigma 0.5, k 25, epsilon
0.02, gamma 0.9, 10 offline epochs on train, online on test, 5 seeds). Best static budget chosen on validation;
per-frame hindsight oracle as the upper bound. Writes b_results.json and b_settings.json."""
import csv
import json
import sys
from pathlib import Path
import statistics
import numpy as np
from scripts.run_controllers import EPOCHS, OFFLINE_EPSILON, RADIUS, ALPHA, GAMMA, order
from src.autotuner import learners
from src.autotuner.env import TIERS as ALL_TIERS, reward

HERE = Path(__file__).parent
TIERS, BUDGETS, LAMBDAS, SEEDS = ("fp16", "int8", "fp4"), (1.0, 0.75, 0.5, 0.25), (0.05, 0.2, 1.0), 5
# exploratory (not pre-registered): `b_eval.py 5 10` writes b_results_explore.json / b_settings_explore.json
SUFFIX = ""
if len(sys.argv) > 1:
    LAMBDAS, SUFFIX = tuple(float(x) for x in sys.argv[1:]), "_explore"
ACTIONS = tuple(("budget", b) for b in BUDGETS)
learners.ACTIONS = ACTIONS  # learners key their memories and break ties by this tuple
TP = json.loads((HERE / "frame_tp.json").read_text())


def load(tier, role):
    lat, points, frames = {}, {}, []
    for row in csv.DictReader((HERE / "traces" / f"{tier}-controller_{role}" / "results.csv").open()):
        lat[(row["frame_id"], float(row["budget"]))] = float(row["latency_median_ms"])
        points[row["frame_id"]] = float(row["points"])
        if row["frame_id"] not in frames:
            frames.append(row["frame_id"])
    return lat, points, frames


def main():
    data = {(t, r): load(t, r) for t in TIERS for r in ("train", "validation", "test")}
    train_lat = [v for t in TIERS for v in data[(t, "train")][0].values()]
    train_pts = [v for t in TIERS for v in data[(t, "train")][1].values()]
    mu, sd = (np.mean(train_lat), np.std(train_lat)), (np.mean(train_pts), np.std(train_pts))

    def vec(tier, budget, prev_ms, pts):
        onehot = [float(tier == t) for t in ALL_TIERS] + [float(budget == b) for b in BUDGETS] + [0.0]
        return np.array(onehot + [(prev_ms - mu[0]) / sd[0], (pts - mu[1]) / sd[1]])

    def tp(tier, role, f, b):
        return TP[f"{tier}|{role}"][f][str(b)]

    def r(tier, role, f, b, lam):
        return reward(data[(tier, role)][0][(f, b)], 0.0) + lam * tp(tier, role, f, b)

    def episode(tier, role, frames, policy, lam):
        lat, pts, _ = data[(tier, role)]
        b, prev = 1.0, statistics.median(lat[(f, 1.0)] for f in frames)
        state, out = vec(tier, b, prev, pts[frames[0]]), []
        for t, f in enumerate(frames):
            action, overhead, _ = policy.act(state, list(ACTIONS))
            b = (action or ("budget", 1.0))[1]
            rew = r(tier, role, f, b, lam)
            terminal = t == len(frames) - 1
            nstate = None if terminal else vec(tier, b, lat[(f, b)], pts[frames[t + 1]])
            upd = policy.update(state, ("budget", b), rew, nstate, terminal, [] if terminal else list(ACTIONS))
            out.append({"frame": f, "budget": b, "latency": lat[(f, b)], "reward": rew, "overhead": overhead + upd,
                        "tp": tp(tier, role, f, b)})
            state = nstate
        return out

    cont = np.array([vec(t, 1.0, data[(t, "train")][0][(f, 1.0)], data[(t, "train")][1][f])[10:]
                     for t in TIERS for f in data[(t, "train")][2]])
    edges = [np.quantile(cont[:, i], (0.25, 0.5, 0.75)) for i in range(cont.shape[1])]
    dim = len(vec(TIERS[0], 1.0, 0.0, 0.0))
    results, settings = {}, {}
    for lam in LAMBDAS:
        def train(kind, seed):
            common = dict(gamma=GAMMA, alpha=ALPHA, epsilon=0.02, seed=seed)
            agent = learners.TableQ(edges=edges, **common) if kind == "table" else \
                learners.FastKernelQ(dim=dim, sigma=0.5, k=25, radius=RADIUS, **common)
            agent.offline, agent.epsilon = True, OFFLINE_EPSILON
            for epoch in range(EPOCHS):
                for tier in TIERS:
                    episode(tier, "train", order(data[(tier, "train")][2], tier, f"pre{seed}-{epoch}"), agent, lam)
                agent.repair()
            agent.offline, agent.epsilon = False, 0.02
            return agent
        agents = {(k, s): train(k, s) for k in ("table", "kernel") for s in range(SEEDS)}
        for tier in TIERS:
            val, test = data[(tier, "validation")][2], data[(tier, "test")][2]
            static = max(BUDGETS, key=lambda b: statistics.mean(r(tier, "validation", f, b, lam) for f in val))
            row = {"best_static": static,
                   "static_reward": statistics.mean(r(tier, "test", f, static, lam) for f in test),
                   "oracle_reward": statistics.mean(max(r(tier, "test", f, b, lam) for b in BUDGETS) for f in test),
                   "static_latency": statistics.mean(data[(tier, "test")][0][(f, static)] for f in test),
                   "static_tp": sum(tp(tier, "test", f, static) for f in test)}
            row["oracle_gain"] = row["oracle_reward"] - row["static_reward"]
            for kind in ("table", "kernel"):
                runs = []
                for seed in range(SEEDS):
                    rec = episode(tier, "test", order(test, tier, f"eval{seed}"), agents[(kind, seed)], lam)
                    settings[f"{kind}|{lam}|{tier}|{seed}"] = {x["frame"]: str(x["budget"]) for x in rec}
                    runs.append({"reward": statistics.mean(x["reward"] for x in rec),
                                 "overhead_ms": statistics.mean(x["overhead"] for x in rec),
                                 "latency_ms": statistics.mean(x["latency"] for x in rec),
                                 "tp": sum(x["tp"] for x in rec),
                                 **{f"share_{b}": statistics.mean(x["budget"] == b for x in rec) for b in BUDGETS}})
                m = {k: statistics.mean(x[k] for x in runs) for k in runs[0]}
                m["net_minus_static"] = m["reward"] - m["overhead_ms"] - row["static_reward"]
                row[kind] = m
            results[f"{lam}|{tier}"] = row
            print(lam, tier, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if not isinstance(v, dict)},
                  {k: {a: round(b, 3) for a, b in row[k].items()} for k in ("table", "kernel")}, flush=True)
    summary = {}
    for lam in LAMBDAS:
        rows = [results[f"{lam}|{t}"] for t in TIERS]
        b1 = any(x["oracle_gain"] > 0.18 for x in rows)
        summary[str(lam)] = {"B1_oracle_gain_ms": [x["oracle_gain"] for x in rows], "B1_holds": b1,
                             "B2_kernel_tiers_won": sum(x["kernel"]["net_minus_static"] > 0 for x in rows),
                             "B2_table_tiers_won": sum(x["table"]["net_minus_static"] > 0 for x in rows)}
    print(json.dumps(summary, indent=1))
    (HERE / f"b_results{SUFFIX}.json").write_text(json.dumps({"rows": results, "summary": summary}, indent=1) + "\n")
    (HERE / f"b_settings{SUFFIX}.json").write_text(json.dumps(settings) + "\n")


if __name__ == "__main__":
    main()
