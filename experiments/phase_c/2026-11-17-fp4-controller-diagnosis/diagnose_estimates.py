"""Why do learned Q values favour switching NMS placement? FP4 PP KITTI. Scratch analysis, not committed.
Env A: measured traces. Env B: per-frame common latency kept, setting effect = constant train-mean offset (no per-frame
setting noise). Env C: fully constant per-setting latency (train means). In B and C the correct policy is known: hold CPU@0.5."""
import copy, json, statistics as st, sys
from pathlib import Path
import numpy as np
import scripts.run_controllers as m
from src.autotuner.env import ACTIONS, SETTINGS, FIXED, Features, Quality, Traces, label, apply, run_episode

T = "fp4"; m.TIERS = (T,)
D = Path("experiments/phase_c/2026-11-16-controller-traces"); C = Path("experiments/phase_c/2026-11-15-calibration")
roles = {r: Traces([D / f"{T}-controller_{r}"]) for r in ("train", "test")}
q = Quality([C / T]); switch = json.loads((C / T / "run.json").read_text())["switch_cost_ms"]
fr = {r: roles[r].frames[T] for r in roles}
tr = roles["train"]
offset = {s: st.mean(tr.latency(T, f, s) - tr.latency(T, f, FIXED) for f in fr["train"]) for s in SETTINGS}
mean_lat = {s: st.mean(tr.latency(T, f, s) for f in fr["train"]) for s in SETTINGS}


def variant(traces, frames, kind):
    v = copy.copy(traces); v.lat = dict(traces.lat)
    for f in frames:
        base = traces.latency(T, f, FIXED)
        for s in SETTINGS:
            v.lat[(T, f, label(s))] = base + offset[s] if kind == "B" else mean_lat[s]
    return v


run = json.loads(Path(sys.argv[1]).joinpath("run.json").read_text())
chosen = run["chosen_kernel"]
for env in ("A", "B", "C"):
    train = tr if env == "A" else variant(tr, fr["train"], env)
    test = roles["test"] if env == "A" else variant(roles["test"], fr["test"], env)
    feats = Features(train, (T,), fr["train"], q)
    cont = np.array([feats.vector(T, FIXED, {"prev_total_ms": train.latency(T, f, FIXED), "prev_share": train.share(T, f, FIXED)},
                                  train.points[f])[10:] for f in fr["train"]])
    edges = [np.quantile(cont[:, i], (0.25, 0.5, 0.75)) for i in range(cont.shape[1])]
    print(f"===== env {env}")
    for kind, params in (("kernel", chosen), ("table", {"epsilon": run["chosen_table_epsilon"]})):
        lats, picks, holdgap, sw = [], {}, [], []
        for seed in range(5):
            L = m.make(kind, params, feats, edges, seed)
            m.pretrain(L, train, q, feats, fr["train"], seed, switch)
            L.epsilon = 0.0
            rec = run_episode(test, q, feats, T, m.order(fr["test"], T, f"eval{seed}"), L, switch, learn=False)
            lats.append(st.mean(r["latency_ms"] for r in rec))
            for r in rec: picks[r["setting"]] = picks.get(r["setting"], 0) + 1
            # at CPU@0.5 states: two hold actions (should be equal), and switch-to-GPU minus hold
            for f in fr["test"][:200]:
                v = feats.vector(T, FIXED, {"prev_total_ms": test.latency(T, f, FIXED), "prev_share": test.share(T, f, FIXED)},
                                 test.points[f])
                h1, h2, g = L.value(v, ("nms", "cpu")), L.value(v, ("threshold", 0.5)), L.value(v, ("nms", "gpu"))
                if None not in (h1, h2, g):
                    holdgap.append(h1 - h2); sw.append(g - max(h1, h2))
        n = sum(picks.values())
        cover = {f"{a[0]}={a[1]}": int(min(L.count[a], L.cap)) for a in ACTIONS} if kind == "kernel" else len(L.q)
        print(f"  {kind:6} greedy mean {st.mean(lats):.3f} (fixed {st.mean(test.latency(T, f, FIXED) for f in fr['test']):.3f})"
              f"  at CPU@0.5 {sum(r == label(FIXED) for r in [])}"
              f"  picks {{{', '.join(f'{k}:{c/n:.2f}' for k, c in sorted(picks.items()))}}}")
        print(f"         hold-vs-hold Q gap: mean {np.mean(holdgap):+.2f}, sd {np.std(holdgap):.2f} | "
              f"Q(gpu)-Q(best hold): mean {np.mean(sw):+.2f}, frac>0 {np.mean(np.array(sw) > 0):.2f} | "
              f"true gap (offset/(1-g)) {-offset[('gpu', 0.5)] / (1 - m.GAMMA):+.2f} | memory {cover}")
