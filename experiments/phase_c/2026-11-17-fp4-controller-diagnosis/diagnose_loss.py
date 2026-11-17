"""FP4-only diagnosis of why kernel/table Q lose to the fixed CPU@0.5 policy. Scratch analysis, not committed."""
import json, statistics as st, sys
from pathlib import Path
import numpy as np
import scripts.run_controllers as m
from src.autotuner.env import SETTINGS, FIXED, Features, Quality, Traces, label, run_episode
from src.autotuner.learners import Fixed
from src.autotuner.reference import hindsight

T = "fp4"
m.TIERS = (T,)
m.TIERS_ = None
D = Path("experiments/phase_c/2026-11-16-controller-traces")
C = Path("experiments/phase_c/2026-11-15-calibration")
roles = {r: Traces([D / f"{T}-controller_{r}"]) for r in ("train", "validation", "test")}
q = Quality([C / T])
switch = json.loads((C / T / "run.json").read_text())["switch_cost_ms"]
fr = {r: roles[r].frames[T] for r in roles}

print("== eligibility / calibration (drop pp, predicted ms)")
for s in SETTINGS:
    print(f"  {label(s):8} drop={q.drop[(T, s)]:.3f} pred={q.predicted[(T, s)]:.3f} eligible={q.eligible(T, s)}")

print("== static per-setting mean latency per role (ms), and diff vs fixed")
for r in roles:
    base = [roles[r].latency(T, f, FIXED) for f in fr[r]]
    out = []
    for s in SETTINGS:
        lat = [roles[r].latency(T, f, s) for f in fr[r]]
        d = np.array(lat) - np.array(base)
        out.append(f"{label(s)} {st.mean(lat):.3f} ({d.mean():+.3f}±{d.std():.3f})")
    print(f"  {r:10}", " | ".join(out))

print("== per-frame oracle (free switching, eligible only) vs fixed, test")
el = [s for s in SETTINGS if q.eligible(T, s)]
test = roles["test"]
orc = [min(test.latency(T, f, s) for s in el) for f in fr["test"]]
fx = [test.latency(T, f, FIXED) for f in fr["test"]]
print(f"  fixed {st.mean(fx):.3f}  oracle {st.mean(orc):.3f}  headroom {st.mean(fx) - st.mean(orc):.3f} ms")
best = [min(el, key=lambda s: test.latency(T, f, s)) for f in fr["test"]]
print("  oracle choice counts:", {label(s): best.count(s) for s in el})

print("== is the per-frame best setting predictable? split-half repeatability of per-frame diffs")
# Train and validation are different frames, so use: does a setting's per-frame advantage correlate with points?
for s in el:
    if s == FIXED: continue
    d = np.array([test.latency(T, f, s) - test.latency(T, f, FIXED) for f in fr["test"]])
    p = np.array([test.points.get(f, 0.0) for f in fr["test"]])
    lt = np.array([test.latency(T, f, FIXED) for f in fr["test"]])
    print(f"  {label(s):8} mean diff {d.mean():+.3f}, frac frames better {np.mean(d < 0):.2f}, "
          f"corr(diff, points)={np.corrcoef(d, p)[0,1]:+.2f}, corr(diff, fixed latency)={np.corrcoef(d, lt)[0,1]:+.2f}")

print("== decompose kernel_q / table_q loss on test (5 seeds)")
train = roles["train"]
feats = Features(train, (T,), fr["train"], q)
cont = np.array([feats.vector(T, FIXED, {"prev_total_ms": train.latency(T, f, FIXED), "prev_share": train.share(T, f, FIXED)},
                              train.points[f])[10:] for f in fr["train"]])
edges = [np.quantile(cont[:, i], (0.25, 0.5, 0.75)) for i in range(cont.shape[1])]
run = json.loads(Path(sys.argv[1]).joinpath("run.json").read_text())
chosen, teps = run["chosen_kernel"], run["chosen_table_epsilon"]
for kind, params in (("kernel", chosen), ("table", {"epsilon": teps})):
    for mode, eps, learn in (("greedy frozen", 0.0, False), ("explore frozen", params["epsilon"], False),
                             ("explore+learn (reported)", params["epsilon"], True), ("greedy+learn", 0.0, True)):
        lats, picks = [], {}
        for seed in range(5):
            L = m.make(kind, params, feats, edges, seed)
            m.pretrain(L, train, q, feats, fr["train"], seed, switch)
            L.epsilon = eps
            order = m.order(fr["test"], T, f"eval{seed}")
            rec = run_episode(test, q, feats, T, order, L, switch, learn=learn)
            lats.append(st.mean(r["latency_ms"] for r in rec))
            for r in rec: picks[r["setting"]] = picks.get(r["setting"], 0) + 1
        tot = sum(picks.values())
        print(f"  {kind:6} {mode:26} mean {st.mean(lats):.3f} ± {st.pstdev(lats):.3f}  vs fixed {st.mean(fx):+.3f}->"
              f"{st.mean(lats) - st.mean(fx):+.3f}  picks {{{', '.join(f'{k}:{v/tot:.2f}' for k, v in sorted(picks.items()))}}}")

print("== does the greedy Q rank settings correctly? mean Q per action at FIXED-setting states (seed 0 kernel)")
L = m.make("kernel", chosen, feats, edges, 0)
m.pretrain(L, train, q, feats, fr["train"], 0, switch)
from src.autotuner.env import ACTIONS, apply
for s in el:
    vals = {}
    for f in fr["test"][:200]:
        prev = {"prev_total_ms": test.latency(T, f, s), "prev_share": test.share(T, f, s)}
        v = feats.vector(T, s, prev, test.points[f])
        for a in ACTIONS:
            if q.eligible(T, apply(s, a)):
                x = L.value(v, a)
                if x is not None: vals.setdefault(label(apply(s, a)), []).append(x)
    print(f"  from {label(s):8}", {k: round(st.mean(v), 2) for k, v in vals.items()})
