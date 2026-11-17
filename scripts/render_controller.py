"""Render T3 (controller effectiveness), T4 (Q-learning robustness) and F4 (convergence, sensitivity) for PointPillars/KITTI.

Inputs (all committed): experiments/phase_c/2026-11-17-controller-evaluation/{results,accuracy,sensitivity,
convergence_seeds}.csv and openpcdet-default/accuracy.csv. Latency deltas are against the fixed CPU@0.5 policy of the same
tier; "total" includes per-frame controller decision and update time. mAP is KITTI 3D AP_R40 moderate averaged over Car,
Pedestrian and Cyclist on the 500 test frames. Usage: python3 scripts/render_controller.py
"""
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EVAL = Path("experiments/phase_c/2026-11-17-controller-evaluation")
TIERS = ("fp16", "bf16", "fp8", "int8", "fp4")
TOL = 0.5  # scripts/controller_convergence.py
POLICIES = [("fixed", "Fixed CPU@0.5 (no autotuner)"), ("rule", "Rule-based"), ("table_q", "Plain-table TQL"),
            ("kernel_q", "Kernel TQL"), ("kernel_q_gamma0", r"Kernel TQL, $\gamma=0$"),
            ("kernel_q_uniform", "Kernel TQL, uniform weights"),
            ("kernel_q_no_stage_features", "Kernel TQL, no stage features")]
f = lambda x: float(x) if x not in ("", None) else None


def load():
    rows = defaultdict(list)
    for r in csv.DictReader((EVAL / "results.csv").open()):
        rows[(r["policy"], r["tier"])].append(r)
    acc = defaultdict(list)
    for path in (EVAL / "accuracy.csv", EVAL / "openpcdet-default" / "accuracy.csv"):
        for r in csv.DictReader(path.open()):
            acc[(r["policy"], r["tier"])].append(float(r["map_moderate"]))
    return rows, acc


def t3(rows, acc):
    fixed = {t: st.mean(f(r["mean_latency_ms"]) for r in rows[("fixed", t)]) for t in TIERS}
    fixed_map = {t: st.mean(acc[("fixed", t)]) for t in TIERS}
    lines = [r"\begin{tabular}{l" + "r" * len(TIERS) + "rrr}", r"\toprule",
             r" & \multicolumn{5}{c}{Mean latency (ms; rows below: change vs.\ fixed)} & Overhead & mAP change & Deadline \\",
             "Policy & " + " & ".join(t.upper() for t in TIERS) + r" & (ms/frame) & (points) & met \\", r"\midrule"]
    for key, name in POLICIES:
        cells = []
        for t in TIERS:
            v = [f(r["mean_latency_ms"]) for r in rows[(key, t)]]
            cells.append(f"{fixed[t]:.3f}" if key == "fixed" else f"{st.mean(v) - fixed[t]:+.3f}")
        overhead = st.mean(f(r["decision_ms_mean"]) + f(r["update_ms_mean"]) for t in TIERS for r in rows[(key, t)])
        change = [st.mean(acc[(key, t)]) - fixed_map[t] for t in TIERS]
        misses = sum(int(f(r["deadline_misses"])) for t in TIERS for r in rows[(key, t)])
        mchange = "0" if key == "fixed" else f"{min(change):+.2f} to {max(change):+.2f}"
        lines.append(f"{name} & " + " & ".join(cells) + f" & {overhead:.3f} & {mchange} & {'100' if misses == 0 else '?'}\\% \\\\")
    ref = []
    for t in TIERS:  # undiscounted hindsight reference: frame time only, same frame orders as the fixed rows
        fr = rows[("fixed", t)]
        ref.append(st.mean(f(r["mean_latency_gap_to_undiscounted_reference_ms"]) for r in fr))
    lines.append("Hindsight reference & " + " & ".join(f"{-g:+.3f}" for g in ref) + r" & -- & -- & 100\% \\")
    dflt = [st.mean(f(r["mean_latency_ms"]) for r in rows[("openpcdet_default_gpu@0.1", t)]) - fixed[t] for t in TIERS]
    dmap = [st.mean(acc[("openpcdet_default_gpu@0.1", t)]) - fixed_map[t] for t in TIERS]
    dmiss = sum(int(f(r["deadline_misses"])) for t in TIERS for r in rows[("openpcdet_default_gpu@0.1", t)])
    lines.append("OpenPCDet default (GPU@0.1) & " + " & ".join(f"{d:+.3f}" for d in dflt)
                 + f" & 0 & {min(dmap):+.2f} to {max(dmap):+.2f} & {'100' if dmiss == 0 else '?'}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def stabilization():
    runs = defaultdict(list)
    for r in csv.DictReader((EVAL / "convergence_seeds.csv").open()):
        runs[(r["learner"], int(r["seed"]))].append((int(r["updates"]), f(r["max_abs_change"])))
    out = {}
    for (learner, seed), pts in runs.items():
        changes = [c if c is not None else np.inf for _, c in pts]
        at = next((pts[i][0] for i in range(len(changes)) if all(c < TOL for c in changes[i:])), None)
        late = changes[len(changes) // 2:]
        out.setdefault(learner, []).append((at, max(late)))
    return runs, out


def t4(rows, acc):
    _, stab = stabilization()
    sens = list(csv.DictReader((EVAL / "sensitivity.csv").open()))
    fixed = {t: st.mean(f(r["mean_latency_ms"]) for r in rows[("fixed", t)]) for t in TIERS}
    fixed_map = {t: st.mean(acc[("fixed", t)]) for t in TIERS}

    def per_seed(key, metric):
        seeds = sorted({r["seed"] for t in TIERS for r in rows[(key, t)]})
        return [st.mean(metric(r, t) for t in TIERS for r in rows[(key, t)] if r["seed"] == s) for s in seeds]

    def pm(v, fmt="{:+.3f}"):
        return fmt.format(st.mean(v)) + r" $\pm$ " + "{:.3f}".format(st.pstdev(v))
    cols = {}
    for key in ("table_q", "kernel_q"):
        total = per_seed(key, lambda r, t: f(r["mean_latency_ms"]) - fixed[t])
        frame = per_seed(key, lambda r, t: f(r["modelled_mean_latency_ms"]) - fixed[t])
        gap = per_seed(key, lambda r, t: 100 * f(r["gap_to_reference"]) / abs(f(r["reference_return"])))
        closure = [f(r["gap_closure"]) for t in TIERS for r in rows[(key, t)] if f(r["gap_closure"]) is not None]
        viol = sum(int(f(r["lookup_violations"])) for t in TIERS for r in rows[(key, t)])
        miss = sum(int(f(r["deadline_misses"])) for t in TIERS for r in rows[(key, t)])
        accv = sum(fixed_map[t] - m >= 1.0 for t in TIERS for m in acc[(key, t)])
        groups = sum(len(acc[(key, t)]) for t in TIERS)
        done = [a for a, _ in stab[key] if a is not None]
        cols[key] = [pm(total), pm(frame), pm(gap, "{:.3f}"), f"{min(closure):+.2f} to {max(closure):+.2f}",
                     str(viol), f"{accv} of {groups}", str(miss),
                     (f"{st.mean(done):,.0f} $\\pm$ {st.pstdev(done):,.0f} ({len(done)}/5)" if done else "not stabilized"),
                     f"{st.mean(m for _, m in stab[key]):.2f}"]
    lat = [float(r["mean_latency_ms"]) for r in sens]
    cols["kernel_q"].append(f"{max(lat) - min(lat):.3f} ms over 27 settings")
    cols["table_q"].append(r"$\epsilon$ only (3 settings)")
    names = ["Latency vs.\\ fixed, with overhead (ms)", "Frame time vs.\\ fixed (ms)",
             "Return gap to hindsight reference (\\%)", "Gap closure (range over tiers)", "Safety (lookup) violations",
             "Accuracy violations ($\\geq$1 point)", "Deadline misses", "Updates until Q estimates stabilize",
             "Largest second-half Q change", "Validation latency spread (sensitivity grid)"]
    lines = [r"\begin{tabular}{lrr}", r"\toprule", r"Metric (5 seeds $\times$ 5 tiers) & Plain-table TQL & Kernel TQL \\", r"\midrule"]
    lines += [f"{n} & {a} & {b} \\\\" for n, a, b in zip(names, cols["table_q"], cols["kernel_q"])]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def f4():
    runs, _ = stabilization()
    sens = list(csv.DictReader((EVAL / "sensitivity.csv").open()))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.6, 1]})
    for learner, label, color in (("table_q", "Plain-table TQL", "#c05a2a"), ("kernel_q", "Kernel TQL", "#2a6fc0")):
        seeds = [runs[(learner, s)] for s in range(5)]
        x = [u for u, _ in seeds[0]]
        y = np.array([[c if c is not None else np.inf for _, c in s] for s in seeds])
        y = np.maximum.accumulate(y[:, ::-1], axis=1)[:, ::-1]  # largest change from this checkpoint onward
        y[~np.isfinite(y)] = np.nan
        m, sd = np.nanmean(y, 0), np.nanstd(y, 0)
        a.plot(x, m, color=color, lw=1, label=label)
        a.fill_between(x, np.clip(m - sd, 1e-3, None), m + sd, color=color, alpha=.2, lw=0)
    a.axhline(TOL, color="k", ls="--", lw=.8, label=f"Tolerance ({TOL} Q-units)")
    a.set_yscale("log"); a.set_xlabel("Pretraining updates"); a.set_ylabel("Largest later |change in Q|")
    a.set_title("(a) Estimate stability, mean ± sd over 5 seeds", fontsize=8); a.legend(fontsize=6.5, frameon=False)
    sig, ks = sorted({float(r["sigma"]) for r in sens}), sorted({int(r["k"]) for r in sens})
    grid = np.array([[st.mean(float(r["mean_latency_ms"]) for r in sens if float(r["sigma"]) == s and int(r["k"]) == k)
                      for k in ks] for s in sig])
    b.pcolormesh(np.arange(len(ks) + 1) - .5, np.arange(len(sig) + 1) - .5, grid, cmap="Blues")  # vector cells
    b.invert_yaxis()
    for i in range(len(sig)):
        for j in range(len(ks)):
            b.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", fontsize=7,
                   color="white" if grid[i, j] > grid.mean() else "black")
    b.set_xticks(range(len(ks)), ks); b.set_yticks(range(len(sig)), sig)
    b.set_xlabel("Neighbours k"); b.set_ylabel(r"Bandwidth $\sigma$")
    b.set_title("(b) Validation latency (ms), mean over ε", fontsize=8)
    for ax in (a, b):
        ax.tick_params(labelsize=7); ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"results/figures/qlearning_robustness_summary.{ext}", dpi=200)


def main():
    rows, acc = load()
    Path("results/tables/autotuner_effectiveness_table.tex").write_text(t3(rows, acc))
    Path("results/tables/qlearning_robustness_table.tex").write_text(t4(rows, acc))
    f4()


if __name__ == "__main__":
    main()
