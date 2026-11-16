"""F7 (FP4 speedup vs layer width) and the microbenchmark-to-pipeline link, from committed break-even data.

Pipeline link: per forward, sum (FP4 pack+GEMM - FP16* mm) over every recorded LiDAR GEMM call and compare with
the Phase B backbone-stage difference FP4 - matched FP16* (mean over the 200 sweep frames, same frames as T2).
"""
import collections
import csv
import glob
import json
from pathlib import Path
import statistics
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import yaml
from scripts.fp4_breakeven_model import speedup
from scripts.render_active_study import AXIS, CONFIG_STYLE, GRID, INK, INK_2, MUTED, SURFACE

D = Path("experiments/phase_b/2026-11-16-fp4-breakeven")
CONFIGS = ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti")
# Packed GEMM launches per backbone forward, from T5 (experiments/phase_b/2026-11-15-speedup-evidence/output.txt (4)).
GEMMS_PER_FORWARD = {"pointpillars_kitti": 19, "second_kitti": 26, "pointpillars_nuscenes": 19, "dsvt_kitti": 78}
PHASE_B = {"pointpillars_kitti": "2026-11-01-pointpillars_kitti", "second_kitti": "2026-11-01-second_kitti",
           "pointpillars_nuscenes": "2026-11-02-pointpillars_nuscenes", "dsvt_kitti": "2026-11-03-dsvt_kitti"}


def medians(runs):
    """(m, n, k) -> per-kernel CUDA median across runs (median of the per-run medians)."""
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    for run in runs:
        for r in json.loads(Path(run).read_text())["rows"]:
            for key in ("fp16_mm", "fp4_pack", "fp4_gemm", "fp4_pack_gemm"):
                rows[(r["m"], r["n"], r["k"])][key].append(r[key]["cuda_median_ms"])
            rows[(r["m"], r["n"], r["k"])]["held_out"] = r["held_out"]
    return rows


def phase_b_backbone(config):
    """Mean per-frame backbone marginal ms for FP4 and its matched FP16* job (evidence.py, section 1)."""
    per = collections.defaultdict(dict)
    for f in glob.glob(f"experiments/phase_b/{PHASE_B[config]}/shards/*/results.csv"):
        job = f.split("/")[-2].rsplit("-f0", maxsplit=1)[0]
        rows = {(r["frame_id"], r["stage"], r["measurement"]): float(r["latency_median_ms"]) for r in csv.DictReader(open(f))}
        for (frame, stage, m), v in rows.items():
            if stage == "backbone" and m == "ablation":
                per[job][frame] = rows[(frame, "full", "full")] - v
    matched = next(job for job in per if "-matched-" in job and "fp4" in job.split("-matched-")[1].split("-"))
    frames = sorted(set(per["fp4"]) & set(per[matched]))
    return statistics.mean(per["fp4"][f] for f in frames), statistics.mean(per[matched][f] for f in frames), len(frames)


def main():
    runs = sorted(glob.glob(str(D / "confirm-*.json")))
    if len(runs) != 3:
        sys.exit("expected three confirmation runs")
    data = medians(runs)
    t = lambda s, key: statistics.median(data[s][key])
    lines = ["Microbenchmark vs pipeline (per backbone forward; three runs, median of medians)"]
    observed = {}
    for config in CONFIGS:
        record = json.loads((D / f"shapes-{config}.json").read_text())
        calls = collections.Counter(tuple(c) for f in record["frames"] for c in f["calls"])
        forwards = sum(calls.values()) / GEMMS_PER_FORWARD[config]
        observed[config] = calls
        delta = sum(c * (t(s, "fp4_pack_gemm") - t(s, "fp16_mm")) for s, c in calls.items()) / forwards
        pack = sum(c * t(s, "fp4_pack") for s, c in calls.items()) / forwards
        fp4, fp16, frames = phase_b_backbone(config)
        lines.append(f"  {config:22s} GEMM-path delta {delta:+.2f} ms (packing {pack:.2f} ms) | Phase B backbone "
                     f"FP4 {fp4:.2f} - FP16* {fp16:.2f} = {fp4 - fp16:+.2f} ms ({frames} frames) | explains "
                     f"{100 * delta / (fp4 - fp16):.0f}%")
    text = "\n".join(lines)
    print(text)
    (D / "pipeline_link.txt").write_text(text + "\n")

    params = {k: v for k, v in json.loads((D / "prediction.json").read_text())["parameters_log"].items()}
    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    widths = [2 ** (i / 8) for i in range(32, 105)]
    for k, style in ((256, "--"), (1152, "-")):
        ax.plot(widths, [speedup(params, 65536, n, k) for n in widths], style, color=MUTED, lw=1.3, zorder=1)
        held = sorted((s for s in data if data[s]["held_out"] and s[2] == k and s[0] == 65536), key=lambda s: s[1])
        ax.plot([s[1] for s in held], [t(s, "fp16_mm") / t(s, "fp4_pack_gemm") for s in held], ls="",
                marker="o", ms=6, color=INK, mfc=INK if k == 1152 else SURFACE, mew=1.2, zorder=4)
    for i, config in enumerate(CONFIGS):
        color, marker, name = CONFIG_STYLE[config]
        shapes = sorted(observed[config])
        ax.plot([s[1] * (1 + .05 * (i - 1.5)) for s in shapes], [t(s, "fp16_mm") / t(s, "fp4_pack_gemm") for s in shapes],
                ls="", marker=marker, ms=4.5, color=color, alpha=.75, zorder=3)
    ax.axhline(1, color=INK_2, lw=.8, zorder=2)
    ax.text(5000, 1.04, "FP4 faster", color=INK_2, fontsize=7.5, ha="right", va="bottom")
    ax.text(5000, .96, "FP16* faster", color=INK_2, fontsize=7.5, ha="right", va="top")
    ax.set(xscale="log", yscale="log", xlim=(12, 5200), ylim=(.1, 6))
    ax.set_xticks([16, 32, 64, 128, 256, 512, 1024, 2048, 4096], ["16", "32", "64", "128", "256", "512", "1024", "2048", "4096"])
    ax.set_yticks([.125, .25, .5, 1, 2, 4], ["0.125x", "0.25x", "0.5x", "1x", "2x", "4x"])
    ax.minorticks_off()
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.set_xlabel("GEMM output width N (output channels)", color=INK_2, fontsize=8.5)
    ax.set_ylabel("FP4 (pack + GEMM) speedup over FP16*", color=INK_2, fontsize=8.5)
    ax.set_title("Unfused FP4 pays off only on wide layers; LiDAR backbone layers are narrow", color=INK, fontsize=10,
                 loc="left", weight="bold")
    handles = [Line2D([], [], ls="", marker=CONFIG_STYLE[c][1], color=CONFIG_STYLE[c][0], ms=6, label=CONFIG_STYLE[c][2])
               for c in CONFIGS]
    handles += [Line2D([], [], ls="", marker="o", color=INK, ms=6, label="Held-out, K=1152"),
                Line2D([], [], ls="", marker="o", color=INK, mfc=SURFACE, ms=6, label="Held-out, K=256"),
                Line2D([], [], color=MUTED, label="Model, K=1152"), Line2D([], [], ls="--", color=MUTED, label="Model, K=256")]
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False, fontsize=7.5, labelcolor=INK_2)
    fig.tight_layout(rect=(0, .12, 1, 1))
    root = Path("results/figures")
    for ext in ("pdf", "png"):
        fig.savefig(root / ("fp4_breakeven_by_width." + ext), dpi=180, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    caption = (
        "F7: FP4 speedup over the lowered FP16* GEMM (torch.mm, decision D1) versus GEMM output width N, RTX 5080, "
        "CUDA-event medians (10 warmups, 100 repeats), median over three independent runs. FP4 includes per-call "
        "activation packing (unfused). Coloured markers: every packed GEMM shape the four FP4 backbones issue "
        "(small horizontal offsets separate configs). Black markers: held-out shapes at M=65,536 with (N, K) never "
        "seen when the roofline model (grey lines) was fitted and its predictions committed. Pre-declared confirmation passed: measured break-even "
        "N = 436-859 (predicted 365-698; model ~16% optimistic for FP4); LiDAR backbone GEMMs are N=16-256 apart from a few wide layers. Synthetic operands "
        "with the real shapes; FP16* excludes its cast; a fused quantizer (prior art) was not measured.")
    path = root / "captions.yaml"
    if "fp4_breakeven_by_width" not in yaml.safe_load(path.read_text()):  # append only; leave other captions untouched
        with path.open("a") as stream:
            stream.write(yaml.safe_dump({"fp4_breakeven_by_width": caption}, width=100))


if __name__ == "__main__":
    main()
