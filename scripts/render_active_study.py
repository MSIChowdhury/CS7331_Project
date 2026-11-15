"""Render committed F1/F2/T2 and the Phase B ResultRows from the four reviewed matched summaries and the E4 synthesis.

Every number is shown against the matched FP16 of its backend family (D1) and against production FP16 (A5 rule).
Reads measured summaries only; verifies each source against its recorded hash and writes no new measurement.
"""
import argparse
import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import yaml
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.active_scope import ACTIVE_PRECISIONS as PRECISIONS, require_scope_identity
from src.pipeline.stage_harness import STAGES

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
STAGE_STYLE = dict(zip((*STAGES, "residual"), (("#2a78d6", "Preprocess + transfer"), ("#eb6834", "Encoder"),
                                               ("#1baf7a", "Adjustable backbone"), ("#eda100", "Head + NMS"),
                                               (AXIS, "Signed residual"))))
CONFIG_STYLE = {"pointpillars_kitti": ("#2a78d6", "o", "PointPillars / KITTI"),
                "second_kitti": ("#eb6834", "s", "SECOND / KITTI"),
                "pointpillars_nuscenes": ("#1baf7a", "^", "PointPillars / nuScenes"),
                "dsvt_kitti": (INK_2, "D", "DSVT / KITTI")}
# FP4 labels sit left of the points, on the empty side of the diagonal, clear of the cutoff line.
FP4_LABEL = {"pointpillars_kitti": ("PP KITTI", (-8, 6)), "second_kitti": ("SECOND", (-8, -3)),
             "pointpillars_nuscenes": ("PP nuScenes", (-8, 2)), "dsvt_kitti": ("DSVT", (-8, -7))}
E1_CUTOFF = 0.15


def load_summaries(paths):
    records, hashes = {}, {}
    for path in paths:
        record = json.loads(path.read_text())
        require_scope_identity(record)
        if record.get("kind") != "phase_b_matched_characterization_summary" or record.get("frames") != 200:
            raise ValueError("Complete 200-frame matched summary required: " + str(path))
        if set(record["tiers"]) != set(PRECISIONS):
            raise ValueError("Missing measured precision tier: " + str(path))
        key = record["pipeline"] + "_" + record["dataset"]
        if key in records:
            raise ValueError("Duplicate configuration summary: " + key)
        for source in record["sources"]:
            root = Path(source["run"])
            if sha256(root / "run.json") != source["run_sha256"]:
                raise ValueError("Measured source changed since synthesis: " + str(root))
            run = json.loads((root / "run.json").read_text())
            require_scope_identity(run)
            if (run.get("status") != "passed" or not run.get("study_results")
                    or sha256(root / "results.csv") != run["result_sha256"]
                    or sha256(root / "samples.csv") != run["sample_sha256"]):
                raise ValueError("Unverified measured source: " + str(root))
        records[key], hashes[key] = record, sha256(path)
    if set(records) != {s["id"] for s in CONFIGURATIONS}:
        raise ValueError("Committed four-config coverage is required")
    return records, hashes


def load_e4(path, hashes):
    e4 = json.loads(path.read_text())
    if e4.get("kind") != "phase_b_e4_synthesis":
        raise ValueError("E4 synthesis required")
    if {s["configuration"]: s["sha256"] for s in e4["sources"]} != hashes:
        raise ValueError("E4 was not synthesized from these summaries")
    return e4


def bar_groups(record):
    """Bars per backend family: own-family tiers beside production FP16, then each separate matched FP16 and its tiers."""
    tiers = record["tiers"]
    groups = [[("FP16" if t == "fp16" else t.upper(), tiers[t]) for t in PRECISIONS
               if tiers[t]["matched_fp16"] == "own FP16 cell"]]
    separate = {}
    for tier in PRECISIONS:
        if tiers[tier]["matched_fp16"] != "own FP16 cell":
            baseline = tiers[tier]["matched_fp16_summary"]
            family = separate.setdefault(json.dumps(baseline, sort_keys=True), [("FP16*", baseline)])
            family.append((tier.upper(), tiers[tier]))
    return groups + list(separate.values())


def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)


def render_f1(records, root):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharey=True, facecolor=SURFACE)
    for ax, spec in zip(axes.flat, CONFIGURATIONS):
        style_axis(ax)
        x, ticks, labels = 0.0, [], []
        for index, group in enumerate(bar_groups(records[spec["id"]])):
            if index:
                ax.axvline(x - .15, color=AXIS, lw=.6)
                x += .3
            for label, cell in group:
                top, bottom = 0.0, 0.0
                full = cell["full_mean_frame_median_ms"]
                for stage in (*STAGES, "residual"):
                    value = cell["marginal_share_pct"][stage] if stage != "residual" else (
                        100 * cell["nonadditivity_residual_ms"] / full)
                    start = top if value >= 0 else bottom
                    ax.bar(x, value, bottom=start, width=.74, color=STAGE_STYLE[stage][0], edgecolor=SURFACE, lw=1.2)
                    if stage == "backbone" and value >= 10:
                        ax.text(x, start + value / 2, f"{value:.0f}", ha="center", va="center", color="#ffffff", fontsize=7.5)
                    if value >= 0:
                        top += value
                    else:
                        bottom += value
                ax.text(x, max(top, 100) + 1.5, f"{full:.1f}", ha="center", va="bottom", color=INK_2, fontsize=7.5)
                ticks.append(x)
                labels.append(label)
                x += 1
        ax.set_xticks(ticks, labels)
        ax.set_title(CONFIG_STYLE[spec["id"]][2], color=INK, fontsize=10, loc="left", weight="bold")
    axes[0, 0].set_ylim(-3, 116)
    for ax in axes[:, 0]:
        ax.set_ylabel("Signed marginal share of full latency (%)", color=INK_2, fontsize=8)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in STAGE_STYLE.values()], ncol=5, loc="lower center",
               frameon=False, fontsize=8.5, labelcolor=INK_2)
    fig.tight_layout(rect=(0, .05, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(root / ("stage_share_by_precision." + ext), dpi=180, facecolor=SURFACE)
    plt.close(fig)


def render_f2(records, root):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.7), sharex=True, sharey=True, facecolor=SURFACE)
    limits = (.35, 1.12)
    views = (("versus_matched_fp16", "Against matched FP16 of the same backend family"),
             ("versus_production_fp16", "Against production FP16"))
    for ax, (view, title) in zip(axes, views):
        style_axis(ax)
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.fill_between(limits, [limits[0] * (1 - E1_CUTOFF)] * 2, [v * (1 - E1_CUTOFF) for v in limits], color="#f0efec", lw=0)
        ax.plot(limits, limits, color=MUTED, lw=1)
        ax.plot(limits, [v * (1 - E1_CUTOFF) for v in limits], color=INK_2, lw=1, ls=(0, (4, 3)))
        ax.text(.91, .56, "Measured over 15% below prediction\n(E1 cutoff, applied at FP4)", color=INK_2, fontsize=8, ha="center", va="top")
        for spec in CONFIGURATIONS:
            color, marker, name = CONFIG_STYLE[spec["id"]]
            tiers = records[spec["id"]]["tiers"]
            for tier in PRECISIONS:
                point = tiers[tier][view]
                if tier == "fp16" or not point["amdahl_valid"]:
                    continue
                fp4 = tier == "fp4"
                ax.plot(point["amdahl_predicted_speedup"], point["measured_speedup"], ls="", marker=marker,
                        ms=8.5 if fp4 else 6.5, color=color, mfc=color if fp4 else SURFACE, mew=1.3 if not fp4 else .8,
                        mec=SURFACE if fp4 else color, zorder=4 if fp4 else 3)
                if fp4:
                    label, offset = FP4_LABEL[spec["id"]]
                    ax.annotate(label, (point["amdahl_predicted_speedup"], point["measured_speedup"]), xytext=offset,
                                textcoords="offset points", color=INK_2, fontsize=7.5, ha="right")
        ax.set(xlim=limits, ylim=limits, aspect="equal")
        ax.set_title(title, color=INK, fontsize=10, loc="left", weight="bold")
        ax.set_xlabel("Amdahl-predicted end-to-end speedup", color=INK_2, fontsize=8)
    axes[0].set_ylabel("Measured end-to-end speedup", color=INK_2, fontsize=8)
    handles = [Line2D([], [], ls="", marker=CONFIG_STYLE[s["id"]][1], color=CONFIG_STYLE[s["id"]][0], ms=7,
                      label=CONFIG_STYLE[s["id"]][2]) for s in CONFIGURATIONS]
    handles += [Line2D([], [], ls="", marker="o", color=INK_2, ms=7, label="Filled: FP4"),
                Line2D([], [], ls="", marker="o", color=INK_2, mfc=SURFACE, ms=6, label="Hollow: BF16, FP8, INT8"),
                Line2D([], [], color=MUTED, label="Measured = predicted")]
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False, fontsize=8.5, labelcolor=INK_2)
    fig.tight_layout(rect=(0, .1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(root / ("amdahl_predicted_vs_measured." + ext), dpi=180, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def t2_rows(records, e4):
    outcome = lambda value: "Undetermined" if value is None else "Yes" if value else "No"

    def e3_outcome(e3):
        # E3 needs flat NMS latency AND a rising share; either half failing means not supported.
        if not e3["absolute_latency_varies_less_than_10pct"]:
            return "Not supported (NMS latency varies)"
        if e3["fp4_minus_fp16_share_pp"] <= 0:
            return "Not supported (share fell)"
        return outcome(e3["confirmed"])
    rows = []
    for spec in CONFIGURATIONS:
        o = records[spec["id"]]["observations"]
        name = CONFIG_STYLE[spec["id"]][2]
        rows += [
            [name, "E1", f"Gap at FP4 {o['E1']['gap_at_fp4_pct']:+.2f}% matched; {o['E1']['production_view_gap_at_fp4_pct']:+.2f}% production",
             "Gap > 15% at FP4", outcome(o["E1"]["confirmed"])],
            [name, "E2", f"{o['E2']['fp16']} -> {o['E2']['fp4']} matched; production FP16 {o['E2']['production_fp16']}",
             "Identity changes", outcome(o["E2"]["confirmed"])],
            [name, "E3", f"NMS range/mean {100 * o['E3']['nms_range_over_mean']:.1f}%; share {o['E3']['fp4_minus_fp16_share_pp']:+.2f} pp matched, "
                         f"{o['E3']['production_view_fp4_minus_fp16_share_pp']:+.2f} pp production",
             "Range < 10%; share rises (no cutoff)", e3_outcome(o["E3"])]]
    same = lambda value: "same" if value else "differs"
    for label, key in (("CNN density", "cnn_density"), ("Dataset", "dataset"), ("Architecture class", "architecture_class")):
        c = e4["contrasts"][key]
        rows.append(["Contrast: " + label, "E4", f"E1 {same(c['E1']['same_verdict'])}; E2 {same(c['E2']['same_verdict'])}; "
                     f"E3 latency {same(c['E3_latency_flat']['same_verdict'])}", "Report per contrast", "Per contrast"])
    return rows


def render_t2(rows, figure_root, table_root):
    headers = ["Configuration", "Obs.", "Measured", "Threshold", "Confirmed?"]
    esc = lambda value: str(value).replace("_", r"\_").replace("%", r"\%").replace("->", r"$\to$").replace(">", "$>$").replace("<", "$<$")
    tex = [r"\begin{tabular}{lllll}", r"\toprule", " & ".join(headers) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(x) for x in row) + r" \\" for row in rows]
    tex += [r"\bottomrule", r"\end{tabular}"]
    (table_root / "master_observations_table.tex").write_text("\n".join(tex) + "\n")
    fig, ax = plt.subplots(figsize=(14, 5.6), facecolor=SURFACE)
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="left", colLoc="left", loc="center",
                     colWidths=[.15, .035, .42, .17, .2])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.45)
    for (row, _), cell in table.get_celld().items():
        cell.PAD = .006 / cell.get_width()
        cell.set_edgecolor(GRID)
        cell.set_facecolor("#f0efec" if row == 0 else SURFACE)
        if row == 0:
            cell.set_text_props(weight="bold")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figure_root / ("master_observations_table." + ext), dpi=180, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, nargs=4, required=True)
    parser.add_argument("--e4", type=Path, required=True)
    args = parser.parse_args()
    records, hashes = load_summaries(args.summaries)
    e4 = load_e4(args.e4, hashes)
    figure_root, table_root, csv_root = Path("results/figures"), Path("results/tables"), Path("results/csvs")
    for root in (figure_root, table_root, csv_root):
        root.mkdir(parents=True, exist_ok=True)
    render_f1(records, figure_root)
    render_f2(records, figure_root)
    render_t2(t2_rows(records, e4), figure_root, table_root)
    for path in args.summaries:
        record = json.loads(path.read_text())
        shutil.copyfile(path.parent / "results.csv",
                        csv_root / "phase_b_{}_{}_characterization.csv".format(record["pipeline"], record["dataset"]))
    caption_path = figure_root / "captions.yaml"
    captions = yaml.safe_load(caption_path.read_text()) or {}
    captions["stage_share_by_precision"] = (
        "F1: signed mean per-frame full-minus-ablated median wall latency, divided by mean full latency; 10 warmups and "
        "100 repeats on each of 200 frozen sweep frames. Bars are grouped by backend family and separated by a rule. FP16 is "
        "the production baseline; FP16* is the separately measured matched FP16 of the family to its right (decision D1). "
        "Numbers above bars are full-frame medians in ms; numbers inside are backbone share (%). Residuals are shown without "
        "normalization; a negative residual is not drawn, so that bar sums above 100% (PointPillars/nuScenes INT8). "
        "For PointPillars, encoder includes BEV scatter; SECOND/DSVT BEV mapping is inside the adjustable-backbone "
        "stage. Disk reads are excluded. Batch-mode measurements, not replay results.")
    captions["amdahl_predicted_vs_measured"] = (
        "F2: end-to-end speedup predicted by Amdahl's law from the reference FP16 marginal backbone fraction and each tier's "
        "measured marginal backbone speedup, versus measured full-pipeline speedup. Left: against the matched FP16 of the tier's "
        "backend family (D1, used for E1). Right: against production FP16 (A5 rule). Values below 1 are slower than the reference. "
        "The shaded region is measured more than 15% below prediction; E1's cutoff applies at FP4 only. FP16 reference points "
        "at (1, 1) are omitted. Points sit on the diagonal because the stages are near-additive. The one clear outlier, "
        "PointPillars/nuScenes INT8 (measured above prediction), comes from INT8's collapsed detections leaving NMS fewer "
        "boxes, not from a faster backbone. Batch-mode measurements, not replay results.")
    captions["master_observations_table"] = (
        "T2: per-configuration E1-E3 and cross-configuration E4. E1 cutoff: Amdahl gap above 15% at FP4; gap is 100 x "
        "(predicted - measured) / predicted. E2 compares bottleneck identity at matched FP16 and FP4; production FP16 is shown "
        "beside it. E3 reports NMS max-minus-min over mean latency across the five tiers and the FP4-minus-FP16 share change. "
        "E3 is not supported when NMS latency varies by 10% or more, or when the matched share change is zero or negative. "
        "The 'share rises materially' criterion has no numeric cutoff, so a positive change alone would stay undetermined "
        "rather than inventing one. E4 has no numeric threshold and compares E1, E2 and E3's latency component for each named contrast; agreement of "
        "non-confirmed verdicts is consistency of a negative result.")
    caption_path.write_text(yaml.safe_dump(captions, sort_keys=False, allow_unicode=True))
    print("Saved F1/F2/T2 PDF/PNG/TeX, Phase B ResultRows and captions.")


if __name__ == "__main__":
    main()
