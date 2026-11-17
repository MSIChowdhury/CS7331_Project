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
    # Sized for a full-width ACM float (7 in), so the font sizes below are the printed sizes.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.35), facecolor=SURFACE)
    views = (("versus_matched_fp16", (.76, 1.11)), ("versus_production_fp16", (.38, 1.11)))
    for ax, (view, limits) in zip(axes, views):
        style_axis(ax)
        ax.tick_params(labelsize=7)
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.fill_between(limits, [limits[0] * (1 - E1_CUTOFF)] * 2, [v * (1 - E1_CUTOFF) for v in limits], color="#f0efec", lw=0)
        ax.plot(limits, limits, color=MUTED, lw=1)
        ax.plot(limits, [v * (1 - E1_CUTOFF) for v in limits], color=INK_2, lw=1, ls=(0, (4, 3)))
        for spec in CONFIGURATIONS:
            color, marker, name = CONFIG_STYLE[spec["id"]]
            tiers = records[spec["id"]]["tiers"]
            for tier in PRECISIONS:
                point = tiers[tier][view]
                if tier == "fp16" or not point["amdahl_valid"]:
                    continue
                fp4 = tier == "fp4"
                ax.plot(point["amdahl_predicted_speedup"], point["measured_speedup"], ls="", marker=marker,
                        ms=6 if fp4 else 4.5, color=color, mfc=color if fp4 else SURFACE, mew=1 if not fp4 else .6,
                        mec=SURFACE if fp4 else color, zorder=4 if fp4 else 3)
        ax.set(xlim=limits, ylim=limits, aspect="equal")
        ax.set_xlabel("Predicted end-to-end speedup", color=INK_2, fontsize=8)
    axes[0].set_ylabel("Measured end-to-end speedup", color=INK_2, fontsize=8)
    handles = [Line2D([], [], ls="", marker=CONFIG_STYLE[s["id"]][1], color=CONFIG_STYLE[s["id"]][0], ms=5,
                      label=CONFIG_STYLE[s["id"]][2]) for s in CONFIGURATIONS]
    handles += [Line2D([], [], ls="", marker="o", color=INK_2, ms=5, label="FP4 (filled)"),
                Line2D([], [], ls="", marker="o", color=INK_2, mfc=SURFACE, ms=4.5, label="BF16, FP8, INT8 (hollow)"),
                Line2D([], [], color=MUTED, label="Measured equals predicted"),
                Line2D([], [], color=INK_2, ls=(0, (4, 3)), label="15% below prediction (H1)")]
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False, fontsize=7, labelcolor=INK_2,
               handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, .14, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(root / ("amdahl_predicted_vs_measured." + ext), dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


STAGE_NAME = {"backbone": "Backbone", "head_nms": "Head + NMS", "preprocess": "Preprocess", "encoder": "Encoder"}
T2_HEADERS = ["Configuration", "Amdahl gap at FP4 (%)", "Dominant stage", "NMS latency range (%)",
              "NMS share change (points)", "H1", "H2", "H3"]


def t2_rows(records, e4):
    yes_no = lambda value: "Undetermined" if value is None else "Yes" if value else "No"
    rows = []
    for spec in CONFIGURATIONS:
        o = records[spec["id"]]["observations"]
        e2 = STAGE_NAME[o["E2"]["fp16"]] + ("" if o["E2"]["fp4"] == o["E2"]["fp16"] else " to " + STAGE_NAME[o["E2"]["fp4"]])
        # H3 needs flat NMS latency AND a rising share; either half failing means not supported.
        e3 = o["E3"]
        h3 = "No" if not e3["absolute_latency_varies_less_than_10pct"] or e3["fp4_minus_fp16_share_pp"] <= 0 else yes_no(e3["confirmed"])
        rows.append([CONFIG_STYLE[spec["id"]][2],
                     f"{o['E1']['gap_at_fp4_pct']:+.2f} / {o['E1']['production_view_gap_at_fp4_pct']:+.2f}", e2,
                     f"{100 * e3['nms_range_over_mean']:.1f}",
                     f"{e3['fp4_minus_fp16_share_pp']:+.2f} / {e3['production_view_fp4_minus_fp16_share_pp']:+.2f}",
                     yes_no(o["E1"]["confirmed"]), yes_no(o["E2"]["confirmed"]), h3])
    contrasts = (("CNN density", "cnn_density"), ("dataset", "dataset"), ("architecture", "architecture_class"))
    agree = lambda h: [n for n, k in contrasts if e4["contrasts"][k][h]["same_verdict"]]
    differ = [n for n, k in contrasts if not e4["contrasts"][k]["E3_latency_flat"]["same_verdict"]]
    e4_text = ("H4: H1 and H2 agree across all 3 contrasts" if len(agree("E1")) == len(agree("E2")) == 3
               else "H4: H1 or H2 differs across contrasts")
    e4_text += "; NMS latency (H3) differs for the " + " and ".join(differ) + " contrasts" if differ else "; H3 agrees"
    return rows, e4_text


def render_t2(t2, figure_root, table_root):
    rows, e4_text = t2
    headers = T2_HEADERS
    tex = [r"\begin{tabular}{lrlrrccc}", r"\toprule",
           r"Configuration & Amdahl gap at & Dominant stage & NMS latency & NMS share change & \multicolumn{3}{c}{Confirmed} \\",
           r" & FP4 (\%) & (FP16$^*$ and FP4) & range (\%) & at FP4 (points) & H1 & H2 & H3 \\", r"\midrule"]
    tex += [" & ".join(row) + r" \\" for row in rows]
    tex += [r"\midrule", r"\multicolumn{8}{l}{" + e4_text + r"} \\", r"\bottomrule", r"\end{tabular}"]
    (table_root / "master_observations_table.tex").write_text("\n".join(tex) + "\n")
    rows = rows + [[e4_text] + [""] * 7]
    fig, ax = plt.subplots(figsize=(14, 5.6), facecolor=SURFACE)
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="left", colLoc="left", loc="center",
                     colWidths=[.16, .13, .14, .12, .16, .05, .05, .05])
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
        "backend family (D1, used for H1). Right: against production FP16 (A5 rule). Values below 1 are slower than the reference. "
        "The shaded region below the dashed line is measured more than 15% below prediction; H1's cutoff applies at FP4 only. "
        "Each panel has its own axis range. FP16 reference points "
        "at (1, 1) are omitted. Points sit on the diagonal because the stages are near-additive. The one clear outlier, "
        "PointPillars/nuScenes INT8 (measured above prediction), comes from INT8's collapsed detections leaving NMS fewer "
        "boxes, not from a faster backbone. Batch-mode measurements, not replay results.")
    captions["master_observations_table"] = (
        "T2: per-configuration H1-H3 and cross-configuration H4 (renamed from E1-E4; definitions unchanged). Paired values "
        "are matched FP16* / production FP16. Amdahl gap is 100 x (predicted - measured) / predicted; H1 needs a gap above 15% "
        "at FP4. H2 compares the dominant stage at FP16* and FP4. H3 reports NMS max-minus-min over mean latency across the "
        "five tiers and the FP4-minus-FP16 share change; it is not supported when NMS latency varies by 10% or more or the "
        "matched share change is zero or negative. H4 compares H1, H2 and H3's latency component for each named contrast; "
        "agreement of non-confirmed verdicts is consistency of a negative result.")
    caption_path.write_text(yaml.safe_dump(captions, sort_keys=False, allow_unicode=True))
    print("Saved F1/F2/T2 PDF/PNG/TeX, Phase B ResultRows and captions.")


if __name__ == "__main__":
    main()
