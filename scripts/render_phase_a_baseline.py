"""Render committed T1 from the Phase A FP16 native-accuracy result."""
import argparse
from pathlib import Path
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accuracy", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.accuracy.read_text())
    if (record["status"] != "passed" or record["pipeline"] != "pointpillars"
            or record["dataset"] != "kitti" or record["backbone_precision"] != "fp16"
            or record["frames"] != 3769):
        raise ValueError("T1 requires a complete official FP16 baseline result")
    ap = record["ap_r11_3d_strict"]["Car"]["moderate"]
    rows = [
        ["PointPillars / KITTI", "Car 3D AP_R11, moderate", "77.28", f"{ap:.2f}", f"{ap - 77.28:+.2f}"],
        ["SECOND / KITTI", "Car 3D AP_R11, moderate", "78.62", "Pending", "—"],
        ["PointPillars / nuScenes", "mAP / NDS", "44.63 / 58.23", "Pending", "—"],
        ["DSVT / KITTI", "Car 3D AP_R11, moderate", "Unverified", "Pending", "—"],
    ]
    headers = ["Configuration", "Native accuracy protocol", "Published", "FP16 measured", "Delta (pp)"]
    figure_root = Path("results/figures")
    table_root = Path("results/tables")
    csv_root = Path("results/csvs")
    for root in (figure_root, table_root, csv_root):
        root.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.8, 3.3))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="left", colLoc="left",
                     colWidths=[.22, .30, .17, .19, .12], bbox=[0, .27, 1, .62])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if row == 0:
            cell.set_facecolor("#e2e8f0")
            cell.set_text_props(weight="bold")
    ax.text(0, .98, "T1 · FP16 baseline reproduction (Phase A, 1 of 4 configurations)", fontsize=12,
            weight="bold", transform=ax.transAxes)
    ax.text(0, .18, "KITTI: 3,769 official validation frames. FP16 applies to the TensorRT backbone; PFN/head remain FP32.",
            fontsize=9, transform=ax.transAxes)
    ax.text(0, .10, "Published references are original model-zoo checkpoints. Delta uses matching strict KITTI AP_R11.",
            fontsize=9, transform=ax.transAxes)
    ax.text(0, .02, "Pending entries are unmeasured. nuScenes mAP/NDS and KITTI IoU-based AP use different protocols.",
            fontsize=9, transform=ax.transAxes)
    fig.savefig(figure_root / "fp16_baseline_reproduction.pdf", bbox_inches="tight")
    fig.savefig(figure_root / "fp16_baseline_reproduction.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    escape = lambda text: text.replace("_", r"\_").replace("—", "--")
    lines = [r"\begin{tabular}{llrrr}", r"\toprule",
             " & ".join(escape(text) for text in headers) + r" \\", r"\midrule"]
    lines += [" & ".join(escape(text) for text in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (table_root / "fp16_baseline_reproduction.tex").write_text("\n".join(lines) + "\n")
    shutil.copyfile(args.accuracy.parent / "results.csv", csv_root / "phase_a_pointpillars_kitti_fp16_accuracy.csv")
    caption = ("Partial T1: FP16 backbone baseline reproduction on all 3,769 official KITTI validation frames. "
               "PFN and head remain FP32; GPU NMS uses fixed default settings. KITTI differences use strict "
               "Car 3D AP_R11 at moderate difficulty, matched to the pinned OpenPCDet model-zoo protocol. "
               "The original published checkpoint precision is not relabeled FP16. Three configurations "
               "remain pending. nuScenes mAP/NDS follow their separate native protocol. "
               "Published source: https://github.com/open-mmlab/OpenPCDet/blob/233f849829b6ac19afb8af8837a0246890908755/README.md")
    caption_path = figure_root / "captions.yaml"
    text = caption_path.read_text()
    if "fp16_baseline_reproduction:" in text:
        raise FileExistsError("T1 caption already exists; review before replacing")
    caption_path.write_text(text.rstrip() + "\nfp16_baseline_reproduction: " + json.dumps(caption) + "\n")
    print("Saved T1 TeX, PDF, PNG, caption and tagged accuracy ResultRows.")


if __name__ == "__main__":
    main()
