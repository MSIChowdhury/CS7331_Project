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
    parser.add_argument("--dsvt-accuracy", type=Path, help="Completed fixed-checkpoint DSVT FP16 baseline")
    parser.add_argument("--nuscenes-accuracy", type=Path, help="Complete native nuScenes FP16 baseline")
    parser.add_argument("--second-accuracy", type=Path, help="Complete native SECOND FP16 baseline")
    parser.add_argument("--dsvt-reference", type=Path, help="Verified published DSVT AP_R11 comparator review")
    args = parser.parse_args()
    if args.dsvt_reference and not args.dsvt_accuracy:
        parser.error("--dsvt-reference requires --dsvt-accuracy")
    reference = None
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
    measured = 1
    if args.second_accuracy:
        second = json.loads(args.second_accuracy.read_text())
        if (second["status"] != "passed" or second["pipeline"] != "second"
                or second["dataset"] != "kitti" or second["backbone_precision"] != "fp16"
                or second["frames"] != 3769):
            raise ValueError("SECOND T1 entry requires a complete native FP16 baseline")
        second_ap = second["ap_r11_3d_strict"]["Car"]["moderate"]
        rows[1][3:] = [f"{second_ap:.2f}", f"{second_ap - 78.62:+.2f}"]
        measured += 1
    if args.nuscenes_accuracy:
        nusc = json.loads(args.nuscenes_accuracy.read_text())
        if (nusc["status"] != "passed" or nusc["pipeline"] != "pointpillars"
                or nusc["dataset"] != "nuscenes" or nusc["backbone_precision"] != "fp16"
                or nusc["frames"] != 6019):
            raise ValueError("nuScenes T1 requires complete native trainval validation")
        rows[2][3:] = [f"{nusc['map_metric']:.2f} / {nusc['nds']:.2f}",
                       f"{nusc['map_metric'] - 44.63:+.2f} / {nusc['nds'] - 58.23:+.2f}"]
        measured += 1
    if args.dsvt_accuracy:
        dsvt = json.loads(args.dsvt_accuracy.read_text())
        if (dsvt["status"] != "passed" or dsvt["pipeline"] != "dsvt"
                or dsvt["dataset"] != "kitti" or dsvt["backbone_precision"] != "fp16"
                or dsvt["frames"] != 3769):
            raise ValueError("DSVT T1 entry requires a complete official FP16 baseline")
        dsvt_ap = dsvt["ap_r11_3d_strict"]["Car"]["moderate"]
        rows[3] = ["DSVT / KITTI (self-trained)", "Car 3D AP_R11, moderate",
                   "No matched reference", f"{dsvt_ap:.2f}", "—"]
        if args.dsvt_reference:
            reference = json.loads(args.dsvt_reference.read_text())
            if (reference["status"] != "verified_published_comparator"
                    or reference["pipeline"] != "dsvt" or reference["dataset"] != "kitti"
                    or reference["metric"] != "KITTI strict 3D AP_R11 (%)"
                    or reference["validation_frames"] != 3769
                    or reference["local_evaluations"]["fp16"]["checkpoint_sha256"] != dsvt["checkpoint_sha256"]
                    or reference["local_evaluations"]["fp16"]["ap_r11_3d"] != dsvt["ap_r11_3d_strict"]):
                raise ValueError("DSVT reference must match the native metric and evaluated checkpoint")
            published = reference["published_ap_r11_3d"]["Car"]["moderate"]
            rows[3][2] = f"{published:.2f}*"
            rows[3][4] = f"{dsvt_ap - published:+.2f}"
        measured += 1
    headers = ["Configuration", "Native accuracy protocol", "Published", "FP16 measured", "Delta (pp)"]
    figure_root = Path("results/figures")
    table_root = Path("results/tables")
    csv_root = Path("results/csvs")
    for root in (figure_root, table_root, csv_root):
        root.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.8, 3.8))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="left", colLoc="left",
                     colWidths=[.24, .29, .17, .17, .13], bbox=[0, .27, 1, .62])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if row == 0:
            cell.set_facecolor("#e2e8f0")
            cell.set_text_props(weight="bold")
    ax.text(0, .98, f"T1 · FP16 baseline reproduction (Phase A, {measured} of 4 configurations)", fontsize=12,
            weight="bold", transform=ax.transAxes)
    ax.text(0, .18, "KITTI: 3,769 official validation frames. Backbone FP16; feature encoder and head remain FP32.",
            fontsize=9, transform=ax.transAxes)
    pp_backend = "PointPillars/KITTI and nuScenes: TensorRT." if args.nuscenes_accuracy and nusc.get("engine_evidence") else "PointPillars/KITTI: TensorRT; nuScenes: native PyTorch."
    ax.text(0, .10, pp_backend + " SECOND/DSVT: native PyTorch. DSVT: fixed epoch 80.",
            fontsize=9, transform=ax.transAxes)
    ax.text(0, .02, f"* DSVT: LION (NeurIPS 2024), Table 8 reproduction; training batch differs. {4 - measured} entries remain pending." if reference else
            "No verified published DSVT comparator supplied; its delta is undefined. Two entries remain pending." if measured == 2 else
            "Pending entries are unmeasured. nuScenes mAP/NDS and KITTI IoU-based AP use different protocols.",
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
    if args.dsvt_accuracy:
        shutil.copyfile(args.dsvt_accuracy.parent / "results.csv", csv_root / "phase_a_dsvt_kitti_fp16_accuracy.csv")
    caption = ("Partial T1: FP16 backbone baseline reproduction on all 3,769 official KITTI validation frames. "
               "PFN and head remain FP32; GPU NMS uses fixed default settings. KITTI differences use strict "
               "Car 3D AP_R11 at moderate difficulty, matched to the pinned OpenPCDet model-zoo protocol. "
               "The original published checkpoint precision is not relabeled FP16. Three configurations "
               "remain pending. nuScenes mAP/NDS follow their separate native protocol. "
               "Published source: https://github.com/open-mmlab/OpenPCDet/blob/233f849829b6ac19afb8af8837a0246890908755/README.md")
    if args.dsvt_accuracy:
        caption = ("Partial T1: two of four measured FP16 backbone baselines, each on all 3,769 official KITTI validation frames. "
                   "Feature encoder/head and fixed GPU NMS remain FP32. PointPillars uses its original TensorRT baseline; "
                   "DSVT uses the self-trained fixed epoch-80 checkpoint and native PyTorch FP16 transformer 3D/dense 2D backbones, "
                   "with FP32 coordinate construction and explicit position-embedding casts. KITTI Car 3D AP_R11 at strict IoU "
                   "and moderate difficulty is reported. No verified published reference matches the DSVT recipe, so no DSVT "
                   "reproduction delta or reference-quality claim is made. Two configurations remain pending; native accuracy "
                   "protocols differ across KITTI and nuScenes. PointPillars published source: "
                   "https://github.com/open-mmlab/OpenPCDet/blob/233f849829b6ac19afb8af8837a0246890908755/README.md")
    if reference:
        caption = ("Partial T1: two of four measured FP16 backbone baselines, each on all 3,769 official KITTI validation frames. "
                   "Feature encoder/head and fixed GPU NMS remain FP32. PointPillars uses TensorRT; DSVT uses the fixed "
                   "self-trained epoch-80 checkpoint with native PyTorch FP16 transformer 3D/dense 2D backbones. "
                   "Comparisons use strict KITTI Car 3D AP_R11 at moderate difficulty. DSVT published 77.4% is the LION "
                   "authors' DSVT-Pillar reproduction (NeurIPS 2024, appendix A.1, Table 8), not an original DSVT-author "
                   "KITTI result. The same 3,712/3,769 split and SECOND BEV/head recipe are used; local microbatch 2 "
                   "with accumulation 2 changes source batch-4 BatchNorm. Published values are rounded; one local seed "
                   "does not establish statistical equivalence. No speed/energy reproduction claim. Two configurations "
                   "remain pending; KITTI and nuScenes use different native accuracy protocols. PointPillars source: "
                   "https://github.com/open-mmlab/OpenPCDet/blob/233f849829b6ac19afb8af8837a0246890908755/README.md. "
                   "DSVT comparator source: " + reference["source"]["url"])
    if args.second_accuracy:
        shutil.copyfile(args.second_accuracy.parent / "results.csv", csv_root / "phase_a_second_kitti_fp16_accuracy.csv")
        caption = caption.replace("two of four measured", f"{measured} of four measured")
        caption = caption.replace("Two configurations remain pending", f"{4 - measured} configurations remain pending")
        caption += (" SECOND uses the published pretrained checkpoint with strict upstream spconv layout conversion, "
                    "native CUDA FP16 sparse 3D/dense 2D backbones and FP32 VFE/head. Car moderate AP_R11 "
                    f"{second_ap:.4f}% differs from published 78.62% by {second_ap - 78.62:+.4f} pp.")
    if args.nuscenes_accuracy:
        shutil.copyfile(args.nuscenes_accuracy.parent / "results.csv", csv_root / "phase_a_pointpillars_nuscenes_fp16_accuracy.csv")
        caption = caption.replace("each on all 3,769 official KITTI validation frames",
                                  "KITTI baselines use all 3,769 val frames and nuScenes uses all 6,019 val keyframes")
        caption += (" nuScenes uses the pinned native ten-sweep PointPillars-MultiHead checkpoint; "
                    "its dense 2D backbone is FP16 and VFE/head stay FP32. Accuracy follows center-distance mAP/NDS.")
        if nusc.get("engine_evidence"):
            caption += (" PointPillars/KITTI and nuScenes use the dedicated matched TensorRT FP16 study engines, "
                        "verified by inspector and engine hashes. Quantized tiers are calibrated on frozen training roles only.")
        if measured == 4:
            caption = caption.replace("Partial T1:", "T1:")
    caption_path = figure_root / "captions.yaml"
    text = caption_path.read_text()
    import yaml
    captions = yaml.safe_load(text)
    captions["fp16_baseline_reproduction"] = caption
    caption_path.write_text(yaml.safe_dump(captions, sort_keys=False, allow_unicode=True))
    print("Saved T1 TeX, PDF, PNG, caption and tagged accuracy ResultRows.")


if __name__ == "__main__":
    main()
