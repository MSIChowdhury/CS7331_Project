"""Render T7 (results/tables/final_results_table.tex): production FP16 vs packed-convolution FP4, per configuration.

Reads committed records only:
  latency   experiments/phase_b/2026-11-22-implicit-conv/measure/summary.json   (100 sweep frames, one session)
  energy    experiments/phase_b/2026-11-22-implicit-conv/energy-qat/summary.json (50 sweep frames, fine-tuned weights)
  accuracy  production FP16: results/tables/fp16_baseline_reproduction.tex (T1, full validation)
            original FP4 recipe: results/csvs/phase_a_*_lowered_family_accuracy.csv
            packed FP4 before / after fine-tuning: .../implicit-conv/accuracy/, accuracy-qat/ (full validation)
KITTI: Car 3D AP_R11 at moderate difficulty; nuScenes: mAP. bmq:latest, CPU.
  python -m scripts.render_final_results"""
import csv
import json
import re
from pathlib import Path

ROOT = Path("experiments/phase_b/2026-11-22-implicit-conv")
CONFIGS = (("pointpillars_kitti", "PointPillars / KITTI", "TensorRT", "pointpillars", "kitti"),
           ("second_kitti", "SECOND / KITTI", "spconv + TensorRT", "second", "kitti"),
           ("pointpillars_nuscenes", "PointPillars / nuScenes", "TensorRT", "pointpillars", "nuscenes"),
           ("dsvt_kitti", "DSVT / KITTI", "PyTorch (cuDNN)", "dsvt", "kitti"))
T1_ROW = {"pointpillars_kitti": "PointPillars / KITTI", "second_kitti": "SECOND / KITTI",
          "pointpillars_nuscenes": "PointPillars / nuScenes", "dsvt_kitti": "DSVT / KITTI"}


def production_accuracy(config):
    for line in Path("results/tables/fp16_baseline_reproduction.tex").read_text().splitlines():
        if line.startswith(T1_ROW[config]):
            return float(line.split("&")[3].split("/")[0])
    raise KeyError(config)


def original_fp4(pipeline, dataset):
    metric = "nuScenes center-distance mAP (%)" if dataset == "nuscenes" else "KITTI 3D AP_R11 strict IoU"
    with Path(f"results/csvs/phase_a_{pipeline}_lowered_family_accuracy.csv").open() as stream:
        for row in csv.DictReader(stream):
            if (row["backbone_precision"] == "fp4" and row["dataset"] == dataset and row["accuracy_metric"] == metric
                    and (dataset == "nuscenes" or (row["metric_class"], row["metric_difficulty"]) == ("Car", "moderate"))):
                return float(row["map_metric"])
    raise KeyError((pipeline, dataset))


def packed(config, folder):
    record = json.loads((ROOT / folder / config / "accuracy.json").read_text())
    return record["map"] if "map" in record else record["car_moderate_ap_r11"]


def pct(x):
    return "0.0" if abs(x) < 0.05 else f"{x:+.1f}"


def main():
    latency = json.loads((ROOT / "measure/summary.json").read_text())
    energy = json.loads((ROOT / "energy-qat/summary.json").read_text())
    rows, out = [], []
    for config, name, backend, pipeline, dataset in CONFIGS:
        lat, en = latency[config], energy[config]
        prod, fused, pc = (lat["frame_ms"][k] for k in ("production_fp16", "fp4_f3", "fp4_implicit"))
        lo, hi = lat["ci95"]
        r, rlo, rhi = en["implicit_over_production_total"]
        acc = (production_accuracy(config), original_fp4(pipeline, dataset), packed(config, "accuracy"), packed(config, "accuracy-qat"))
        rows.append({"config": config, "production_fp16_ms": prod, "fused_fp4_ms": fused, "packed_fp4_ms": pc,
                     "change_ms_ci95": [lo, hi], "change_pct": 100 * (pc - prod) / prod, "energy_ratio_ci95": [r, rlo, rhi],
                     "accuracy": dict(zip(("production_fp16", "original_fp4", "packed_before_ft", "packed_after_ft"), acc))})
        out.append(f"{name} & {backend} & {prod:.2f} & {fused:.2f} & {pc:.2f} & {pct(100 * (pc - prod) / prod)} "
                   f"[{pct(100 * lo / prod)}, {pct(100 * hi / prod)}] & {r:.2f} [{rlo:.2f}, {rhi:.2f}] & "
                   f"{'mAP' if dataset == 'nuscenes' else 'Car AP$_{R11}$'} & {acc[0]:.2f} & {acc[1]:.2f} & {acc[2]:.2f} & "
                   f"{acc[3]:.2f} & {acc[3] - acc[0]:+.2f} \\\\")
    table = "\n".join([
        r"\begin{tabular}{llrrrrrlrrrrr}",
        r"\toprule",
        r" & & \multicolumn{5}{c}{Frame latency, 100 sweep frames} & \multicolumn{1}{c}{} & \multicolumn{5}{c}{Accuracy, full validation split} \\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){9-13}",
        r"Configuration & Production & Prod. & Fused & Packed & Packed vs & Energy, packed / & Metric & Prod. & Original & \multicolumn{2}{c}{Packed FP4} & After FT \\",
        r" & FP16 backend & FP16 (ms) & FP4 (ms) & FP4 (ms) & prod. (\%) [95\% CI] & prod. (50 fr.) [95\% CI] & & FP16 & FP4 recipe & before FT & after FT & vs FP16 \\",
        r"\midrule", *out, r"\bottomrule", r"\end{tabular}", ""])
    Path("results/tables/final_results_table.tex").write_text(table)
    Path("results/csvs/final_results.json").write_text(json.dumps(rows, indent=2) + "\n")
    assert len(rows) == 4 and all(re.match(r"^[A-Z]", line) for line in out)
    print(table)


if __name__ == "__main__":
    main()
