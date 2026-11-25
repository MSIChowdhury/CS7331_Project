"""Render T7 (results/tables/final_results_table.tex): production FP16 vs packed-convolution FP4, per configuration.

Panel (a) performance, panel (b) accuracy; two files: final_results_table.tex (a), final_results_accuracy.tex (b).
Reads committed records only:
  latency   experiments/phase_b/2026-11-24-reviewer-revision/score.json (R1: fine-tuned weights, 3 sessions x 100
            sweep frames, mean of session means, two-level session/frame bootstrap 95% CI)
  TRT chain experiments/phase_b/2026-11-24-reviewer-revision/score_e.json (E1: packed FP4 vs TensorRT FP16 chains in
            the same FP4 path, 3 other sessions x 50 sweep frames, change as % of the TRT-chain frame, two-level CI)
  energy    experiments/phase_b/2026-11-22-implicit-conv/energy-qat/summary.json (50 sweep frames, fine-tuned weights)
  accuracy  production FP16: results/tables/fp16_baseline_reproduction.tex (T1, full validation)
            original FP4 recipe: results/csvs/phase_a_*_lowered_family_accuracy.csv
            packed FP4 unequalized / equalized (before fine-tuning) / fine-tuned: .../implicit-conv/
            accuracy-unequalized/, accuracy/, accuracy-qat/ (full validation)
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
    r1 = json.loads(Path("experiments/phase_b/2026-11-24-reviewer-revision/score.json").read_text())["R1"]
    e1 = json.loads(Path("experiments/phase_b/2026-11-24-reviewer-revision/score_e.json").read_text())["E1"]
    energy = json.loads((ROOT / "energy-qat/summary.json").read_text())
    rows, perf, accu = [], [], []
    mean = lambda xs: sum(xs) / len(xs)
    for config, name, backend, pipeline, dataset in CONFIGS:
        lat, en = r1[config], energy[config]
        prod, fused, pc = (mean(lat["session_frame_ms"][k]) for k in ("production_fp16", "fp4_f3", "fp4_implicit"))
        lo, hi = lat["frame_diff_ci95"]
        r, rlo, rhi = en["implicit_over_production_total"]
        tf = e1[config]["frame"]; tms = tf["ms"]["fp4_trt_chain"]; td = tf["packed_minus_trt_chain_ms"]
        tlo, thi = tf["packed_minus_trt_chain_ci95"]
        acc = (production_accuracy(config), original_fp4(pipeline, dataset), packed(config, "accuracy-unequalized"),
               packed(config, "accuracy"), packed(config, "accuracy-qat"))
        rows.append({"config": config, "production_fp16_ms": prod, "fused_fp4_ms": fused, "packed_fp4_ms": pc,
                     "change_ms_ci95": [lo, hi], "change_pct": 100 * (pc - prod) / prod,
                     "packed_vs_trt_chain_pct_ci95": [100 * x / tms for x in (td, tlo, thi)], "energy_ratio_ci95": [r, rlo, rhi],
                     "accuracy": dict(zip(("production_fp16", "original_fp4", "packed_unequalized", "packed_equalized",
                                           "packed_fine_tuned"), acc))})
        perf.append(f"{name} & {backend} & {prod:.2f} & {fused:.2f} & {pc:.2f} & {pct(100 * (pc - prod) / prod)} "
                    f"[{pct(100 * lo / prod)}, {pct(100 * hi / prod)}] & "
                    f"{pct(100 * td / tms)} [{pct(100 * tlo / tms)}, {pct(100 * thi / tms)}] & {r:.2f} [{rlo:.2f}, {rhi:.2f}] \\\\")
        accu.append(f"{name} & {'mAP' if dataset == 'nuscenes' else 'Car AP$_{R11}$'} & {acc[0]:.2f} & {acc[1]:.2f} & "
                    f"{acc[2]:.2f} & {acc[3]:.2f} & {acc[4]:.2f} & {acc[4] - acc[0]:+.2f} \\\\")
    a = "\n".join([
        r"\begin{tabular}{llrrrrrr}", r"\toprule",
        r" & & \multicolumn{4}{c}{Frame latency, 3 sessions $\times$ 100 sweep frames} & 3 other sessions $\times$ 50 & Energy, 50 frames \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-7}\cmidrule(lr){8-8}",
        r"Configuration & Production FP16 & Prod. FP16 & Fused FP4 & Packed FP4 & Packed vs prod. & Packed vs TRT chains & Packed / prod. \\",
        r" & backend & (ms) & (ms) & (ms) & (\%) [95\% CI] & (\%) [95\% CI] & [95\% CI] \\",
        r"\midrule", *perf, r"\bottomrule", r"\end{tabular}", ""])
    b = "\n".join([
        r"\begin{tabular}{llrrrrrr}", r"\toprule",
        r" & & & & \multicolumn{3}{c}{Packed FP4} & \\", r"\cmidrule(lr){5-7}",
        r"Configuration & Metric & Prod. FP16 & Original FP4 recipe & unequalized & equalized & fine-tuned & Fine-tuned vs FP16 \\",
        r"\midrule", *accu, r"\bottomrule", r"\end{tabular}", ""])
    Path("results/tables/final_results_table.tex").write_text(a)
    Path("results/tables/final_results_accuracy.tex").write_text(b)
    Path("results/csvs/final_results.json").write_text(json.dumps(rows, indent=2) + "\n")
    assert len(rows) == 4 and all(re.match(r"^[A-Z]", line) for line in perf + accu)
    print(a); print(b)


if __name__ == "__main__":
    main()
