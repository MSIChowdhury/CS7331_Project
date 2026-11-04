"""Observation E4 (2026-11-04): cross-configuration consistency of the reviewed E1-E3 results.

METHODOLOGY.md defines E4 without a numeric threshold ("report per-config, don't assume consistency"), so this
compares the predeclared per-config verdicts only: E1 (gap >15% at FP4), E2 (bottleneck identity changes), and the
E3 component that has a threshold (NMS latency varies <10%). E3's "share rises materially" has no cutoff and stays
reported as measured. Contrasts are the three named ones: CNN density (PP KITTI vs SECOND KITTI), dataset (PP KITTI
vs PP nuScenes) and backbone architecture class (PP KITTI vs DSVT KITTI). Every number is shown against the matched
FP16 (D1) and production FP16 (A5 latency rule). Reads the four Phase B summaries; no measurement. Review with Sameer.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from src.data.kitti_manifest import sha256

CONFIGS = ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti")
CONTRASTS = {"cnn_density": ("pointpillars_kitti", "second_kitti"),
             "dataset": ("pointpillars_kitti", "pointpillars_nuscenes"),
             "architecture_class": ("pointpillars_kitti", "dsvt_kitti")}
VERDICTS = ("E1", "E2", "E3_latency_flat")


def row(summary):
    o, tiers = summary["observations"], summary["tiers"]
    fp4 = tiers["fp4"]
    return {
        "E1": o["E1"]["confirmed"], "E1_gap_at_fp4_pct": o["E1"]["gap_at_fp4_pct"],
        "E1_production_gap_at_fp4_pct": o["E1"]["production_view_gap_at_fp4_pct"],
        "E2": o["E2"]["confirmed"], "E2_matched_fp16": o["E2"]["fp16"], "E2_fp4": o["E2"]["fp4"],
        "E2_production_fp16": o["E2"]["production_fp16"],
        "E3_latency_flat": o["E3"]["absolute_latency_varies_less_than_10pct"],
        "E3_nms_range_over_mean": o["E3"]["nms_range_over_mean"],
        "E3_share_change_pp": o["E3"]["fp4_minus_fp16_share_pp"],
        "E3_production_share_change_pp": o["E3"]["production_view_fp4_minus_fp16_share_pp"],
        "E3_confirmed": o["E3"]["confirmed"],
        "production_fp16_backbone_share_pct": tiers["fp16"]["marginal_share_pct"]["backbone"],
        "speedup_vs_matched_fp16": {t: v["versus_matched_fp16"]["measured_speedup"] for t, v in tiers.items()},
        "speedup_vs_production_fp16": {t: v["versus_production_fp16"]["measured_speedup"] for t, v in tiers.items()},
        "matched_over_production_fp16": {t: v["matched_over_production_fp16"] for t, v in tiers.items()},
        "fp4_matched_fp16": fp4["matched_fp16"]}


def synthesize(summaries):
    if set(summaries) != set(CONFIGS):
        raise ValueError("E4 requires all four reviewed configurations")
    for config, summary in summaries.items():
        if summary.get("kind") != "phase_b_matched_characterization_summary" or summary.get("frames") != 200:
            raise ValueError("Not a complete 200-frame matched summary: " + config)
    rows = {c: row(summaries[c]) for c in CONFIGS}
    contrasts = {name: {v: {"same_verdict": rows[a][v] == rows[b][v], a: rows[a][v], b: rows[b][v]} for v in VERDICTS}
                 for name, (a, b) in CONTRASTS.items()}
    return {"rows": rows, "contrasts": contrasts,
            "all_four_same": {v: len({rows[c][v] for c in CONFIGS}) == 1 for v in VERDICTS},
            "limitation": "E4 has no predeclared numeric threshold; consistency is stated per verdict and contrast. "
                          "Agreement of non-confirmed verdicts is consistency of a negative result, not of E1-E3."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, nargs=4, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    loaded, sources = {}, []
    for path in args.summaries:
        summary = json.loads(path.read_text())
        config = "{}_{}".format(summary["pipeline"], summary["dataset"])
        if config in loaded:
            raise ValueError("Duplicate configuration " + config)
        loaded[config] = summary
        sources.append({"configuration": config, "path": str(path), "sha256": sha256(path)})
    result = synthesize(loaded)
    result.update(kind="phase_b_e4_synthesis", timestamp_utc=datetime.now(timezone.utc).isoformat(), sources=sources,
                  implementation_sha256={"scripts/synthesize_e4.py": sha256(Path("scripts/synthesize_e4.py"))})
    args.output.mkdir(parents=True)
    (args.output / "e4.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"all_four_same": result["all_four_same"],
                      "contrasts": {k: {v: c[v]["same_verdict"] for v in VERDICTS} for k, c in result["contrasts"].items()}}))


if __name__ == "__main__":
    main()
