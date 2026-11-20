"""Summarize one configuration's F3 Phase B rerun: FP4 cell and its matched FP16* baseline, both on the F3 glue.

Same shard checks and formulas as scripts/summarize_matched_study.py / matched_characterization.py (completed
shards, unchanged CSV hashes, frozen sweep, one fingerprint; per-frame medians over the sweep, ablation marginals,
Amdahl from the reference's backbone fraction, argmax-marginal bottleneck, isolated NMS). Only the two re-measured
tiers are summarized, so E1/E2 and the FP4-vs-FP16* NMS share change are reported; E3's five-tier NMS range is not.
The pinned-glue November summary is read for side-by-side reporting only (different day: no cross-run arithmetic).
  python -m scripts.summarize_f3_study --runs SHARD... --manifest M --pinned-summary S --output OUT [--allow-pinned]
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from scripts.matched_characterization import amdahl, tier_summary, validate_group
from src.data.kitti_manifest import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pinned-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-pinned", action="store_true", help="self-test only: accept pinned-glue shards")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    frames = json.loads(args.manifest.read_text())["roles"]["sweep"]
    groups, fingerprints, sources = {"fp4": [], "fp16_matched": []}, set(), []
    for run in args.runs:
        record = json.loads((run / "run.json").read_text())
        if record.get("status") != "passed" or not record.get("study_results") or record.get("smoke"):
            raise ValueError(f"{run}: only completed study shards can be summarized")
        if record.get("glue") != "f3" and not args.allow_pinned:
            raise ValueError(f"{run}: not an F3-glue shard")
        if sha256(run / "results.csv") != record["result_sha256"] or sha256(run / "samples.csv") != record["sample_sha256"]:
            raise ValueError(f"{run}: measured CSV changed after shard completion")
        key = "nuscenes_manifest_sha256" if "nuscenes_manifest_sha256" in record else "manifest_sha256"
        if record[key] != sha256(args.manifest):
            raise ValueError(f"{run}: frozen sweep identity differs")
        fingerprints.add((record["gpu"], tuple(record["cpu_affinity"]), record["torch"], record["tf32"],
                          json.dumps(record["implementation_sha256"], sort_keys=True)))
        matched = record.get("matched_baseline")
        if matched and "fp4" not in matched["for"]:
            raise ValueError(f"{run}: matched baseline is not FP4's")
        rows = list(csv.DictReader((run / "results.csv").open()))
        groups["fp16_matched" if matched else "fp4"].extend(rows)
        sources.append({"run": str(run), "run_sha256": sha256(run / "run.json"), "glue": record.get("glue")})
    if len(fingerprints) != 1:
        raise ValueError("Mixed hardware/affinity/runtime/implementation protocols")
    validate_group(groups["fp4"], frames, "fp4")
    validate_group(groups["fp16_matched"], frames, "matched FP16 for fp4")
    fp4, reference = tier_summary(groups["fp4"], frames), tier_summary(groups["fp16_matched"], frames)
    gap = amdahl(reference, fp4)
    pinned = json.loads(args.pinned_summary.read_text())
    result = {
        "kind": "phase_b_f3_rerun_summary", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "frames": len(frames), "fp4": fp4, "fp16_matched": reference, "versus_matched_fp16": gap,
        "backbone_speedup_vs_matched": reference["marginal_ms"]["backbone"] / fp4["marginal_ms"]["backbone"],
        "observations": {
            "E1": {"gap_at_fp4_pct": gap["amdahl_gap_pct"],
                   "confirmed": gap["amdahl_gap_pct"] > 15 if gap["amdahl_valid"] else None,
                   "threshold": "Amdahl gap >15% at FP4", "reference": "matched FP16* on F3 glue"},
            "E2": {"fp16_matched": reference["bottleneck"], "fp4": fp4["bottleneck"],
                   "confirmed": reference["bottleneck"] != fp4["bottleneck"]},
            "nms_share_change_pp": fp4["nms_share_pct"] - reference["nms_share_pct"]},
        "pinned_glue_summary": {"path": str(args.pinned_summary), "sha256": sha256(args.pinned_summary),
                                "fp4": pinned["tiers"]["fp4"], "fp16_matched": pinned["tiers"]["fp4"]["matched_fp16_summary"],
                                "observations": pinned["observations"]},
        "sources": sources, "implementation_sha256": {p: sha256(Path(p)) for p in (
            "scripts/summarize_f3_study.py", "scripts/matched_characterization.py")}}
    args.output.mkdir(parents=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    shares = lambda t: ", ".join(f"{s} {v:.1f}%" for s, v in t["marginal_share_pct"].items())
    lines = [f"F3 rerun, {len(frames)} frames (pinned-glue November values in brackets)",
             f"  frame ms: FP16* {reference['full_mean_frame_median_ms']:.2f} [{result['pinned_glue_summary']['fp16_matched']['full_mean_frame_median_ms']:.2f}]"
             f" | FP4 {fp4['full_mean_frame_median_ms']:.2f} [{pinned['tiers']['fp4']['full_mean_frame_median_ms']:.2f}]",
             f"  backbone ms: FP16* {reference['marginal_ms']['backbone']:.2f} | FP4 {fp4['marginal_ms']['backbone']:.2f}"
             f" ({result['backbone_speedup_vs_matched']:.2f}x)",
             f"  FP16* shares: {shares(reference)}", f"  FP4 shares:   {shares(fp4)}",
             f"  E1 Amdahl gap {gap['amdahl_gap_pct']:.2f}% (confirmed {result['observations']['E1']['confirmed']})"
             f" [{pinned['observations']['E1']['gap_at_fp4_pct']:.2f}%]",
             f"  E2 bottleneck FP16* {reference['bottleneck']} -> FP4 {fp4['bottleneck']}"
             f" [{pinned['observations']['E2']['fp16']} -> {pinned['observations']['E2']['fp4']}]",
             f"  NMS share FP4 - FP16* {result['observations']['nms_share_change_pp']:+.2f} pp"
             f" [{pinned['observations']['E3']['fp4_minus_fp16_share_pp']:+.2f}]"]
    (args.output / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
