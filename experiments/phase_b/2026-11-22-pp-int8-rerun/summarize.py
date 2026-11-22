"""R6 summary: tuned PP INT8 vs its matched FP16 (same run), with the November INT8 cell beside it (different day:
side by side only). Same shard checks and formulas as scripts/summarize_f3_study.py (matched_characterization).
  python experiments/phase_b/2026-11-22-pp-int8-rerun/summarize.py CONFIG MANIFEST PINNED_SUMMARY"""
import csv, json, sys
from pathlib import Path
from scripts.matched_characterization import amdahl, tier_summary, validate_group
from src.data.kitti_manifest import sha256

config, manifest, pinned_path = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
B = Path(__file__).parent / config
frames = json.loads(manifest.read_text())["roles"]["sweep"]
groups = {"int8": [], "fp16_matched": []}
for run in sorted((B / "shards").iterdir()):
    record = json.loads((run / "run.json").read_text())
    if record.get("status") != "passed" or not record.get("study_results"):
        raise ValueError(f"{run}: incomplete shard")
    if sha256(run / "results.csv") != record["result_sha256"]:
        raise ValueError(f"{run}: results changed")
    matched = record.get("matched_baseline")
    groups["fp16_matched" if matched else "int8"].extend(csv.DictReader((run / "results.csv").open()))
validate_group(groups["int8"], frames, "int8"); validate_group(groups["fp16_matched"], frames, "matched FP16 for int8")
int8, ref = tier_summary(groups["int8"], frames), tier_summary(groups["fp16_matched"], frames)
gap = amdahl(ref, int8)
pinned = json.loads(pinned_path.read_text())["tiers"]["int8"]
out = {"frames": len(frames), "int8": int8, "fp16_matched": ref, "versus_matched_fp16": gap,
       "pinned_int8_november": {k: pinned[k] for k in ("full_mean_frame_median_ms", "marginal_ms", "nms_isolated_ms", "bottleneck") if k in pinned}}
(B / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
p = out["pinned_int8_november"]
print(f"{config}: frame FP16* {ref['full_mean_frame_median_ms']:.2f} | INT8 {int8['full_mean_frame_median_ms']:.2f} "
      f"[Nov {p.get('full_mean_frame_median_ms', float('nan')):.2f}]")
print(f"  backbone FP16* {ref['marginal_ms']['backbone']:.2f} | INT8 {int8['marginal_ms']['backbone']:.2f} "
      f"[Nov {p['marginal_ms']['backbone']:.2f}]  ({ref['marginal_ms']['backbone'] / int8['marginal_ms']['backbone']:.2f}x)")
print(f"  NMS isolated INT8 {int8['nms_isolated_ms']:.3f} [Nov {p.get('nms_isolated_ms', float('nan'))}]  "
      f"share {int8['nms_share_pct']:.1f}% vs FP16* {ref['nms_share_pct']:.1f}%")
print(f"  E1 gap {gap['amdahl_gap_pct']:.2f}%  E2 {ref['bottleneck']} -> {int8['bottleneck']} [Nov {p.get('bottleneck')}]")
