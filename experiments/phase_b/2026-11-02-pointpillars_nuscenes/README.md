# Phase B — PointPillars nuScenes (2026-11-02)

Sweep of the five active tiers plus the matched FP16 baselines for INT8 and FP4 (decision D1): 200 frozen sweep
frames from the verified ten-sweep manifest (`experiments/phase_a_setup/2026-10-04-nuscenes-prepared`), 56 shards
(7 jobs x 8 blocks of 25 frames, order shuffled per block, seed 7331), 07:06–19:34 UTC (12.5 h). Same schedule,
driver and summarizer as `../2026-11-01-pointpillars_kitti` (bmq:sparse-int8, one bounded process per shard).

- `shards/<shard>/` — `run.json`, `results.csv`, `samples.csv`, `energy.json`, `energy_windows.json`, all committed
  (largest file 6.9 MB). Raw-sample checks passed on all 56 shards.
- `summary/` — `scripts/summarize_matched_study.py` output (`summary.json`, merged `results.csv`), test record.
- `diagnostics/nms_candidates.json` — `scripts/diagnose_nms_candidates.py`, not a study measurement (see below).

## Results (review with Sameer before DSVT KITTI)

Full-frame medians (ms): FP16 32.23, BF16 32.52, FP8 32.20, INT8 29.92 (matched FP16 32.34), FP4 38.47 (matched FP16
35.40; matched/production 1.10). Head+NMS is the bottleneck in every cell except INT8 (FP16: head_nms 47.1%,
preprocess 44.7%, backbone 3.9%; INT8: preprocess 48.7%). The backbone is 3–5% of the frame (FP4 18.8%).

- E1 not confirmed: FP4 gap 0.93% vs matched FP16 (0.67% production view); threshold >15%. INT8 gap −7.1%
  (measured 1.08x beats the 1.01x Amdahl prediction because its NMS is cheaper, see below).
- E2 not confirmed: head_nms → head_nms (matched and production FP16).
- E3 `confirmed = null`: isolated NMS range/mean 81% (INT8 1.15 ms vs 3.03–3.37 ms), "<10%" fails; NMS share
  FP4 − FP16 +0.1 pp (production view −0.8 pp).

## INT8 isolated NMS diagnostic

First 25 sweep frames, final detections / isolated NMS ms: FP16 97.0/2.91, BF16 96.6/2.87, FP8 86.4/2.91,
INT8 11.0/1.12, FP4 85.2/3.30, matched FP16 (INT8) 97.0/2.85, matched FP16 (FP4) 96.7/2.85. As on PP KITTI, INT8's
cheaper NMS is far fewer boxes from its degraded scores (A5 accuracy: INT8 mAP 3.03 / NDS 14.37 vs FP16 44.67 /
58.27), not a cheaper NMS. The script's `nms_candidates` field (single max-class score above SCORE_THRESH) is not
valid for this multi-class nuScenes head (it reports fewer candidates than detections) and is not used. FP4's NMS
is ~16% slower than its matched FP16 with fewer detections; not investigated. E3 rule and summary unchanged.
