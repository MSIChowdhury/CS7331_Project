# Phase B — DSVT KITTI (2026-11-03/04)

Sweep of the five active tiers plus one matched FP16 baseline shared by FP8, INT8 and FP4 (decision D1; the three
lowered cells on the fixed-order encoder; BF16 uses the configuration's own FP16 cell): 200 frozen sweep frames,
48 shards (6 jobs x 8 blocks of 25 frames, order shuffled per block, seed 7331), 2026-11-03T15:38 – 11-04T03:16 UTC
(11.6 h). Same schedule, driver and summarizer as `../2026-11-01-pointpillars_kitti` (bmq:sparse-int8, one bounded
process per shard).

- `shards/<shard>/` — `run.json`, `results.csv`, `samples.csv`, `energy.json`, `energy_windows.json`, all committed
  (largest file 6.9 MB). Raw-sample checks passed on all 48 shards.
- `summary/` — `scripts/summarize_matched_study.py` output (`summary.json`, merged `results.csv`), test record.

## Results (review with Sameer before E4)

Full-frame medians (ms): FP16 22.65, BF16 22.68, FP8 44.37, INT8 49.13, FP4 51.91; matched FP16 for FP8/INT8/FP4
43.60 (matched/production 1.93). Backbone is the bottleneck in every cell (FP16 67.8%, matched FP16 84.5%,
FP4 87.0%). Speedup vs matched FP16: FP8 0.98x, INT8 0.89x, FP4 0.84x; vs production FP16: 0.51x / 0.46x / 0.44x.
Amdahl predicts every tier within 1.2%.

- E1 not confirmed: FP4 gap −0.04% vs matched FP16 (−1.02% production view); threshold >15%.
- E2 not confirmed: backbone → backbone (matched and production FP16).
- E3 `confirmed = null`: isolated NMS range/mean 4.0% (<10% holds); NMS share FP4 − FP16 −0.4 pp (production view
  −2.2 pp).
