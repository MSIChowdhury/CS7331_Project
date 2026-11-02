# Phase B — SECOND KITTI (2026-11-01/02)

Sweep of the five active tiers plus one matched FP16 baseline shared by BF16, FP8 and FP4 (decision D1; INT8 uses
the configuration's own FP16 cell): 200 frozen sweep frames, 48 shards (6 jobs x 8 blocks of 25 frames, order
shuffled per block, seed 7331), 2026-11-01T17:39 – 2026-11-02T01:14 UTC (7.6 h). Same schedule, driver and
summarizer as `../2026-11-01-pointpillars_kitti` (bmq:sparse-int8, one bounded process per shard).

- `shards/<shard>/` — `run.json`, `results.csv`, `samples.csv`, `energy.json`, `energy_windows.json`, all committed
  (largest file 6.9 MB). Raw-sample checks passed on all 48 shards.
- `summary/` — `scripts/summarize_matched_study.py` output (`summary.json`, merged `results.csv`), test record.

## Results (review with Sameer before other configurations)

Full-frame medians (ms): FP16 9.17, INT8 9.66 (own FP16), BF16 14.70, FP8 13.56, FP4 18.25; matched FP16 for
BF16/FP8/FP4 14.72 (matched/production 1.60). Backbone is the bottleneck in every cell and baseline (FP16 54.6%,
matched FP16 71.6%, FP4 77.2%). Amdahl predicts every tier within 0.13%.

- E1 not confirmed: FP4 gap −0.07% vs matched FP16 (−0.04% production view); threshold >15%.
- E2 not confirmed: backbone → backbone (matched and production FP16).
- E3 `confirmed = null`: isolated NMS range/mean 9.4% (<10% holds); NMS share FP4 − FP16 −1.2 pp (production view
  −3.6 pp); "share rises materially" has no defined cutoff.
- INT8 is slower than FP16 (speedup 0.95).
