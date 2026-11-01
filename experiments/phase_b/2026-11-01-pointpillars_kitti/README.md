# Phase B — PointPillars KITTI (2026-11-01)

Sweep of the five active tiers plus the matched FP16 baselines for INT8 and FP4 (decision D1): 200 frozen sweep
frames, 56 shards (7 jobs x 8 blocks of 25 frames, order shuffled per block, seed 7331), 09:42–17:25 UTC.
Schedule: `schedule.json` / `schedule.txt`; driver: `scripts/run_phase_b_schedule.sh` (bmq:sparse-int8, one bounded
process per shard); per-shard logs `logs-*.txt`, `driver.log`.

- `shards/<shard>/` — `run.json`, `results.csv`, `samples.csv` committed (latency evidence, raw samples).
- `summary/` — `scripts/summarize_matched_study.py` output (`summary.json`, merged `results.csv`), test record.
- `diagnostics/nms_candidates.json` — `scripts/diagnose_nms_candidates.py`, not a study measurement (see below).

## Energy evidence (not in git)

`energy.json` and `energy_windows.json` (112 files, ~550 MB) are archived outside the repository:

    /home/vsj23/bmq-evidence-archive/2026-11-01-pointpillars_kitti-energy.tar.gz
    sha256 3b14b175d6d07102e99f25f9e590ceead356d6e06ac91e640091cbcb46e68bae (57.7 MB)

Every archived file was checked against the `energy_sha256` / `energy_windows_sha256` in its shard's `run.json`
(0 mismatches). To re-run the summarizer from a clone, extract the archive here first
(`tar -xzf <archive> -C experiments/phase_b/2026-11-01-pointpillars_kitti`); it refuses shards with missing energy.

## Results (review with Sameer before other configurations)

Full-frame medians: FP16 7.20, BF16 7.41, FP8 7.05, INT8 6.91 (matched FP16 7.13), FP4 12.16 ms (matched FP16 10.32;
matched/production 1.43). E1 not confirmed (FP4 gap 0.37% vs matched, −0.01% production). E2 not confirmed
(backbone→backbone in the FP4 family; production FP16 bottleneck is preprocess). E3 `confirmed = null`: isolated NMS
range/mean 22%, all from INT8.

## INT8 isolated NMS diagnostic

First 25 sweep frames, per cell: boxes above SCORE_THRESH 0.1 entering NMS / final detections / isolated NMS ms —
FP16 208/16.6/0.84, BF16 203/16.3/0.84, FP8 239/18.5/0.85, INT8 82/5.8/0.68, FP4 210/15.7/0.87, matched FP16 (INT8)
206/16.6/0.84, matched FP16 (FP4) 208/16.6/0.85. INT8's lower NMS time is fewer candidates from its degraded scores
(PP KITTI INT8 is the cell with the known large accuracy loss in the A5 package), not a cheaper NMS. Without INT8,
NMS range/mean over the other four tiers is 4.2%. The E3 rule and the summary are unchanged; this is context.
