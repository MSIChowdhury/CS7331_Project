# T5 hardware counters (2026-11-07/08)

Produced by `scripts/run_t5.sh experiments/phase_b/2026-11-07-t5 2` (Docker `bmq:sparse-int8`, core 2), and rendered by
`python -m scripts.render_hpc_counters` into `results/tables/hpc_counter_summary.tex`, `results/figures/hpc_counter_summary.{pdf,png}`
and `results/csvs/phase_b_hpc_counters.csv`.

## What is here

There are 66 runs, each in a directory holding `hardware.json`, `counters.csv`, stdout/stderr (the worker `cache/` is gitignored and kept locally only). `driver.log` is the schedule.

- **GPU (26 runs):** Nsight Compute 2025.1.1 on the adjustable backbone. It covers 20 tier cells plus the 6 distinct matched FP16 baselines (`*-fp16-matched-<tier>-*`):
  - PointPillars KITTI: INT8, FP4.
  - SECOND: BF16, which covers BF16/FP8/FP4.
  - PointPillars nuScenes: INT8, FP4.
  - DSVT: FP8, which covers FP8/INT8/FP4.

  Each run executes all 100 passes, but `--range-filter :0:1` profiles only the first `bmq_backbone` NVTX range (one pass). Metrics are SM throughput, DRAM throughput, warps active and `gpu__time_duration.sum`. All runs have status `passed`, every kernel has all four metrics, and no values are missing.
- **CPU (40 runs):** `perf stat` pinned with `taskset` over 100 passes of the preprocessing and encoder stages, for the 20 tier cells. All runs are `passed_with_gap`: `LLC-load-misses` is `<not supported>` on this CPU, a known Phase A gap, and is never shown as zero. Matched baselines were not CPU-profiled.

Profiler timings are never latency. Under kernel replay, kernels are serialized and caches are flushed. No automatic roofline or bound classification is made.

## History and caveats

- **Profiler versions:** the first 20 runs (all of PointPillars/KITTI, plus SECOND FP16 GPU) used `scripts/profile_active_study.py` at commit 6552785 (sha256 `ed4398…`). The rest used commit 7688c7f (`f772cb…`). The two versions differ only in the per-run time limit (`--timeout-minutes` and its record field). The renderer accepts exactly these two hashes.
- **SECOND INT8 GPU time limit:** this run timed out at the default 10 minutes. Its runtime-compiled spconv kernels are slow under replay. That attempt is preserved in `../2026-11-07-t5-attempt1/second_kitti-int8-gpu-backbone-timeout10`. With approval on 2026-11-08, it was rerun last with a 180-minute limit and passed in 90 minutes (01:08–02:38 UTC).
- **`../2026-11-07-t5-attempt1/`:** this is the abandoned first attempt. It holds the DSVT FP4 probe (`dsvt_kitti-fp4-gpu`, `probe-*`), which ran with the older `--profile-repeats 1` code. It also holds 17 PointPillars runs and the SECOND FP16 run that stopped on the `run_phase_b.py` hash pin. None of it feeds T5. DSVT FP4 was re-profiled here.
- **Nsight CSV format:** Nsight writes TensorRT's NVTX layer JSON unescaped inside a quoted field. The renderer therefore parses one record per physical line, using the ID and the last three fields: metric name, unit and value.
