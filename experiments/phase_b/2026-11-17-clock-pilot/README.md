# Clock pilot, go/no-go C1 (2026-11-17)

Sameer: "Do it and run it and show me". Criterion C1 committed before measuring (c361e22, STATUS.md).
`scripts/clock_pilot.py`: frame 0's recorded backbone GEMM-path calls per configuration (normalized per forward),
FP16* vs unfused FP4 (current path) vs fused FP4 (pre-packed inputs), graphics clock locked at 1200-3090 MHz with
`nvidia-smi -lgc` (memory clock default; container needs only `--cap-add SYS_ADMIN`; clocks reset with `-rgc`, checked
after the run), NVML energy over 1 s windows minus idle power at the same clock, 2 passes in opposite clock order.
`summary.txt` has every number; `pilot.json` the rows.

## Result: no-go for the precision-aware clock controller
- For the current unfused FP4 path, FP4 and FP16* have the same or nearby energy-optimal clock in every
  configuration; using the other precision's optimum costs 0.0-8.4% (criterion: >= 10%). C1 fails in 4 of 4.
- Fused FP4 (not in the pipeline) would cross 10% in 2 of 4 (PP KITTI 14.1%, PP nuScenes 11.7%), but that variant
  was not the pre-declared test.
- Precision-independent finding: every variant's energy optimum is 1200-2000 MHz, far below the 3090 MHz maximum.
  Running at the maximum costs 24-40% more active GEMM-path energy than the optimum (FP16* PP KITTI 181 vs 131 mJ,
  unfused FP4 617 vs 441 mJ; DSVT 1482 vs 1126 and 4239 vs 3166 mJ), and idle power also rises from about 40 to 60 W.
  The GEMM path gets 1.5-2.3x slower, which the 100 ms deadline easily absorbs. A fixed clock cap, not a learned
  controller, captures this.

## Caveats
- GEMM path only, not the full pipeline; synthetic operands with the real shapes; one pilot with two passes.
- Another process used the GPU throughout (about 35-57 W, 3 GB); idle subtraction at each clock removes its average,
  not its fluctuations.
