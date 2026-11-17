# Full-pipeline clock check (2026-11-17)

Sameer: "Do all of these, the run first". `scripts/clock_pipeline.py`: PointPillars/KITTI, first 12 frames of the
frozen sweep role, production FP16, matched FP16* (the FP4 family's baseline) and FP4, full-frame condition through
the Phase B harness, cudaEvent/wall timing (10 warmups, 100 repeats) and the Phase B EnergyMeter (NVML + AMD package
RAPL, 200 samples at 10 ms, idle at the same locked clock subtracted). Graphics clock locked at 1200-3090 MHz with
`--cap-add SYS_ADMIN`, 2 passes in opposite order, reset with `nvidia-smi -rgc` (checked afterwards). 36/36 cells.
`run/results.csv` has every frame; `summary.txt` the table.

## Result
- All three variants use the least GPU + CPU energy per frame at 1,600 MHz: saving 16.6% (production FP16), 18.6%
  (FP16*) and 25.8% (FP4) against 3,090 MHz, for 1.20-1.32x the frame latency (at most 16.4 ms vs a 100 ms deadline).
- FP4 and FP16* share the optimum, confirming the GEMM-path pilot's no-go for a precision-aware clock controller.
- FP4 uses 1.31-1.46x the energy of FP16* at every clock, consistent with the Phase B 1.25-1.50x.

## Caveats
- One configuration, 12 frames. Another process used the GPU throughout (idle GPU 60-67 W here vs about 40 W in the
  pilot); idle subtraction at each clock removes its average draw, not its fluctuations.
