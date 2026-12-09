# Break-even generality (2026-12-09)

Sameer: "implement this plan and run it" (6 h budget, one RTX 5080 only). Script: `scripts/breakeven_generality.py`,
Docker `bmq:sparse-int8`, `--privileged` so `nvidia-smi -lgc/-lmc` can lock clocks (reset on exit).

Pre-declared before any measurement (claims, prediction rule and pass criteria are in the script docstring):
- **E1 machine balance.** Four clock settings: default; memory 7001 MHz; SM 1500 MHz; both. Pilot (E0) on
  2026-12-09: copy 774 / 372 / 681 / 371 GB/s and FP16 113.6 / 109.5 / 63.0 / 62.5 TFLOPS. Per setting: calibrate,
  write and commit the scaled prediction (the 2026-11-16 fit, never refitted), then 3 held-out runs.
- **E2 formats.** INT8 (`torch._int_mm`) and FP8 (`torch._scaled_mm`) with a separate one-pass Triton quantize;
  fit on the 2026-11-16 (N, K) grid, commit predictions, then 3 held-out runs.
Held-out points: the 36 of 2026-11-16 plus N = 96, 160, 4096, 6144 (52 points, unseen (N, K) pairs).
