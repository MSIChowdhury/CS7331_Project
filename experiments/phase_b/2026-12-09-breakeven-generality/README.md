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

## E1 result and amendment (before E1b and before any E2 held-out measurement)
- **E1 FAILED its pre-declared criteria at all four settings, including the default control** (`check-*.txt`).
  Two causes, both found after the fact:
  (a) cuBLAS chooses a slow FP16 kernel at the added width N = 160 (0.26 ms vs 0.10 ms at N = 192), which fakes an
  FP4 win and a break-even near N = 130 at M,K = 16384,1152 in every setting;
  (b) halving the memory clock moved N* as predicted only where the input lives in DRAM (M,K = 65536,1152, 288 MB:
  x2.29 measured vs x2.26 predicted); where it fits the 64 MB L2 (16-72 MB) N* barely moved.
- E2's fit sweep ran out of memory on its last point (INT8 int32 output 2 GB at M = 262144, N = 2048) before any
  prediction was written. Fix: cap M x N at 2^28 as M x K already was.
- **E1b (new, post hoc in motivation):** the same prediction rule and calibrations on DRAM-resident inputs only
  (M,K = 65536,1152; 262144,256; 262144,1152) at the 2026-11-16 widths plus 4096, all four settings.
- **E2 held-out points:** the 2026-11-16 widths plus 4096 (N = 96, 160 and 6144 dropped, reason (a) and memory).
