# Reviewer revision measurements (registered 2026-11-24, STATUS)

Run by `run_all.sh` on 2026-11-24, 09:47-15:08 UTC, sequentially on an otherwise idle RTX 5080 (all steps exit 0).
Scored by `score.py` (R1-R4, writes `score.json`), `p16.py check` (`p16_check.txt`), `m2.py check` (`m2_check.txt`),
all in `bmq:latest` on CPU.

| ID | Claim | Result | Files |
|---|---|---|---|
| R1 | Packed FP4 below production FP16 on PP KITTI, SECOND, DSVT; two-level (session, frame) 95% CI < 0 | **holds** (PP nuScenes also < 0, reported only) | `session{1,2,3}/`, `score.json` |
| R2 | Attribution, descriptive | 93-99% of the fused -> packed backbone gain comes from the implicit conv itself; packed output adds little | `attribution/` |
| R3 | Packed chain conv beats best TensorRT FP16 engine on >= half of the cout >= 128 shapes | **fails**: 4/16 | `kernels/kernel_ablation.json` |
| R4 | DRAM traffic, descriptive | see below | `traffic/` |
| R5 | P16: FP16-input packer crossover as predicted | **fails** all three criteria | `p16-run*.json`, `p16_check.txt` |
| R6 | M2: fused-GEMM model with per-output term | **fails** sign (21/24); passes ratio error (1.19) | `m2-run*.json`, `m2_check.txt` |

## R1: three sessions, fine-tuned weights, 100 sweep frames each, seeds 101/202/303

Mean of session means; 95% CI from 4000 two-level bootstrap draws (sessions, then frames within each session).

| Config | Prod FP16 ms per session | Prod | Fused FP4 | Packed FP4 | Packed - prod (ms) [CI] | % | Backbone diff (ms) [CI] |
|---|---|---|---|---|---|---|---|
| PP KITTI | 6.97 / 7.13 / 7.08 | 7.06 | 7.94 | 6.72 | -0.34 [-0.36, -0.32] | -4.8 | -0.32 [-0.34, -0.31] |
| SECOND | 8.92 / 9.19 / 9.14 | 9.08 | 10.01 | 8.62 | -0.47 [-0.49, -0.45] | -5.1 | -0.45 [-0.47, -0.43] |
| PP nuScenes | 29.89 / 32.06 / 31.52 | 31.16 | 32.63 | 30.65 | -0.50 [-0.57, -0.42] | -1.6 | -0.20 [-0.28, -0.10] |
| DSVT | 23.92 / 27.26 / 26.25 | 25.81 | 29.01 | 21.33 | -4.48 [-5.14, -3.73] | -17.4 | -3.86 [-4.50, -3.15] |

Every session alone has the same sign on every config. GPU monitor (1 Hz NVML, samples with power > 60 W): graphics
clock 2707 / 2715 / 2730 MHz (p5 / p50 / p95) in all three sessions, clock-event reasons 0 on every busy sample, max
temperature 62 C, max power 210 W, at most 1 compute process (ours). So the production drift (DSVT 23.92 -> 27.26 ms)
is not explained by clock, thermal or contention as logged. Clocks were not locked. All sessions on one day.

PP nuScenes caveat: the backbone difference has the wrong sign in the R2 run (packed 1.19 vs prod 0.98 ms over 50
frames), and the backbone is ~4% of its frame; the earlier A4-weights session tied.

## R2: in-pipeline attribution (50 sweep frames, seed 404, one session)

`fp4_roundtrip` = packed-chain kernel that writes FP32 and packs it in a separate pass before the next conv.

| Config | Backbone ms prod / fused / round-trip / packed | fused -> round-trip | round-trip -> packed |
|---|---|---|---|
| PP KITTI | 1.595 / 2.606 / 1.405 / 1.393 | 1.201 (99%) | 0.012 |
| SECOND | 5.491 / 6.634 / 5.140 / 5.019 | 1.494 (93%) | 0.121 |
| PP nuScenes | 0.977 / 2.364 / 1.069 / 1.190 | 1.295 (110%) | -0.121 |
| DSVT | 17.842 / 21.768 / 15.017 / 14.559 | 6.751 (94%) | 0.458 |

Expectation held: the gain comes from convolving packed inputs in place (no im2col, no per-GEMM operand packing);
keeping activations packed between convs adds 0.01-0.46 ms.

## R3: kernel ablation, 20 shapes (`log-kernels.txt`)

Geometric-mean time relative to the packed chain conv: 2-stage 0.98, 4-stage 1.02, + FP32 store 1.08, FP32 out +
separate pack 1.13, FP32 out only 0.89, explicit im2col + pinned packer + GEMM 13.5 (FP32 in) / 12.7 (FP16 in),
cuDNN FP16 1.62, TensorRT FP16 best 0.88 (HWC8 0.88, linear 1.43). TensorRT is faster on 16/20 shapes; the packed
conv wins only on shapes 12, 14, 19 (DSVT) and 18 (SECOND). Registered claim fails. Tile shape was not varied.

## R4: DRAM traffic (Nsight Compute; MB read / MB written / kernels)

| Shape | packed chain | + FP32 store | FP32 out | FP32 + pack | explicit FP32 | explicit FP16 | cuDNN FP16 | TRT FP16 |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.4 / 5.9 / 1 | 3.2 / 5.5 / 1 | 2.2 / 3.3 / 1 | 16.4 / 3.1 / 2 | 300 / 211 / 5 | 190 / 82 / 6 | 14.4 / 0.0 / 2 | 8.8 / 0.0 / 1 |
| 7 | 1.4 / 3.7 / 1 | 1.4 / 0.5 / 1 | 1.3 / 0.0 / 1 | 4.9 / 0.0 / 2 | 42.5 / 16.8 / 5 | 32.7 / 1.0 / 6 | 6.1 / 2.8 / 2 | 4.2 / 0.0 / 1 |
| 12 | 11.5 / 2.0 / 1 | 16.3 / 104.5 / 1 | 17.7 / 65.3 / 1 | 86.4 / 68.8 / 2 | 1575 / 1340 / 5 | 965 / 713 / 6 | 73.3 / 43.0 / 2 | 36.4 / 11.1 / 1 |
| 19 | 6.9 / 0.9 / 1 | 5.5 / 32.1 / 1 | 5.4 / 24.7 / 1 | 43.2 / 24.8 / 2 | 801 / 663 / 5 | 497 / 317 / 6 | 48.8 / 36.4 / 2 | 26.5 / 0.0 / 1 |

Writes on the small shapes (0, 7) are dominated by L2 write-back timing (0 MB writes mean the output stayed in
L2); compare the large shapes 12 and 19 only.

## R5 / R6

P16: sign right on 30/32 decided points, median ratio error 1.343, measured FP16-input crossover N = 614 / 500 / 371 /
332 vs predicted 491 / 349 / 242 / 219 for (M, K) = (16384, 256) / (65536, 256) / (16384, 1152) / (65536, 1152)
(ratios 1.25-1.52, bound 1.5). The model over-predicts the FP16-input packer speedup; the crossover still moves down
from the FP32-packer measurement (436-859). M2: sign right on 21/24 decided points (all three wrong at M = 8192: (N, K) = (96, 320),
(640, 96), (1280, 96)), median ratio error 1.186. Both registered claims fail.

## Second review (E1, E1b, E2, E4; registered in STATUS 2026-11-24)

`run_e.sh` ran all four (log `run_e.log`, `log-*.txt`); `score_e.py` (bmq:latest, `PYTHONPATH` = this directory) writes `score_e.json`.

- **E1** (`e1-session{1,2,3}/`, TRT FP16 chains from `src/pipeline/trt_chain.py` in the same FP4 path, 50 frames x 3
  sessions): packed minus TRT-chain frame latency -0.02 [-0.09, +0.03], +0.04 [-0.04, +0.14], -0.46 [-0.72, -0.18],
  -0.51 [-0.68, -0.36] ms (PP KITTI, SECOND, PP nuScenes, DSVT). Registered claim (DSVT CI < 0) **holds**. TRT chain
  minus production: -0.36, -0.56, +0.05 [-0.20, +0.33], -4.09 ms. TRT chain rel. L2 error <= 0.62%.
- **E1b** (`e1b/kernels.json`): conv kernels prod / packed / TRT chain 0.45/0.50/0.45, 1.12/0.78/0.78,
  0.54/0.58/0.52, 5.56/2.51/2.70 ms per frame; production DSVT adds BN 0.59, copies 0.71, layout conversions 1.66 ms.
- **E2** (`e2/`, 50 frames, 1 session): packed minus production by stage (frame / backbone / head+NMS / preprocess):
  DSVT -4.22 / -3.59 / -0.74 / -0.08; PP nuScenes -0.58 / 0.00 / -0.48 / -0.23 (isolated NMS -0.30).
- **E4** (`e4_select.json`): rel. MSE picks fine-tuned on all four; validation-best on 3/4 (not DSVT: unequalized 77.20
  vs fine-tuned 76.82). Registered claim (>=3/4) **holds**.
