# A: NVFP4 implicit-GEMM convolution chains (registered 2026-11-22, STATUS Decisions Log)

Kernel: `src/pipeline/native/nvfp4_implicit.cu` (sm_120a `mma.sync ... kind::mxf4nvf4.block_scale`, BM128/BN64,
3-stage cp.async, im2col addressing on packed NVFP4 NHWC, epilogue alpha -> BF16 round -> bias -> ReLU ->
quantize-on-store). Integration: `src/pipeline/implicit_conv.py` (every 3x3 BaseBEVBackbone block chain);
equalization (A4): `src/pipeline/implicit_equalize.py`.

| Claim | Verdict | Evidence |
|---|---|---|
| Correctness gate | passes | `check.json` (bytes identical to pinned packer; 6 conv cases within 1 BF16 ulp), `e2e-check/`, `e2e-check-equalized/` (every conv of the 4 pipelines, teacher-forced, >= 99.99% within 1 ulp) |
| A1: faster than cuDNN FP16 NHWC on >= half of width>=128 shapes | HOLDS 16/16 (20/20 all), 1.31-2.24x | `bench.json` |
| A2: fused FP4 backbone beats production FP16 end to end (CI < 0) on >= 1 config | HOLDS on 3/4 | `measure/summary.json` |
| A3: dominant stage unchanged | HOLDS 4/4 | derived below |
| A4: equalized implicit FP4 within 1.0 point of pinned FP4 | holds DSVT, PP nuScenes; FAILS PP KITTI, SECOND | `accuracy/`, `accuracy-unequalized/` |
| A5: + bias correction, PP KITTI and SECOND within 1.0 point of pinned FP4 | HOLDS (-0.78, +0.03); lowers DSVT -1.34 and nuScenes -5.05 mAP vs A4 | `accuracy-biascorr/` |

A2 (100 sweep frames, frame ms, mean of per-frame wall medians; backbone = full - backbone-ablated):

| Config | Production FP16 | F3 FP4 | Implicit FP4 | Implicit - production [95% CI] |
|---|---|---|---|---|
| PP KITTI | 6.95 (bb 1.62) | 7.82 (2.51) | 6.67 (1.32) | -0.28 [-0.30, -0.26] |
| SECOND | 9.14 (4.98) | 10.07 (5.92) | 8.59 (4.46) | -0.55 [-0.58, -0.52] |
| PP nuScenes | 31.96 (1.26) | 33.61 (2.69) | 31.96 (1.10) | -0.00 [-0.09, +0.10] (tie) |
| DSVT | 27.30 (19.76) | 30.48 (23.58) | 22.94 (16.03) | -4.36 [-4.45, -4.28] |

A3: on SECOND and DSVT the implicit FP4 backbone (4.46, 16.03 ms) exceeds the sum of all other stages (4.14, 6.91 ms),
so it stays dominant, as at production FP16 (4.98 of 9.14, 19.76 of 27.30). On PP KITTI and PP nuScenes the backbone
was not dominant (preprocess resp. head+NMS, T2 fused rows) and only shrank; the other stages run the same code
(non-backbone time 5.33 vs 5.35 ms, 30.70 vs 30.85 ms). H2 stays unconfirmed.

A4 accuracy (full val; KITTI Car AP_R11 moderate, nuScenes mAP/NDS):

| Config | Pinned FP4 | Implicit, unequalized | Implicit, equalized | A4 |
|---|---|---|---|---|
| PP KITTI | 76.38 | 71.35 | 71.35 | fails (-5.03) |
| SECOND | 72.85 | 69.51 | 69.26 | fails (-3.59) |
| DSVT | 75.67 | 77.20 | 76.79 | holds (+1.12) |
| PP nuScenes | 39.24 / 54.75 | 35.53 | 38.35 / 54.31 | holds (-0.89) |

Diagnosis of the PP KITTI / SECOND loss (`diag_recipe.py`, `diag_chain.py`, `diag_clip.py`, `accuracy-block-diag/`):
channels-innermost (kh, kw, c) blocks share one scale across 16 channels, so outlier channels zero 2-3.6x more
nonzero activations than the pinned (c, kh, kw) blocks; the loss is non-additive across blocks (any single block
<= 1.1 points, all three -5.0) and not clipping (0 elements clipped). Equalization helps DSVT/nuScenes, not these two.
So the measured trade-off: DSVT FP4 is 16% faster than production FP16 at 76.79 vs 77.26 FP16* AP; on PP KITTI and
SECOND the latency win costs 3.6-5.0 points against the pinned FP4 recipe.

## A5: bias correction (registered 2026-11-23, before measuring)

Empirical bias correction (Nagel et al. 2019, Sec. 4.2) on top of A4: per chain conv in forward order, bias +=
pinned-FP4 minus implicit mean pre-ReLU output per channel, over the FP4 family's 100 frozen calibration frames
(`src/pipeline/implicit_biascorr.py`; biases cached in `equalization/<config>-bias.json`, log lines give the relative
shift per layer, 2-36% on PP KITTI). Kernels unchanged, so latency is unchanged. Full validation (`accuracy-biascorr/`):

| Config | Pinned FP4 | A4 (equalized) | A5 (equalized + bias corr.) | A5 vs pinned |
|---|---|---|---|---|
| PP KITTI | 76.38 | 71.35 | 75.60 | -0.78 |
| SECOND | 72.85 | 69.26 | 72.88 | +0.03 |
| DSVT | 75.67 | 76.79 | 75.45 | -0.22 |
| PP nuScenes | 39.24 / 54.75 | 38.35 / 54.31 | 33.30 / 51.68 | -5.94 mAP |

A5 HOLDS as registered (PP KITTI and SECOND within 1.0 point of pinned FP4). It does not transfer: it lowers DSVT by
1.34 and PP nuScenes by 5.05 mAP against A4. Matching the pinned path's channel means pulls DSVT down to the pinned
recipe; on nuScenes (10-sweep pillars, different statistics) a mean shift is not the error. No single recipe is
within 1 point of pinned FP4 on all four configs; choosing A4 or A5 per config was not registered and is reported as
such, not as a held claim.

## Energy vs production FP16 (descriptive, registered 2026-11-23 before measuring)

`energy.py`, 50 sweep frames, GPU+CPU idle-subtracted energy per frame, ratio of means [95% frame bootstrap]
(`energy/summary.json`): PP KITTI 0.88 [0.87, 0.90], SECOND 1.00 [0.97, 1.03], PP nuScenes 0.98 [0.95, 1.02],
DSVT 0.72 [0.71, 0.74] (1521 -> 1099 mJ). The stated expectation (below 1 on DSVT) holds. Caveat: the window-derived
latency ratio is 0.95 on all four, including PP nuScenes where the paired wall-median A2 measurement is a tie; the
energy window's mean per-iteration time includes per-call synchronization and is not used as a latency result. Idle
GPU power read 69-73 W at meter start (GPU still at boost after model load), the study method's known idle bias.

## A6: validation-free recipe choice (registered 2026-11-23; A4/A5 accuracies already known, disclosed)

`select_recipe.py` (`select_recipe.json`; first run `select_recipe-run1.txt` ran out of GPU memory on DSVT, rerun
with references on the CPU in `select_recipe-dsvt.txt`). Relative MSE of the backbone output vs matched FP16* on
50 controller_train frames, A4 / A5: PP KITTI 0.497 / 0.593 -> A4 (wrong: A4 71.35, A5 75.60); SECOND 0.414 / 0.277
-> A5 (right); PP nuScenes 0.791 / 0.808 -> A4 (right); DSVT 0.312 / 0.407 -> A4 (right). A6 FAILS: feature error
against FP16* does not rank the recipes by detection accuracy on PP KITTI. No validation-free single recipe found.

## A7: distillation QAT (registered 2026-11-23, before measuring)

`qat.py`: from A4, train each chain conv's equalized weight and bias (all scales frozen) so each backbone block's
fake-quantized output (the extension's own packers, BF16 rounding, straight-through gradients) matches the same block
in FP32 on the same FP4-pipeline input. Adam, 2000 steps, cosine; lr from {3e-5, 1e-4, 3e-4} by loss on the 50 A6
controller_train frames; 250 KITTI training frames (all on disk outside those 50 and the held-out roles) or 1000
nuScenes train tokens. Weights in `qat/<config>/chain.pt`; `e2e.py accuracy --qat`; runner `run_qat.sh`, log `qat.log`.
The deployed kernels reproduce the trained recipe on every config (`deploy_check` in `qat/<config>/summary.json`).

| Config | Selection loss A4 -> QAT | lr | Pinned FP4 | A4 | A5 | **A7 (QAT)** | A7 vs pinned |
|---|---|---|---|---|---|---|---|
| PP KITTI | 2.108 -> 0.117 | 3e-4 | 76.38 | 71.35 | 75.60 | **76.51** | +0.13 |
| SECOND | 0.887 -> 0.008 | 3e-4 | 72.85 | 69.26 | 72.88 | **72.86** | +0.01 |
| DSVT | 0.533 -> 0.016 | 3e-4 | 75.67 | 76.79 | 75.45 | **76.82** | +1.15 |
| PP nuScenes | 1.518 -> 0.183 | 3e-4 | 39.24 / 54.75 | 38.35 / 54.31 | 33.30 / 51.68 | **43.38 / 57.29** | +4.14 mAP |

A7 HOLDS: one procedure, all 4 within 1.0 point of pinned FP4 (3 above it; nuScenes within 1.32 mAP of matched
FP16 44.70). Kernels and scales unchanged, so A2 latency holds as measured. Caveats: lr picked at the grid edge
(3e-4) everywhere; KITTI training used only the 250 training frames on disk; energy was measured with A5 biases
(same kernels). Training time: 3 / 4 / 14 / 6 min (PP KITTI / SECOND / DSVT / nuScenes) for the 3-lr grid.

## Reader revision (2026-11-24): energy with fine-tuned weights, DSVT baseline drift, latency replication

E-QAT (`energy.py --qat`, `energy-qat/`, 50 sweep frames, no other load): packed FP4 / production FP16 energy per
frame 0.88 [0.86, 0.90], 1.00 [0.97, 1.02], 0.98 [0.96, 1.00], 0.74 [0.72, 0.76] (PP KITTI / SECOND / PP nuScenes /
DSVT), within the CIs of the A5-bias run (same kernels; only weights differ).

D-DSVT (`dsvt_frames.py`, `dsvt_frames.txt`): production FP16 DSVT on the 100 sweep frames and the first 100
controller_test frames, interleaved in one session: 25.79 vs 25.81 ms (33 frames shared). The earlier 22.37 ms
(controller traces, cpu@0.5, 2026-11-19; 22.69 ms at the default NMS) vs 27.30 ms (sweep, 2026-11-22) is therefore a
day/session effect, not a frame-set effect. Every production comparison in the report is within one session.

R-A2 (`e2e.py measure --qat --frames 50`, `measure-replication/`, new session, fine-tuned weights): packed FP4 minus
production FP16 frame latency -0.34 [-0.39, -0.31] ms (PP KITTI, 7.16 -> 6.82), -0.48 [-0.51, -0.44] (SECOND, 9.09 ->
8.61), -4.83 [-5.13, -4.52] (DSVT, 26.16 -> 21.32), -0.49 [-0.80, -0.19] (PP nuScenes, 30.47 -> 29.97; backbone 0.98
vs 0.91 ms, so this gain is outside the backbone and is not counted). Holds as registered.
