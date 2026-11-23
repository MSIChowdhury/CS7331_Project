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
