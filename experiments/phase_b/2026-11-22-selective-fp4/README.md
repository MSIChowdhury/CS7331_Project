# B: FP4-selective tier (registered 2026-11-22; B0 selection fixed before timing)

Tier: matched FP16* family + the one GEMM the committed width break-even model selects (`selection.json`), taken from
the FP4 family. 100 sweep frames, paired 95% bootstrap CI (`measure/summary.json`).

| Config | Operator | FP16* | FP4 | Selective | Sel - FP16* | Sel - FP4 |
|---|---|---|---|---|---|---|
| PP KITTI | deblocks.2.0 | 8.52 | 8.08 | 8.47 | -0.055 [-0.068, -0.043] | +0.39 [+0.36, +0.41] |
| SECOND | deblocks.1.0 | 11.32 | 10.07 | 11.29 | -0.025 [-0.043, -0.007] | +1.22 [+1.19, +1.25] |
| DSVT | deblocks.1.0 | 35.78 | 30.41 | 35.59 | -0.189 [-0.208, -0.171] | +5.18 [+5.16, +5.21] |

B1 FALSIFIED (as expected at registration): the selected layer does win (selective beats FP16* on all 3, so the
per-layer prediction is right), but one layer cannot beat all-FP4 once the fused code makes FP4 win on every layer.
Accuracy not measured (gated on the latency part). PP nuScenes selects nothing.
