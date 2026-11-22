# W4a — where the gap between fused FP4 and production FP16 goes (STATUS 2026-11-21, descriptive)

`prof.py` (bmq:sparse-int8, core 2): first 10 sweep frames per config; production FP16 (inventory engine), fused
FP16* and fused FP4 (F3 glue). Wall median of 20 calls after 10 warmups; backbone = full - backbone-ablated frame;
kernel ms by bucket via torch.profiler (backbone = full - ablated kernel time). `profile.txt`, `profile.json`.

| Config | backbone wall: production FP16 / FP16* fused / FP4 fused (ms) | gap FP4 - production | FP4 data prep (gather) | GEMM/conv: production vs FP4 |
|---|---|---|---|---|
| PP KITTI | 1.65 / 3.07 / 2.60 | 0.95 | 0.99 | 0.63 vs 0.36 |
| SECOND | 5.21 / 7.72 / 6.43 | 1.22 | 2.03 | 1.53 vs 0.80 |
| PP nuScenes | 1.12 / 3.09 / 2.46 | 1.34 | 1.22 | 0.62 vs 0.32 |
| DSVT | 20.18 / 29.95 / 24.66 | 4.48 | 5.96 | 7.62 vs 3.15 |

The FP4 GEMMs already run about 2x faster than production's GEMM/convolution kernels; FP4's operand preparation alone
is at least the whole remaining gap in every config. Gates: W4b (cut FP4 data prep) passes everywhere (data prep >=
30% of the gap); W4c passes (production DSVT spends 7.62 ms in GEMM/conv kernels, enough to cover a 4.48 ms gap at the
measured ~2.4x FP4 GEMM speedup, before the cost of quantizing the linear inputs). Production DSVT's GEMM/conv bucket
also holds its 2D BEV convolutions and attention matmuls; W4c only replaces weighted linear layers.
