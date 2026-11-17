# Measured fused FP4 on a real block: DSVT FFN (2026-11-17)

Sameer: "Do it and run it and show me". Claim B1 was committed before measuring (c361e22, STATUS.md).
`scripts/fp4_block.py`, kernel `src/pipeline/native/nvfp4_fused_act.cu` (79b-style NVFP4 output with per-channel
bias + GELU in the epilogue, E4M3 scales), RTX 5080, Docker `bmq:sparse-int8`, 3 runs (seeds 7331, 7333, 7334),
every recorded DSVT M for the block. `summary.txt` has the table.

## Result: B1 falsified
- Fused FP4 is 1.3-1.5x faster than the current unfused FP4 block (0.612 vs 0.899 ms per forward) and numerically
  identical to it (relative error 0.1045 vs FP32 for both, one NVFP4 rounding per GEMM input).
- But it stays slower than FP16* with cuBLASLt's own fused bias + GELU: 0.69-0.78x at every M (0.456 vs 0.612 ms per
  forward). Even if the preceding LayerNorm wrote NVFP4 (no x packing pass at all), it reaches only 0.83-0.95x.
- Consistent with X1: the FFN GEMMs (N, K) = (384, 192) and (192, 384) are shallow, the regime where X1 found that
  fused FP4 still loses (0.77-1.12x per GEMM). The X1 backbone projection (DSVT 1.11x) is carried by DSVT's deep 2D
  BEV backbone GEMMs (K = 1152-2304), not by the transformer blocks.
- The FFN blocks are 1.2% of the 36.82 ms FP16* DSVT backbone (8 blocks per forward), so this block alone does not
  decide the backbone result. It shows that on transformer-style layers of this width, fusion is not enough.

## Caveats
- Synthetic operands with DSVT's shapes; frozen global scales from an FP32 reference pass.
- The FP16* baseline is also fused (cuBLASLt bias + GELU epilogue), which is the fair comparison; against unfused
  FP16* (separate kernels) fused FP4 is 0.78-0.84x.
