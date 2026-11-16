# FP4 break-even characterization (2026-11-16)

Sameer: "Make idea 1 the headline and proceed". `scripts/fp4_breakeven.py`, RTX 5080, Docker `bmq:sparse-int8`.
1. `shapes`: every packed FP4 GEMM (M, N, K) the four FP4 cells issue on 5 sweep frames (`shapes-*.json`).
2. `sweep`: per shape, and per observed (N, K) over M = 2^8..2^21 (M*K <= 2^28), CUDA-event medians of FP16*
   `torch.mm` (the lowered matched baseline, decision D1), FP4 activation `pack`, FP4 `gemm`, and pack+GEMM;
   10 warmups, 100 repeats, core-pinned. "Ideal packer" = FP4 GEMM + the bytes packing must move (FP32 read,
   E2M1 + E4M3 write) at the measured device copy bandwidth (779 GB/s). `analyze.py` -> `summary.txt`.

## Result
- The claim as first stated ("a row count M below which FP4 loses") is **falsified**: no M rescues FP4. At the
  largest M that fits, FP4 pack+GEMM is 0.28-0.77x FP16* for every N <= 512.
- The break-even is in **N (output channels)**: FP4 wins only at N = 1024 (1.16x) and N = 2048 (1.52x), and even an
  ideal standalone packer only moves the line to N ~ 512. Mechanism: unfused packing costs ~4.6 B per activation
  element, independent of N, while FP4's saving grows with N; at small N the FP16 GEMM is itself memory-bound.
- The packer is not the problem: 1.34-1.39x its bandwidth floor, call-weighted (2-15x only on tiny K=32 shapes).
- Call-weighted over the real LiDAR GEMMs: FP4 pack+GEMM 0.41-0.46x FP16*, ideal packer 0.54-0.61x, GEMM alone
  2.97-3.97x; packing is 85-88% of FP4 GEMM-path time; FP4 wins on 0-5% of calls (the N = 1024/2048 layers).
- LiDAR backbones are narrow (N = 16-256 on almost all layers), so they sit below the break-even.

## Caveats
- Microbenchmark on synthetic operands with the real shapes; FP16* excludes its cheaper cast (done before im2col).
- Pipeline backbone ratios (0.63-0.82x, Phase B) are higher than these per-GEMM ratios because non-GEMM work is shared.
- The N break-even was stated after seeing the data; it needs a pre-declared confirmation on held-out N values.
- One run, medians only; fused quantization (prior art: QuTLASS/MR-GPTQ) was not measured; "GEMM only" bounds it.

## Confirmation (items 1-4, Sameer: "Do as you suggested")
- Roofline model (`scripts/fp4_breakeven_model.py`: per kernel t = c + max(bytes/B, flops/P), fitted on `sweep.json`
  only) and 36 held-out shapes with (N, K) never swept were committed **before** measuring (`prediction.json`,
  commit 87741f6). N = 192/320 were added to the held-out grid before any measurement because the predicted
  K = 1152 break-even sat at the grid edge.
- Three independent runs (`confirm-{1,2,3}.json`, fresh container each; run-to-run spread <= 0.06x) scored by
  `check` -> `confirmation.txt`: **CONFIRMED**. Sign right on 30/30 decided points; median ratio error 1.16
  (<= 1.25); break-even N measured 436-859 vs predicted 365-698 (<= 1.5x). The model is ~16% optimistic for FP4.
- Pipeline link (`scripts/render_fp4_breakeven.py` -> `pipeline_link.txt`): per forward, the summed per-GEMM
  FP4 - FP16* difference explains 72% (PP KITTI), 89% (SECOND), 62% (PP nuScenes), 97% (DSVT) of the Phase B
  backbone FP4 - FP16* difference; packing alone is 2.1-12.7 ms per forward. The remainder is unexplained here
  (likely FP4's FP32 operand build, which is 2x the FP16* operand bytes; not measured).
- F7: `results/figures/fp4_breakeven_by_width.{pdf,png}`, caption in `captions.yaml`.
- Not done: vendor packer comparison (optional; the bandwidth-floor result covers it), fused quantization (prior art).
