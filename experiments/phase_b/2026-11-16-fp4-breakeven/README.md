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
