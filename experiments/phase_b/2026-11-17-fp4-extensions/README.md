# FP4 break-even extensions X1-X3 (2026-11-17)

Sameer: "Do your recommendations in the order you suggested and run it and show me". Claims and predictions were
committed before measuring (ee2857c, `prediction.json`, from the 2026-11-16 roofline fit with no refit).
`scripts/fp4_extensions.py`, RTX 5080, Docker `bmq:sparse-int8`, 3 independent runs (`run-{1,2,3}.json`, seeds
7332-7334 after 7331, fresh container each), scored by `check` -> `check.txt`. Kernel:
`src/pipeline/native/nvfp4_fused.cu` (CUTLASS v3.9.2 79b types, E4M3 output scales).

## Results
- **Chain check passes.** The fused GEMM's NVFP4 output, fed as the A operand of the next FP4 GEMM, matches the FP32
  reference with 9.5% relative error on all 3 shapes x 3 runs, which is one NVFP4 rounding of the intermediate. The
  output scale layout is therefore a valid next-layer input.
- **X1 is falsified as stated.** Fused FP4 does not beat FP16* on every shape: it wins on 70 of 112 decided points.
  It loses on shallow reductions: K <= 256 at narrow N (0.61-0.95x), DSVT's N = 192, K = 192 attention projections
  (0.57-0.90x) and K = 32 (0.41-0.52x). The model's median ratio error is 1.94 (criterion 1.25), and it is
  optimistic mainly at K <= 256, where the epilogue's per-output work (block maximum, rounding, scale write) is
  comparable to the main loop and is not in the model. The break-even therefore moves rather than disappears: from
  N of about 436-859 (unfused) to about N = 100-250 at K = 256, and none at K >= 1152 in the grid.
- **Call-weighted over the real LiDAR GEMMs, fused FP4 wins clearly**: 2.38x (PP KITTI), 3.13x (SECOND), 2.56x
  (PP nuScenes), 2.54x (DSVT) against FP16*, versus 0.43-0.48x unfused and 2.77-3.85x for the GEMM alone. Per
  forward, fused FP4 saves 0.68-3.97 ms on the GEMM path where unfused FP4 costs 1.26-7.92 ms.
- **Backbone projection (`projection.txt`)**: keeping the part of the measured FP4 slowdown that the GEMM path does
  not explain, fused FP4 would make the backbone 1.03x (PP KITTI), 1.11x (SECOND), 0.93x (PP nuScenes) and 1.11x
  (DSVT) faster than FP16*; 1.12-1.20x if that remainder also vanished. Fusion removes the penalty but not the
  Amdahl limit: the GEMMs are a fraction of backbone time.
- **X2 confirmed**: grouping DSVT's query and key into one N = 384 GEMM raises unfused FP4 from 0.37-0.46x to
  0.56-0.63x of FP16* doing the same grouped work, and stays below 1 at every M.
- **X3 confirmed (analytic)**: a weight-only FP4 path is bounded at < 0.05% call-weighted, because LiDAR GEMM weights
  are tiny (K x N) next to the M x K activations.

## Caveats
- Synthetic operands with the real shapes. Fused timing assumes the producer of each activation is itself a fused
  FP4 GEMM; im2col of packed FP4 data for 3x3 convolutions is excluded, as FP16*'s im2col is.
- SECOND's N = 16 calls (60 of the recorded calls) are excluded: FP4 output needs N % 32 == 0.
- The projection is not a pipeline measurement. The unexplained remainder (0.41-1.07 ms) is kept, not modelled.
- The per-forward accounting in `check` was corrected after the first scoring to divide by forwards (calls / GEMMs
  per forward, as `pipeline_link.txt`), not by 5 frames; no claim or prediction changed.
