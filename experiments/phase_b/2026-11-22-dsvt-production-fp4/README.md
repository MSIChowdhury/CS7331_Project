# W4c — FP4 linears inside production DSVT (STATUS 2026-11-21/22)

`scripts/dsvt_production_fp4.py`: the production DSVT FP16 path with its 64 backbone_3d linears replaced by the frozen
FP4 operators of the registered DSVT FP4 family (F3 glue); everything else production FP16.

- W4c-2 holds: full validation Car moderate AP_R11 77.16 vs 77.22 (production FP16); 3-class mAP R40 67.68 vs 68.25
  (`accuracy/accuracy.json`).
- W4c-1 falsified: frame 27.33 -> 29.13 ms, +1.79 [+1.77, +1.81] ms over 200 sweep frames (`measure/summary.json`).
- Why (`prof.txt`, one frame, kernel ms): the linears cost production 0.82 ms of FP16 GEMM. FP4 runs them in 0.62 ms of
  GEMM but adds 0.39 ms packing, 0.60 ms epilogue and 0.67 ms extra casts/copies. Even with all of that removed, the
  saving is bounded by 0.82 - 0.62 = 0.19 ms per frame (< 1%). Production DSVT spends its kernel time in the 2D BEV
  convolution (4.81 ms in one cuDNN implicit-GEMM kernel), BatchNorm and layout transforms; an FP4 implicit-GEMM
  convolution is the only FP4 lever left there, and none is available for SM120 in our stack.
