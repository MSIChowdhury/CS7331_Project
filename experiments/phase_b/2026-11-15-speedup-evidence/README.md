# Backbone speedup evidence (2026-11-15)

Analysis only: reads committed Phase B shards and T5 counters, measures nothing new.
Run from the repo root: `python3 -I experiments/phase_b/2026-11-15-speedup-evidence/evidence.py`. Output: `output.txt`.

1. Backbone-stage speedup vs matched FP16 with 95% frame-bootstrap CIs (200 frames, seed 0).
2. Per-kernel Nsight Speed-of-Light split of backbone kernel time (latency <60% SM and DRAM; else higher unit).
3. FP4 vs FP16* kernel-time change by kernel name.
4. FP4 GEMM vs FP16* GEMM time, and the FP4 activation packing kernel (`pack_two_level`) share.

T5 is one profiled pass of one frame under kernel replay (serialized, caches flushed): kernel times there are
not latency, and "FP4 without packing" is a counterfactual from kernel-time sums, not a measurement.
