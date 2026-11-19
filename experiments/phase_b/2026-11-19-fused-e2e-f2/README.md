# F2 — faster quantize-on-gather FP4 packer, 2026-11-19

Claims pre-declared in STATUS.md (commit 61868ab) before measuring. Code: `gather_pack_fast` in
`src/pipeline/native/nvfp4_gather.cu` (float4 `__ldg` row loads, incremental im2col indexing, the 16 nibbles of a
block assembled in a register and written with one 8-byte store instead of per-nibble `subbyte_iterator` atomicCAS);
same max/scale arithmetic as F1. Selected by `fused_lowering.use_fused(True, fast=True)`; `scripts/fused_e2e.py --fast`.

- `check/` — F2a: first 5 sweep frames per config, F2-packed vs unfused FP4 detections, `torch.equal`.
- `kernel_profile.txt` — `prof.py` (F1's profiler with a third variant): CUDA kernel ms per frame by bucket.
- `measure/` — same protocol as F1 (50 sweep frames, shuffled order seed 7331, 10/100, wall median, core 2) with
  `fp4_fused_fast` as a fourth variant; `summary.txt`, `paired.txt` (`paired.py`, 10k frame bootstrap).
- `gpu_state.log` — idle before; the second line was taken as the run ended.

| Config | gather_pack F1 → F2 (kernel ms/frame) | FP16* backbone | FP4 F2 backbone | F2 − FP16*, paired [95% CI] | frame F2 − FP16* |
|---|---|---|---|---|---|
| PP KITTI | 4.14 → 1.79 (2.31×) | 4.61 ms | 3.77 (1.22×) | −0.84 [−0.93, −0.79] | −0.82 [−0.92, −0.76] |
| SECOND KITTI | 8.67 → 4.16 (2.08×) | 10.59 | 8.48 (1.25×) | −2.11 [−2.26, −1.96] | −2.11 [−2.28, −1.96] |
| PP nuScenes | 5.05 → 2.25 (2.24×) | 5.05 | 4.19 (1.21×) | −0.86 [−1.09, −0.64] | −0.71 [−0.93, −0.51] |
| DSVT KITTI | 24.78 → 13.16 (1.88×) | 39.18 | 34.64 (1.13×) | −4.54 [−5.01, −4.04] | −4.46 [−4.91, −3.99] |

Verdicts: F2a pass (20/20 bitwise identical). F2b falsified as stated (1.88–2.31×, not ≥3×). F2c holds on PP KITTI
and, beyond the prediction, on all four configs: FP4 with the F2 packer has a faster backbone and frame than FP16*.
The end-to-end saving vs F1 (2.45 / 4.74 / 2.99 / 12.41 ms) matches the kernel-time saving (2.35 / 4.51 / 2.80 /
11.62 ms). FP16* is the matched lowered FP16 path (same glue), not production TensorRT FP16. FP16* in this run is
0.6–8% slower than in F1's run (thermal/session drift); only within-run paired comparisons are used.
