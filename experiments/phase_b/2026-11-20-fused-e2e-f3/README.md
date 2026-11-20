# F3 — fused glue for both tiers, 2026-11-20

Claims pre-declared in STATUS.md (commit 7037743) before timing. Code: F3 section of `src/pipeline/native/nvfp4_gather.cu`
(hardware e2m1x2 conversion behind an exhaustive self-test, coalesced conv/deconv stores, fused epilogue, one-pass
FP16 gather), `src/pipeline/fused_lowering.configure`, `scripts/fused_e2e.py --f3`.

- `check/` — 5 sweep frames per config: FP4 (F3 + epilogue) vs pinned unfused FP4, and FP16* (gather + epilogue) vs
  pinned FP16*, `torch.equal` on all detection tensors: 20/20 and 20/20 bitwise identical.
- `kernel_profile.txt` — `prof.py`: CUDA kernel ms per full frame by bucket ("other" includes FP16's gather_half).
- `measure/` — F2's protocol (50 sweep frames, shuffled order seed 7331, 10/100, wall median, core 2); `summary.txt`,
  `paired.txt` (`paired.py`). `run.json` was written after the run from `results.csv` (1600/1600 rows): the script's
  own write failed on a variable deleted before use (fixed; see its note).
- `gpu_state.log` — 53 W / 4% at start (a container had just exited), 92 W at the end.

| Config | FP16* orig glue | FP16* fused glue | FP4 F2 | FP4 F3 | F3a fused − orig FP16* | F3b FP4 F3 − fused FP16* [95% CI] |
|---|---|---|---|---|---|---|
| PP KITTI | 4.82 ms | 2.95 | 3.98 | 2.53 (1.17×) | −38.8% | −0.42 [−0.44, −0.41] |
| SECOND KITTI | 10.39 | 7.11 | 8.28 | 5.87 (1.21×) | −31.6% | −1.23 [−1.27, −1.20] |
| PP nuScenes | 5.57 | 2.93 | 4.41 | 2.60 (1.12×) | −47.5% | −0.33 [−0.79, +0.14] |
| DSVT KITTI | 40.67 | 28.40 | 36.01 | 23.10 (1.23×) | −30.2% | −5.31 [−5.84, −4.76] |

Verdicts: F3a holds (FP16* itself 30–48% faster with fused glue). F3b holds on 3 of 4; on PP nuScenes the difference is
not distinguishable from 0, so F3b is falsified as stated. F3c: FP4 F3's backbone speedup is 1.91/1.77/2.14/1.76x against
original-glue FP16* (F2 in this run: 1.21/1.25/1.26/1.13x) and 1.17/1.21/1.12/1.23x against fused-glue FP16*; the
like-for-like figure is the second. Whole frames: FP4 F3 vs fused FP16* −0.41 / −1.24 / −0.37 [−0.77, +0.04] / −5.35 ms. Glue, not precision, is the
larger lever on every config: fusing it saves FP16* 1.9–12.3 ms; FP4 then adds 0.3–5.3 ms.
