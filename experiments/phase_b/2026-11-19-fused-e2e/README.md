# F1 — end-to-end fused FP4 (quantize-on-gather), 2026-11-19

Claims pre-declared in STATUS.md (commit da57d98) before measuring. Code: `src/pipeline/native/nvfp4_gather.{cu,cpp}`,
`src/pipeline/fused_lowering.py` (run-time patch; pinned `fast_lowering.py` untouched), `scripts/fused_e2e.py`.

- `check/` — F1a: first 5 sweep frames per config, detections fused vs unfused FP4 compared with `torch.equal`.
  `count_fused.py` (run separately, output quoted here) confirmed the fused path ran: fused GEMM calls per frame by
  gather mode — PP KITTI conv 16 + deconv 3; SECOND sparse 12 + conv 12 + deconv 2; PP nuScenes conv 17 + deconv 2;
  DSVT dense 64 + conv 12 + deconv 2; all frames had detections.
- `measure/` — F1b/F1c: 50 sweep frames per config, FP16* / unfused FP4 / fused FP4, full and backbone-ablated
  frames, order shuffled per frame (seed 7331), 10 warmups / 100 repeats, wall median, core 2, 1 thread, TF32 off.
  `summary.txt` (`python -m scripts.fused_e2e summary`), `paired.txt` (`paired.py`, 10k frame bootstrap).
- `kernel_profile.txt` — `prof.py`: torch.profiler, frame 0 of each config, 20 full frames after 10 warmups, CUDA
  kernel time per frame by category (approximate: name-based buckets, summed kernel time, no overlap accounting).
- `gpu_state.log` — idle before (180 MHz, 33 W, no compute process); the "after" line was taken as the run ended.

| Config | FP16* backbone | unfused FP4 | fused FP4 | unfused − fused, paired [95% CI] | fused − FP16* |
|---|---|---|---|---|---|
| PP KITTI | 4.58 ms | 6.26 | 6.23 | +0.025 [+0.020, +0.029] | +1.66 |
| SECOND KITTI | 9.91 | 13.32 | 12.30 | +1.02 [+0.95, +1.10] | +2.38 |
| PP nuScenes | 4.80 | 6.89 | 6.88 | +0.006 [−0.002, +0.015] | +2.08 |
| DSVT KITTI | 36.37 | 45.14 | 43.83 | +1.31 [+1.25, +1.40] | +7.45 |

Verdicts: F1a pass (20/20 bitwise identical). F1b falsified as stated (PP nuScenes not distinguishable; PP KITTI
faster by only 0.4%). F1c holds (fused FP4 0.70–0.83x of FP16* everywhere). Why: the gather-pack kernel costs about
what it replaces (PP KITTI 4.14 ms vs 1.84 ms of copies saved + 2.05 ms unfused packing; DSVT 24.8 vs 12.6 + 12.5).
Packing time alone exceeds the whole fused−FP16* gap in every config (go/no-go rule met), and the FP4 GEMMs
themselves take only 0.5–3.0 ms per frame.
