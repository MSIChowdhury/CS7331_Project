# R0: clean rerun of the Nov 17 GPU measurements (2026-11-19)

Pre-declared in STATUS.md (f83ad02) before measuring. Same scripts, seeds and scoring as Nov 17
(`scripts/rerun_summaries.py` reproduces the Nov 17 summaries exactly). GPU idle before each run (32 W, 0%, 180 MHz;
only gnome-remote-desktop, 422 MiB, no compute work), checked before and after each run (`gpu_state.log`). On Nov 17
another process used the GPU (idle 60-67 W). The clean numbers replace the Nov 17 numbers in the paper.

| Run | Nov 17 | Clean (Nov 19) | Verdict |
|---|---|---|---|
| X1 fused GEMM (`fp4-extensions/check.txt`) | wins 70/112, median error 1.94, call-weighted 2.38-3.13x | wins 70/112 (4 borderline shapes swap), error 1.83, 2.37-3.15x | X1 falsified, unchanged |
| X2 / X3 / chain | 0.37-0.46 -> 0.56-0.63x; < 0.05%; 9.5% | 0.36-0.47 -> 0.55-0.64x; < 0.05%; 9.5% | unchanged |
| B1 DSVT FFN block (`fp4-block/summary.txt`) | fused 0.69-0.78x of FP16*, 0.612 vs 0.456 ms/forward; LN-fed 0.83-0.95x | 0.69-0.78x, 0.613 vs 0.456; 0.84-0.95x | B1 falsified, unchanged |
| C1 clock pilot (`clock-pilot/summary.txt`) | unfused swap cost 0-8.4%; fused >= 10% in 2/4; optima 1200-2000 MHz; max clock +24-40% | unfused 0-6.6%; fused >= 10% in 1/4 (DSVT 12.0%); optima 1200-2000 MHz; max clock +31-52% | C1 no-go, unchanged |
| PP KITTI pipeline clocks (`clock-pipeline-clean/summary.txt`) | all optima 1600 MHz; saving 16.6/18.6/25.8%; FP4/FP16* 1.31-1.46x | FP16* and FP4 optimum 1600, production FP16 2000 (1600 within 8%); saving 18.6/20.7/17.8% at 1.10-1.33x latency; FP4/FP16* 1.37-1.45x | FP4 optimum still FP16*'s (0.0%) |

Notes
- Idle power is now 41-60 W across clocks in the pilot (was about 60-67 W), so the per-clock subtraction removed a
  larger, varying share on Nov 17. Latencies match Nov 17 to within about 2%.
- `clock-pipeline/` holds a failed first attempt: the pinned-implementation check refused a working-tree edit to
  `src/pipeline/fast_lowering.py` (since reverted; the fused glue moved to `src/pipeline/fused_lowering.py`). Nothing
  in it was measured. `clock-pipeline-clean/` is the valid run.
- Energy is noisier than latency: with 12 frames x 2 passes, per-clock pipeline energy moved by up to about 15% between
  the two days (production FP16 at 1600 MHz: 222.9 vs 255.5 mJ). Optimum clocks within about 8% of each other should be
  read as ties.
