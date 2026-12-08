# Report claims audit (author-only, not part of the PDF)

Every number in `report.tex` (2026-11-24 reader revision; reviewer-revision rows updated the same day), with its implementation, baseline, scope, metric, frame
set and source. Status: OK = checked against the source in this revision, or carried unchanged from the audited
`report/CLAIMS.md` row for the same sentence; OPEN = unresolved, do not smooth over.
Abbreviations: prod = production FP16; mFP16 = matched FP16 (FP16*); fFP4 / fmFP16 = fused FP4 / fused matched FP16;
PC = packed-convolution FP4; FT = fine-tuning; sweep = the 200 fixed sweep frames (validation split).

## Abstract and introduction

| Claim | Impl. vs baseline | Scope | Metric / set | Source | Status |
|---|---|---|---|---|---|
| FP4 GEMMs 2.7-3.4x faster | unfused FP4 GEMM kernels vs mFP16 GEMM kernels | kernel (summed per backbone) | GPU time, Nsight split | `experiments/phase_b/2026-11-15-speedup-evidence/output.txt` | OK |
| FP4 backbones 18-37% slower | unfused FP4 vs mFP16 | backbone | marginal backbone latency, sweep | `experiments/phase_b/*/summary/summary.json` | OK |
| Frames 8-19% slower | unfused FP4 vs mFP16 | frame | sweep | same | OK |
| Packing 30-37% of FP4 backbone GPU time | unfused FP4 | kernel share | Nsight, 1 pass | speedup-evidence `output.txt` | OK |
| Crossover 436-859 output channels | unfused FP4 pack+GEMM vs mFP16 GEMM | kernel | held-out shapes, K in {256,1152}, M in {16384,65536}, 3 runs | `2026-11-16-fp4-breakeven/confirmation.txt` | OK |
| LiDAR layers mostly N=16-256 | -- | call-weighted | recorded shapes, 5 frames | `pipeline_link.txt`, `shapes-*.json` | OK |
| PC kernel 1.31-2.24x vs cuDNN FP16, 20/20 shapes | PC conv (incl. output packing) vs cuDNN FP16 channels-last conv + bias | kernel | CUDA events | `2026-11-22-implicit-conv/bench.json` | OK |
| 4 of 4 configs beat prod in 3 sessions, 1.6-17% (claim registered for 3; PP nuScenes reported) | PC (FT weights) vs prod | frame | first 100 sweep frames x 3 sessions, two-level (session, frame) 95% CI | `2026-11-24-reviewer-revision/score.json` R1 | OK |
| DSVT 25.81 -> 21.33 ms (17.4%) | PC (FT weights) vs prod | frame | same | same | OK (CI -5.14 to -3.73 ms) |
| TensorRT FP16 convs faster on 16 of 20 shapes | PC chain conv vs TRT 10.9 FP16 conv+bias+ReLU engine, best of HWC8/linear | kernel | CUDA events | `2026-11-24-reviewer-revision/kernels/kernel_ablation.json`, `score.json` R3 | OK (12/16 wide; geomean 0.88x) |
| Most of the gain from convolving packed inputs without unfolding | PC vs FP32-out + separate pack vs fused FP4 | backbone | 50 sweep frames, 1 session | `score.json` R2 | OK (93-99%, 110% on nuScenes; 0.01-0.46 ms from packed output) |
| DSVT energy ratio | PC (FT weights) vs prod | frame energy GPU+CPU | 50 sweep frames | `implicit-conv/energy-qat/summary.json` | OK (0.74 [0.72, 0.76]; run with no other load) |
| Losses vs FP16 0.78 and 0.40 Car AP (PP KITTI, DSVT), 1.29 mAP (nuScenes), 5.74 SECOND (abstract corrected 2026-11-24: it had said "0.40-0.78 Car AP on three configurations") | PC after FT vs prod | accuracy | Car AP_R11 moderate / nuScenes mAP, full val | T1 (`fp16_baseline_reproduction.tex`), `accuracy-qat/*/accuracy.json` | OK (76.51-77.29=-0.78; 72.86-78.60=-5.74; 43.38-44.67=-1.29 mAP; 76.82-77.22=-0.40) |
| Fused FP4 backbone 1.09-1.22x | fFP4 vs fmFP16 | backbone | sweep (200), F3 rerun | `2026-11-21-f3-rerun/*/summary/summary.txt` | OK |

## Section 3

| Claim | Impl. vs baseline | Scope | Metric / set | Source | Status |
|---|---|---|---|---|---|
| BF16/FP8/INT8 change latency <= 11% | each vs its mFP16 | frame | sweep | phase_b summaries | OK |
| No precision > 1.31x backbone | vs mFP16 | backbone | sweep | same | OK |
| PP KITTI FP4 12.16 vs prod 7.20 ms | unfused FP4 vs prod | frame | sweep (different families, same sweep) | `speedup-evidence/output.txt` | OK |
| Amdahl within 1.02% (H1 fails) | all tiers | frame | sweep | T2 | OK |
| Dominant stage unchanged under precision change; fusion moved PP KITTI to preprocessing (38-40%) | mFP16/FP4 and fmFP16/fFP4 | stage | sweep | T2 fused rows; f3-rerun README | OK |
| NMS latency range up to 13.7% | across 5 tiers | NMS stage | sweep | T2 | OK |
| 199 vs 180 kernels, 7.46 vs 5.80 ms (PP KITTI) | unfused FP4 vs mFP16 | backbone kernels | Nsight 1 pass | T5 | OK |
| Packer >= 4.56 B/elem, 1.34-1.39x of bound, ideal packer 0.54-0.61x | unfused FP4 | kernel | real shapes, 779 GB/s copy | `2026-11-16-fp4-breakeven/summary.txt` | OK |
| 0.28-0.80x for N<=512; 1.16x N=1024; 1.52x N=2048 | pack+FP4 GEMM vs mFP16 GEMM | kernel | largest M that fits | breakeven `summary.txt` | OK |
| Fit: c 5.0/6.5/10.7 us; B 1089/942/629 GB/s; P 84/600 TFLOP/s | FP16 GEMM / FP4 GEMM / pack | model | first sweep only, least squares in log time | `prediction.json` (`parameters_log`, exp of ms, bytes/ms, flops/ms); `scripts/fp4_breakeven_model.py` | OK (pack P is unused: flops = 0) |
| Held-out: 30/30 signs, median error 16%, crossover 436-859 vs predicted 365-698 | model vs measurement | kernel | 36 shapes, 3 runs | `confirmation.txt` | OK |
| Real calls: 0.41-0.46x, packing 85-88%, FP4 wins 0-5% of calls | pack+GEMM vs mFP16 | kernel, call-weighted | recorded shapes | `pipeline_link.txt` | OK |
| Explains 72/89/62/97% of backbone slowdown | per-GEMM delta vs measured | backbone | -- | `pipeline_link.txt` | OK |
| Fused GEMM lost/tied 49 of 118 shapes; model median error 1.83x | fused-epilogue FP4 GEMM vs mFP16 | kernel | 3 runs | `2026-11-17-fp4-extensions/check.txt`, clean rerun | OK |
| fmFP16 30-48% faster than mFP16 | fmFP16 vs mFP16 | backbone | 50 sweep frames | `2026-11-20-fused-e2e-f3/README.md` | OK |
| Frames 8.66->8.32, 11.81->10.63, 36.12->30.90; nuScenes 34.48 vs 34.41 | fFP4 vs fmFP16 | frame | sweep (200) | f3-rerun summaries | OK (nuScenes: FP4 34.48, FP16* 34.41) |
| nuScenes backbone 8% of frame (fused) | fmFP16 | share | sweep | f3-rerun | OK |
| fFP4 7.82/10.07/33.61/30.48 vs prod 6.95/9.14/31.96/27.30 | fFP4 vs prod | frame | first 100 sweep frames, one session (2026-11-22) | `implicit-conv/measure/summary.json` | OK (replaces the older controller-test-frame numbers 7.68/.../29.63 vs 6.87/.../22.37) |
| Operand preparation 0.99/2.03/1.22/5.96 ms >= gap; FP4 GEMMs ~2x prod kernels | fFP4 vs prod | kernel groups | 10 sweep frames | `2026-11-21-production-gap/README.md` | OK |
| Quantize-once: SECOND -0.125 ms | -- | backbone | 95% CI [-0.154,-0.091] | `2026-11-21-w4b/README.md` | OK |
| FP4 linears in prod DSVT: +1.79 ms; 0.82 vs 0.62 + 1.66 ms | FP4-in-prod vs prod | frame / layer | 200 frames | `2026-11-22-dsvt-production-fp4/README.md` | OK |
| cuDNN implicit GEMM 4.81 ms in prod DSVT | prod | kernel | profile | production-gap README | OK |

## Section 4

| Claim | Source | Status |
|---|---|---|
| Zeroed nonzero activations 2-3.6x | STATUS 2026-11-22 (`diag_recipe.py`) | OK |
| Before equalization: -5.03 PP KITTI, -3.34 SECOND, -3.71 mAP nuScenes, +1.53 DSVT vs original FP4 recipe | `accuracy-unequalized/`, Phase A lowered-family CSVs | OK |
| Bias correction cost nuScenes 5.05 mAP (vs equalized 38.35) | `accuracy-biascorr/` | OK |
| Recipe rule chose wrongly on PP KITTI | `select_recipe.json` | OK |
| FT: 2000 steps, 250 KITTI / 1000 nuScenes frames, <= 14 min, lr on 50 other training frames | `qat/*/summary.json`, `qat.log` | OK |
| FT vs original recipe: +0.13, +0.01, +1.15, +4.14 mAP | `accuracy-qat/` vs lowered-family CSVs | OK |
| Packer bytes identical; per-layer gate 99.9%, worst of 168 layers 99.994% | `check.json`, `e2e-check-equalized/check.json` | OK |

## Section 5

| Claim | Impl. vs baseline | Scope | Set | Source | Status |
|---|---|---|---|---|---|
| Frame -0.28 (4.0%), -0.55 (6.0%), -4.36 ms (16.0%); nuScenes tie [-0.09,+0.10] | PC vs prod | frame | first 100 sweep, one session | `measure/summary.json` | OK |
| Backbone 1.62->1.32, 4.98->4.46, 1.26->1.10, 19.76->16.03 ms | PC vs prod | backbone (full minus backbone-ablated) | same | same | OK |
| PC saves 1.16-7.54 ms vs fFP4 | PC vs fFP4 | frame | same | same | OK |
| DSVT backbone 72% of prod frame; PP nuScenes 4% | prod | share | same | same | OK |
| Accuracy rows of T7 | -- | -- | full val | `scripts/render_final_results.py` | OK |
| SECOND original recipe -5.77 vs mFP16; BF16 78.64, FP8 78.54 | vs mFP16 78.62 | accuracy | full val | `phase_a_second_lowered_family_accuracy.csv` | OK |
| Other original-recipe losses 0.85, 1.58, 5.46 mAP | vs mFP16 | accuracy | full val | lowered-family CSVs | OK |
| Unfused FP4 energy 1.25-1.50x mFP16, latency 1.09-1.24x; 1.53-3.97x prod | -- | frame energy | sweep | `2026-11-17-energy/summary.csv` | OK |
| Fused energy 0.88/0.81/0.95/0.82 (+-0.02) | fFP4 vs fmFP16 | frame energy | sweep | `f3-rerun/energy.txt` | OK |
| PC energy vs prod | PC (FT weights) vs prod | frame energy | 50 sweep | `energy-qat/summary.json` | OK (0.88, 1.00, 0.98, 0.74) |
| Clock 1600-2000 MHz saves 17.8-20.7% | all tiers, PP KITTI, original code | frame energy | -- | clock-pipeline-clean | OK |
| Controller: oracle 0.006-0.089 ms; NMS <= 9.6%; learners 0.06-0.38 ms slower, 1.10-4.25 AP_R40 points more accurate | vs fixed cpu@0.5 | frame | 500 controller-test frames x 5 seeds | T3; controller-evaluation | OK |
| Kernel TQL: 0.075 ms over 27 settings; 3,190 vs 11,745 updates | -- | -- | -- | T4 | OK |
| Headroom 0.02-1.33% over 11 cells, below NMS share | hindsight oracle vs best fixed | frame | controller traces | `2026-11-22-headroom-bound/bound.txt` | OK |
| nuScenes threshold 0.3: 17.60 -> 36.08 mAP (FP16, target's own 100 frames) | -- | accuracy | 100 controller-test frames, not full val | `2026-11-21-f3-transfer/scorecard.txt` | OK (stated as "on those frames") |
| INT8: -32.05 / -41.64; tuned 76.24 vs 77.33, 40.89 vs 44.67 mAP | INT8 vs its matched FP16 (TensorRT INT8 family) | accuracy | full val | int8 block-diagnostic / scale-search READMEs | OK |

## Resolved discrepancies

| Item | Finding | Status |
|---|---|---|
| DSVT prod 22.37 ms (old Sec. 5.7) vs 27.30 ms (old Sec. 5.8) | 22.37 ms is the controller traces (first 100 controller-test frames, cpu@0.5, 2026-11-19); at the default gpu@0.1 on the same frames it is 22.69 ms, so the NMS setting explains ~0.3 ms. In one session, both frame sets interleaved (`dsvt_frames.txt`): 25.79 vs 25.81 ms, so not a frame-set effect but day/session drift (22.69, 27.30, 25.79 ms on three days). The paper compares only within one session and reports a registered replication (`measure-replication/`: DSVT 26.16 -> 21.32 ms). | OK |
| Old text "at least 99.99%" | The gate was 99.9%; the measured worst layer is 99.994%. Paper now states both. | OK |
| Brief's accuracy losses (0.78, 5.74, 1.29, 0.40) | Match PC after FT vs prod exactly. | OK |
| Same-session replication of the 3-of-4 claim | New session, FT weights, 50 sweep frames: -0.34, -0.48, -4.83 ms (CIs below 0); PP nuScenes -0.49 ms but its backbone was not faster, so not counted | OK |

## Reviewer revision (2026-11-24), Sections 3.4, 5.1, 5.2, 6

| Claim | Impl. vs baseline | Scope | Metric / set | Source | Status |
|---|---|---|---|---|---|
| Fused FP4 7.94/10.01/32.63/29.01 vs prod 7.06/9.08/31.16/25.81 ms | fFP4 vs prod | frame | 3 sessions x 100 sweep frames | `score.json` R1 | OK |
| PC - prod: -0.34 (4.8%), -0.47 (5.1%), -0.50 (1.6%), -4.48 ms (17.4%); each session same sign | PC (FT) vs prod | frame | same, two-level CI | same | OK |
| Backbone 1.64->1.32, 4.90->4.45, 1.25->1.05, 18.29->14.43 ms | PC vs prod | backbone (full - ablated) | same | same (`session_backbone_ms`) | OK |
| PC saves 1.22-7.68 ms vs fused FP4 | PC vs fFP4 | frame | same | same | OK |
| Prod DSVT 23.92/27.26/26.25 ms; 22.69 ms earlier day | prod | frame | sessions; controller_test traces | `score.json`; phase_c transfer traces | OK |
| Clock 2707-2730 MHz p5-p95, no limiting reason, < 62 C, no other process | -- | GPU monitor | busy samples (> 60 W) | `session*/gpu_monitor.csv`, `score.json` monitor | OK (max temp 62 C; text says "below 62" -> "at most 62" fixed) |
| Round-trip variant keeps 93-99% of the saving (all on nuScenes); packed output 0.01-0.46 ms | PC vs roundtrip vs fFP4 | backbone | 50 sweep frames, seed 404 | `score.json` R2 | OK |
| TRT faster on 12/16 wide shapes, 0.88x geomean over 20; PC wins on 3 DSVT + 1 SECOND shape | see above | kernel | CUDA events | `score.json` R3 | OK |
| 2/4-stage pipelines -2% / +2% | PC variants | kernel | geomean over 20 | `score.json` R3 | OK |
| SECOND "about 5% lower frame latency" | PC vs prod | frame | sessions | R1 (5.1%) | OK |
| P16: crossover 332-614, 1.25-1.52x above prediction | pack16 + FP4 GEMM vs FP16 GEMM | kernel | held-out shapes, 3 runs | `p16_check.txt` | OK |
| M2: median error 1.19x, wrong winner on 3 of 24 | fused FP4 GEMM vs FP16 GEMM | kernel | 30 held-out shapes, 3 runs | `m2_check.txt` | OK |
| T7b unequalized / equalized / FT columns | PC | accuracy | full val | `accuracy-unequalized/`, `accuracy/`, `accuracy-qat/` | OK |
| FP32-out kernel 0.89x, + separate pack 1.13x, explicit unfold 12.7-13.5x (geomean, 20 shapes) | PC variants | kernel | CUDA events | `score.json` R3 | OK |
| Shape 12 DRAM: PC 11.5 R / 2.0 W MB; FP32 out 65 MB W; separate pack +69 MB R; explicit 2.9 GB; TRT 47.5 MB | PC variants, TRT | kernel | Nsight Compute dram__bytes | `score.json` R4, `traffic/shape12-*.csv` | OK (17.7->86.4 R; 1575+1340 MB; 36.4+11.1 MB) |

## Second review (2026-11-24): E1, E1b, E2, E4

| Claim | Impl. vs baseline | Scope | Metric / set | Source | Status |
|---|---|---|---|---|---|
| Packed vs TRT chains -0.3 / +0.4 / -1.4 / -2.0 % [CI] (T5a column, abstract, intro, 5.1, conclusion "tie within 0.4% on CNN", "2.0% faster on DSVT") | PC (FT) vs TRT 10.9 FP16 chain engines in the same FP4 path | frame | first 50 sweep frames x 3 sessions (seeds 505/606/707), two-level CI, % of TRT-chain frame | `2026-11-24-reviewer-revision/score_e.json` E1 | OK (registered claim: DSVT CI < 0, holds) |
| nuScenes backbone PC - TRT -0.25 ms [-0.73, +0.21] | same | backbone (full - ablation) | same | E1 `backbone` | OK |
| TRT chains vs prod saved 0.36 / 0.56 / 4.09 ms; nuScenes +0.05 [-0.20, +0.33] | TRT chain vs prod | frame | same | E1 `trt_chain_minus_production` | OK |
| TRT chain rel. L2 error at most 0.6% | TRT chain vs FP32 F.conv2d chain | per block, first frame | | E1 `trt_chain_rel_l2_error_max` (max 0.0062) | OK |
| Weighted single-layer TRT/PC 0.86 / 0.96 / 0.83 / 1.08 | single-layer TRT vs PC | kernel, call-weighted | | `score.json` R3 / kernel_ablation | OK (carried from prior session computation) |
| Conv kernels 0.45/0.50, 0.78/0.78, 0.52/0.58, 2.70/2.51 ms; PP copies +0.35; DSVT conv +2.9, BN +0.59, copies +0.71, layout 1.66 | prod / TRT chain / PC GPU kernel time | per-kernel, summed per frame | CUPTI, 5 frames x 20 calls | `e1b/kernels.json` | OK (DSVT conv 5.56-2.70=2.87; BN 1.49-0.90; copy 1.32-0.61) |
| DSVT 3.59 of 4.22 ms in backbone, 0.74 head+NMS; nuScenes 0.58: head+NMS 0.48 (NMS alone 0.30), preprocess 0.23, backbone 0.00 | PC vs prod | stage (full - stage ablation) | 50 sweep frames, 1 session, seed 808 | `score_e.json` E2 | OK (descriptive; stage ablations do not sum exactly) |
| Before FT vs original recipe -5.03 / -3.34 / -3.72 / +1.53; DSVT 77.20 vs FP16 77.22; FT cost DSVT 0.38 (76.82 vs 77.20) | PC unequalized vs original FP4 recipe | accuracy | full val | `results/csvs/final_results.json` | OK |
| Rule picks FT on 4/4, right on 3/4; DSVT rel. MSE 0.016 vs 0.582 | E4 validation-free rule | backbone output rel. MSE | 50 held-out training frames | `e4_select.json`, `score_e.json` E4 | OK (registered claim >=3/4 holds) |

## 2026-11-26 rewrite (best-baselines campaign)

The rewrite replaces the R1/E1 session numbers above with the X3 campaign; rows above that cite
`2026-11-24-reviewer-revision/score.json` R1 for frame latency are superseded by these. All campaign latencies in the
text are macros from `results/tables/x3_numbers.tex`, so they cannot drift from `score_x.json`.

| Claim | Impl. vs baseline | Scope | Set | Source | Status |
|---|---|---|---|---|---|
| PC beats prod on 4/4 (A2) | PC (FT) vs prod | frame | 100 sweep frames x 2 days x 3 sessions, three-level bootstrap | `2026-11-25-best-baselines/score_x.json` X3 | OK (4.8/5.0/1.7/16.2%) |
| PC beats best FP16 by 0.8-2.5% (X1) | PC vs fp16_best | frame | same | same | OK (all 4 CIs < 0, both days) |
| PC beats FP4 + TRT chains on DSVT (E1) | PC vs fp4_trt_chain | frame | same | same | OK (-0.45 [-0.61,-0.32] ms) |
| Best FP16 recovers most of the DSVT gain | fp16_best vs prod | frame | same | same | OK (-3.65 of -4.20 ms) |
| INT8 faster than PC on every config | int8_best vs PC | frame | same | same | OK (+0.6 to +5.8%, all CIs > 0) |
| Non-chain FP4 saves 0.04-0.21 ms; PP nuScenes CI includes zero | fp4_trt_chain vs fp16_best | frame | same | same | OK (sentence states the nuScenes exception) |
| Every T7a interval excludes zero; each day same sign | T7a cells | frame | same | same | OK (12/12) |
| INT8 PTQ fails on PP; FT INT8 within 0.36 of prod | int8_ptq / int8_best vs prod | accuracy | full val | `score_x.json` X1_X2, `final_results.json` | OK |
| PC FT 4 seeds mean +- sd; E4 rule 12/16 | PC (FT) | accuracy | full val | `score_x.json` X4 | OK |
| Repaired width model confirmed, both packers | model vs measured | kernel | 36 new shapes x 3 runs | `x6_check.txt` | OK |
| F9 kernel categories | 4 variants | GPU kernel time | torch profiler, 1 session, not clock-locked | `score_x.json` X7 | OK (disclosed as single-session) |


## 2026-12-07 headless reruns (A4) and IISWC additions

All latency claims of Sec. 5 now come from the A4 reruns with no remote desktop on the GPU (STATUS 2026-12-04 to
2026-12-06), scored by the original scorers through `experiments/phase_b/2026-12-03-iiswc/a4-headless/a4_score.py` into
`a4_results.json`. `scripts/render_final_results.py`, `render_teaser.py` and `render_kernel_design.py` read it, so the
`\xv` macros, T7a, F10 and the teaser cannot drift from it. Rows of the 2026-11-26 section citing `score_x.json` X3,
`score_y.json` Y1b/Y1c and the A2 CUTLASS totals are superseded by these.

| Claim | Impl. vs baseline | Scope | Set | Source | Status |
|---|---|---|---|---|---|
| PC beats prod on 4/4 | PC vs prod | frame | 100 sweep frames x 2 days x 3 sessions, three-level bootstrap | `a4_results.json` X3h | OK (4.7/5.0/1.7/15.5%, all CIs < 0, both days) |
| PC beats best FP16 (registered on DSVT) | PC vs fp16_best | frame | same | same | OK (DSVT -0.55 ms; also < 0 on the other three) |
| Best FP16 delivers half or more of PC's gain (53-88%) | fp16_best vs prod | frame | same | same | OK (0.30/0.25/0.31/3.22 of 0.34/0.47/0.51/3.77 ms) |
| INT8 faster than PC on every config | int8_best vs PC | frame | same | same | OK (+0.20 to +1.04 ms, all CIs > 0) |
| Non-chain FP4 saves at most 0.20 ms (SECOND) | fp4_trt_chain vs fp16_best | frame | same | same | OK (nuScenes CI includes zero) |
| Cold caches 1.8-15.2%, 1500 MHz 1.8-16.3%, frames 1.21-1.37x | PC vs prod | frame | 100 frames, 1 session each | `a4_results.json` G1, G2 | OK |
| Chain times F10; our INT8 1.10-1.42x our FP4; TRT INT8 0.40-0.53x our INT8 | 4 kernels | chain | 3 runs | `a4_results.json` Y1b | OK |
| PC faster than packed INT8 by 1.1-6.1%; TRT INT8 than packed INT8 by 1.5-11.0% | int8_packed vs PC, int8_best | frame | 3 sessions x 100 frames | `a4_results.json` Y1c | OK |
| CUTLASS FP4 conv 0.27/0.26/0.29/0.80 ms; +packing 0.49/0.51/0.59/1.77; beats ours 9/10 chains | CUTLASS vs PC, TRT INT8 | chain | same session as Y1b rerun | `a4_results.json` A2 | OK |
| Tuned INT8 twin 1.34-1.51x faster (0.51/0.71/0.60/2.57 ms); TRT INT8 still faster 4/4; CUTLASS FP8 0.45/0.73/0.56/2.64 ms | A6 | chain | 1 clock-locked run | `a6-int8/a6_results.json` | OK (P1-P3 hold) |
| Batch up to 16: TRT INT8 < PC in 16/16 cells; per-frame B16/B1 0.79-1.15 | A7 | chain | 16 stacked frames | `a7-batch/a7_results.json` | OK (P3 failed, stated) |
| FP16 encoder/head: prediction within 1.8% in 16/16; dominant stage unchanged; share fell in 12/16 by up to 4.8 pts; accuracy within 0.22; nuScenes head+NMS 13.2 -> 6.5 ms | A3 | frame, stages | 10 + 30 frames, full val | `a3-fp16/{a3_prediction,a3_results}.json` | OK (R3 failed, stated) |
| SECOND first sparse convs in FP16 recover 95% (78.33 vs 78.62), +0.07 ms, 0.13 ms below best FP16, 0.29 above INT8; PP KITTI upsampling mix +0.28 pts over INT8 seed 7331 for 0.31 ms | B2 | accuracy, frame | full val, 20 frames | `b2-mixed/b2_results.json` | OK (P2, P3 failed, stated) |
| PP KITTI INT8 4 seeds 77.03 +- 0.24 vs PC 76.60 +- 0.15 | int8_best vs PC | accuracy | full val | `accuracy-int8-full{,-seed7332,-seed7333,-seed7334}/` | OK |
| Remote desktop shortened frames by 1.3-6.9% when removed, no comparison changed | X3h vs X3 | frame | as above | `a4_results.json` X3h minus_x3_pct | OK |
| Packed FP4 tensor pipe 12-23%, DRAM <= 14%; CUTLASS 24-69%; TRT INT8 45-86% | A5 | conv kernels | Nsight Compute, one call per chain, headless | `a5-kernel/headless/a5_results.json` | OK (P1 holds) |
| Point budget: half the points saves 1.5 ms (1.46), oracle 1.5-2.5 ms, learners lose 0.3-1.4 ms; N2 repeat headroom 0.36 -> 0.07%, held-out per-frame choices gain at most 0.04% | B, N2, R4 | frame | PP KITTI controller traces, clean rerun | `phase_c/2026-12-07-{point-budget,precision-invariance}-clean/` (`b_results*.json`, `n2_results.json`, `r4_b0_clean.json`) | OK |
| Learned latency predictor cuts constant-predictor error 26-40% on PP KITTI, linear as good, DSVT both lose (drift); learned kernel regressor passes 1/3 criteria vs 3/3 analytical, crossover off up to 2.9x; predictive budget controller loses 0.9-1.3 ms net, at most 8% of headroom gross; features 1.1 ms | L1-L3 | frame, kernel | PP KITTI/SECOND/DSVT traces, GEMM sweeps, clean B traces | `phase_c/2026-12-07-learned/{l1,l2,l3}_results.json`, `features.json` | OK (L1a holds; L1b, L1c, L2, L3 fail, stated) |
| Review response: slowdowns as added latency; packed-output CUTLASS epilogue budget 0.11/0.20/0.13/0.75 ms, chains 2-13% of frame, free-epilogue gain <= 1.5-9.4%; AP_R40 INT8 62.83 +- 1.74 vs FP4 61.96 +- 0.40 (PP KITTI, 4 seeds); every X3h session keeps both signs | various | frame, chain, accuracy | headless data | `2026-12-03-iiswc/r1_bound.json`, `a4-headless/replication.json`, `results/tables/{final_results_accuracy,x3h_replication}.tex` | OK |

## 2026-12-08 open review items (X1-X4, experiments/phase_b/2026-12-07-open/)

| Claim in report | Item | Scope | Run | Source | Status |
|---|---|---|---|---|---|
| Direct stage timing names the same dominant stage in 16/16 cells; direct stages sum to 97-100% of the frame | X1 | stage | 30 frames, seed 7101, clock-locked | `open_results.json` X1, `xcheck/` | OK (XS1, XS2 hold) |
| Final comparison over three days, nine sessions; every claim keeps its sign on day C; smallest effect -0.02 to -0.07 ms (PP KITTI); same-code FP16 share 54-87% | X2 | frame | X3h days A-C | `2026-12-03-iiswc/a4-headless/{a4_results,replication}.json`, `results/tables/x3h_replication.tex` | OK (XR holds) |
| F13 from GPU-timed frontier: SECOND 3d-in mix +0.09 ms over PC, 0.14 below best FP16, 0.29 above INT8; PP KITTI upsampling +0.28 pts for 0.29 ms; 4/15 mixes slower than best FP16; INT8 dominates 3/4 | X3 | frame | 2 sessions x 100 frames, seeds 7201/7202 | `frontier_results.json`, `results/figures/precision_pareto.pdf` | OK (XF holds: P3 fails, P4 holds) |
| CUTLASS sm_120 conv with ported NVFP4-output epilogue: gate passed 56/56 layers (D rel L2 <= 2.1e-4, codes/scales equal); chains 0.45/0.36/0.53/1.10 ms, 1.4-2.5x faster than ours; added epilogue 0.19/0.10/0.24/0.30 ms vs budget 0.11/0.20/0.13/0.75; beats TRT INT8 on SECOND, DSVT only; frame estimate within 0.03 ms of INT8 on PP, 0.29/0.60 ms ahead on SECOND/DSVT (not timed end to end) | X4 | chain | 1 clock-locked run, 100 timed calls | `cutlass-port/x4_results.json`, `open_results.json` X4 | OK (XC1 fails 2/4, stated; bound right 4/4) |
