# Claims Ledger

Every number in `report.tex` maps to a committed artifact. Rows for the existing draft are added section by section
during W3 (the draft already carries a source comment beside each number). W1 rows below, 2026-11-17.

| Claim | Value | Source |
|---|---|---|
| Fixed CPU@0.5 mean latency, controller_test, FP16/BF16/FP8/INT8/FP4 | 6.866 / 6.999 / 6.694 / 6.490 / 12.083 ms | `results/tables/autotuner_effectiveness_table.tex` (from `experiments/phase_c/2026-11-17-controller-evaluation/results.csv`) |
| Hindsight per-frame headroom vs fixed | 0.006-0.089 ms (T3 reference row) | same |
| Rule-based vs fixed | +0.002 ms, never moves | same |
| Plain-table TQL vs fixed, with overhead | +0.097 +- 0.004 ms; overhead 0.042 ms/frame | `results/tables/qlearning_robustness_table.tex`, T3 |
| Kernel TQL vs fixed, with overhead | +0.361 +- 0.034 ms; overhead 0.296 ms/frame | same |
| Frame time alone vs fixed (table / kernel) | +0.055 / +0.064 ms | T4 |
| Learner mAP change vs fixed (table / kernel) | +1.10 to +2.11 / +1.26 to +4.25 points | T3 (`accuracy.csv`) |
| OpenPCDet default (GPU@0.1) vs fixed | +0.280 to +0.390 ms; mAP +3.03 to +26.19 points (INT8 is +26.19) | T3 (`openpcdet-default/accuracy.csv`) |
| Safety / accuracy / deadline violations | 0 / 0 of 25 per learner / 0 | T4 |
| Kernel validation latency spread over sigma x k x epsilon | 0.075 ms over 27 settings | T4 (`sensitivity.csv`) |
| Updates until Q estimates stabilize (tol 0.5) | kernel 3,190 +- 1,696; table 11,745 +- 135 (5/5 seeds each) | T4 (`convergence_seeds.csv`) |
| FP4 vs matched FP16* GPU energy per frame | x1.30 (PP nuScenes) to x1.57 (SECOND) | `experiments/phase_b/2026-11-17-energy/summary.csv` |
| FP4 vs matched FP16* GPU+CPU energy per frame | x1.25 to x1.50, 95% CIs within +-0.02 | same |
| FP4 vs matched FP16* latency | x1.09 to x1.24 | same |
| GPU mean power, FP16* -> FP4 | PP KITTI 37.8 -> 49.2 W; SECOND 43.3 -> 54.8; PP nuScenes 27.5 -> 33.0; DSVT 54.9 -> 70.9 | same |
| FP4 vs production FP16 GPU+CPU energy | x1.53 (PP nuScenes) to x3.97 (SECOND) | same |

## Sections 3-4 (W3 batch a)

| Claim | Value | Source |
|---|---|---|
| Platform and versions | RTX 5080, driver 580.178.04, Ryzen 7 9800X3D, CUDA 12.8.1, PyTorch 2.7.1, TensorRT 10.9, CUTLASS 3.9.2, OpenPCDet 233f849, nuscenes-devkit 1.1.11 | prior draft Methodology; STATUS.md Open Issues |
| FP16 baselines within 0.18 points of published | +0.01, -0.02, +0.04/+0.04, -0.18 | `results/tables/fp16_baseline_reproduction.tex` |
| DSVT trained 80 epochs | epoch 80 | STATUS.md Open Issues |
| Measurement protocol | 200 frames, 10 warmups, 100 repeats, median and p95, one pinned core, TF32 off | prior draft; `scripts/run_phase_b.py` |
| Energy window | 200 samples at 10 ms, idle window at run start subtracted | `src/metrics/energy.py` |
| Nsight Compute rule | 2025.1.1, first of 100 passes, both below 60% latency-bound, else higher unit | `scripts/render_hpc_counters.py`; T5 caption |
| BF16/FP8/INT8 end to end vs FP16* | 0.89-1.09 (at most 11%) | `experiments/phase_b/2026-11-15-speedup-evidence/output.txt` |
| Largest backbone speedup | 1.31x (PP nuScenes INT8) | same, line 4 |
| FP4 end to end / backbone vs FP16* | 0.81-0.92 / 0.63-0.82, CIs below 1 | same; prior draft table |
| PP KITTI FP4 vs production FP16 | 12.16 vs 7.20 ms | prior draft; `results/csvs/phase_b_pointpillars_kitti_characterization.csv` |
| E1 gap within 1.02% | max abs gap 1.02% (DSVT production) | `results/tables/master_observations_table.tex` |
| E2 dominant stages | backbone x3, head_nms PP nuScenes | same |
| E3 NMS range and share | 4.2%, 13.7%, 9.4%, 4.0% with re-registered INT8 (original INT8: 22.2%, 80.6%); PP KITTI/SECOND/DSVT shares -1.00, -1.20, -0.38 pp | same; `results/tables/master_observations_table.tex` |
| PP nuScenes INT8 outlier cause | fewer boxes for NMS | `results/figures/captions.yaml` (amdahl_predicted_vs_measured) |
| FP4 accuracy loss vs FP16* | 0.85, 5.77, 1.58 points; 5.46 mAP | `results/csvs/phase_a_lowered_operand_first_accuracy.csv` |
| PP INT8 collapse | -32.05 KITTI, -41.64 nuScenes mAP | STATUS.md W1 findings |

## Sections 5-7 (W3 batch b)

| Claim | Value | Source |
|---|---|---|
| PP KITTI FP4 vs FP16* kernels / kernel time | 199 vs 180; 7.46 vs 5.80 ms | `results/tables/hpc_counter_summary.tex` |
| FP4 GEMMs faster than FP16* GEMMs; packer share of FP4 kernel time | 2.7-3.4x; 30-37% | `experiments/phase_b/2026-11-15-speedup-evidence/output.txt` |
| Distinct shapes, M range | 8-14 per config on frame 0 (log-shapes-*.txt); M 3,360-140,800 over 5 frames (shapes-*.json) | `experiments/phase_b/2026-11-16-fp4-breakeven/` |
| Packer floor and efficiency | 4.56 B/element; 1.34-1.39x bound at 779 GB/s; perfect packer 0.54-0.61x | same |
| Largest-M speedups | 0.28-0.80x for N<=512 (corrected in W4 from 0.77; N=512 K=256 is 0.80x); 1.16x N=1024; 1.52x N=2048 | same |
| Held-out confirmation | 36 shapes; sign 30/30; median error 16%; break-even N 436-859 vs 365-698; spread <=0.06x | `experiments/phase_b/2026-11-16-fp4-breakeven/confirmation.txt` |
| LiDAR calls | N 16-256; 0.41-0.46x; packing 85-88%; FP4 wins 0-5% of calls | same dir, summary.txt |
| Explained slowdown | 72 / 89 / 62 / 97% | same dir, pipeline_link.txt |
| Calibration | placement never changes accuracy; CPU faster by 0.8-1.7%; FP4 best saves 0.39% [0.19, 0.61] at -15.2 mAP; switch 0.85 us | `experiments/phase_c/2026-11-15-calibration/summary.txt` |
| Threshold 0.3 vs 0.5 mAP in calibration, FP16 | 66.09 vs 62.35 | same |
| Rule triggers and NMS share max | head_nms bottleneck; NMS share > 35%; max 9.6% | `src/autotuner/rule_based.py`; STATUS.md Open Issues |
| T3/T4 numbers | see W1 rows | `results/tables/autotuner_effectiveness_table.tex`, `qlearning_robustness_table.tex` |
| Kernel overhead mean | 0.296 ms/frame | T3 |
| FP4 diagnosis | hold-vs-hold sd 3.9 units; 52% at best setting with noise-free latencies | `experiments/phase_c/2026-11-17-fp4-controller-diagnosis/README.md` |
| Energy CIs | within +-0.02 (FP16*), +-0.06 (production) | `experiments/phase_b/2026-11-17-energy/summary.csv` |

## Abstract, Sections 1, 2, 8 (W3 batch c)

| Claim | Value | Source |
|---|---|---|
| KITTI sensor at 10 Hz, ~100 ms per frame | 10 Hz | KITTI paper [kitti] |
| LiDAR-PTQ ~3x on Jetson AGX Orin | abstract "3x"; 26.01 -> 8.82 | arXiv:2401.15865 (2026-11-17 recheck) |
| Point4bit W4A4 within ~1.6 mAP (CP-Voxel, VoxelNeXt), no acceleration realized | -1.48, -1.56; Sec. 7 | Point4bit NeurIPS 2025 PDF |
| Fuengfusin et al. findings | Orin, RTX 4070Ti; FP16 layers slow INT8 engine; 3 of 23 layers | arXiv:2601.12638 |
| MR-GPTQ/QuTLASS speedups | up to 3.6x B200, 6x RTX 5090 layer-wise vs FP16 | arXiv:2509.23202 abstract |
| Fishman et al. | GB200 single-layer training; 3.3-3.6x over BF16 at largest; fixed costs at small widths | arXiv:2605.06067 Sec. 5.4 |
| Neither learner recovers the headroom | table +0.062-0.116, kernel +0.350-0.376 ms vs fixed | T3 |
| GEMM-only speedup on real shapes | 2.97-3.97x | prior draft Limitations; `experiments/phase_b/2026-11-16-fp4-breakeven/summary.txt` |

## 2026-11-21 revision (F1-F3, Phase B F3 rerun, R0 numbers, transfer, co-tenancy, F3 energy)

| Claim | Value | Source |
|---|---|---|
| Fused GEMM (79b) vs FP16*, idle-GPU rerun | lost or tied 49/118; K=32 0.43-0.55x; N=K=192 0.72-0.87x; median error 1.83x; call-weighted 2.37-3.15x (unfused 0.43-0.48x) | `experiments/phase_b/2026-11-19-clean-rerun/fp4-extensions/check.txt` |
| DSVT Q+K grouping; FFN block LN-fed | 0.36-0.47 -> 0.55-0.64x; 0.84-0.95x | same; `clean-rerun/fp4-block/summary.txt` |
| F1 gather-pack: FP4 backbone vs FP16*; kernel vs replaced work (PP KITTI) | 0.70-0.83x; 4.14 vs 1.84 + 2.05 ms | `experiments/phase_b/2026-11-19-fused-e2e/README.md` |
| F2: kernel speedup; FP4 backbone vs FP16* | 1.88-2.31x; -0.84 to -4.54 ms, 1.13-1.25x | `2026-11-19-fused-e2e-f2/README.md` |
| F3: fused glue speeds FP16*; FP4 vs fused FP16* (50 frames); PP nuScenes CI | 30-48%; 1.12-1.23x; -0.33 [-0.79, +0.14] ms | `2026-11-20-fused-e2e-f3/README.md` |
| F3 vs original-glue FP16* (Discussion) | 1.76-2.14x ("about 1.8 to 2.1") | same |
| Phase B F3 rerun: backbone speedup; frame FP16* -> FP4; Amdahl gaps; bottlenecks | 1.15/1.18/1.09/1.22x; 8.66->8.32, 11.81->10.63, 34.41->34.48, 36.12->30.90 ms; 0.84/-0.09/0.85/0.12%; preprocess (38-40%)/backbone/head_nms/backbone, same for both | `experiments/phase_b/2026-11-21-f3-rerun/*/summary/summary.txt` |
| FP4 data prep vs FP4 GEMM per backbone pass | 1.02/2.20/1.22/6.19 vs 0.70/0.84/2.37/3.86 ms | `2026-11-20-fused-e2e-f3/kernel_profile.txt` |
| Fused FP4 vs production FP16 frames (fixed CPU@0.5) | 7.68/9.82/30.75/29.63 vs 6.87/8.79/27.60/22.37 ms | `phase_c/2026-11-21-f3-controller-evaluation`, `2026-11-21-f3-transfer/zero_shot`, `2026-11-17-controller-evaluation`, `2026-11-19-transfer` |
| R1 with F3 FP4 traces | fixed 7.68 (was 12.08) ms; rule +0.03%, table +1.19%, kernel +4.92%; headroom 0.20%; 0 violations | `phase_c/2026-11-21-f3-controller-evaluation/README.md` |
| Transfer zero-shot (T, R2) | 0/120 violations; fixed/rule within 0.74% (0.87% F3 FP4); table Q +1.24-1.32% on 3/6; threshold 0.5 costs 25.0-28.2 mAP on nuScenes | `phase_c/2026-11-19-transfer/README.md`, `2026-11-21-f3-transfer/README.md` |
| Target-calibrated (R3) | nuScenes 36.08 vs 17.60 (FP16), 27.50 vs 13.94 (FP4); SECOND +2.95/+5.41; DSVT +0.18/+0.98; 0/120 violations | `2026-11-21-f3-transfer/scorecard.txt` |
| Target-tuned (R4) | table Q within 0.65%; kernel Q 1.04% DSVT, 2.53% SECOND (untuned 0.64/2.18%) | same |
| Shared GPU (C2, R5) | frames 5.2x/3.8x; headroom 0.53/0.06%, F3 FP4 0.29%; 0 misses; worst p95 46.0 ms | `phase_c/2026-11-19-cotenant/README.md`, `2026-11-21-f3-cotenant/README.md` |
| F3 energy FP4/FP16* | 0.88/0.81/0.95/0.82x, CIs within +-0.02; GPU W 29.5->26.7 (PP KITTI), 45.1->41.2 (DSVT) | `experiments/phase_b/2026-11-21-f3-rerun/energy.txt` |
| Clock pilot and pipeline (idle-GPU rerun) | swap cost <= 6.6%; optima 1600 (FP16*, FP4), 2000 (production, 1600 within 8%); savings 18.6/20.7/17.8%; latency 1.10-1.33x, <= 16.4 ms; FP4/FP16* 1.37-1.45x | `experiments/phase_b/2026-11-19-clean-rerun/{clock-pilot,clock-pipeline-clean}/summary.txt` |

## 2026-11-22 revision (W2: INT8 diagnosis and fix, gap to production)

| Claim | Value | Source |
|---|---|---|
| FP16 block swap recovers INT8 loss (block 1 / block 0 / all) | KITTI 57% / -2% / 100%; nuScenes 35% / 4% / 76% | `experiments/phase_a_setup/2026-11-21-pp-int8-block-diagnostic/README.md` |
| Tuned INT8 full validation | KITTI Car AP_R11 76.24 (FP16 77.33, was 45.27); nuScenes mAP 40.89, NDS 55.95 (44.67 / 58.27); block 1 alpha 5.6; 97% of KITTI loss recovered | `2026-11-21-pp-int8-scale-search/README.md` (W3b-ext) |
| Backbone wall production FP16 vs fused FP4 | 1.65/2.60, 5.21/6.43, 1.12/2.46, 20.18/24.66 ms; FP4 operand prep 0.99/2.03/1.22/5.96 ms | `experiments/phase_b/2026-11-21-production-gap/README.md` |
| Quantize-once sparse packer | byte-identical; SECOND backbone -0.125 [-0.154, -0.091] ms | `experiments/phase_b/2026-11-21-w4b/README.md` (fixed build) |
| FP4 linears in production DSVT | Car AP_R11 77.16 vs 77.22; frame 27.33 -> 29.13 ms (+1.79); linears 0.82 ms FP16 vs 0.62 FP4 GEMM + 1.66 overhead; bound 0.19 ms; cuDNN conv 4.81 ms | `experiments/phase_b/2026-11-22-dsvt-production-fp4/README.md` |

## 2026-11-22 R6 (tuned PP INT8 re-measured)

| Claim | Value | Source |
|---|---|---|
| Tuned INT8 backbone speedup over same-day FP16* | KITTI 1.07x (Nov 1.07x); nuScenes 1.28x (Nov 1.31x) | `experiments/phase_b/2026-11-22-pp-int8-rerun/*/summary.json` |
| Tuned INT8 NMS isolated vs November | KITTI 0.85 vs 0.69 ms; nuScenes 3.47 vs 1.15 ms | same |
| nuScenes INT8 dominant stage | head + NMS (as FP16*); November preprocess | same |
| INT8 end-to-end vs FP16* range (comment, §4) | 0.89-1.02 | same + DSVT `summary.json` |
| Controller with tuned-INT8 traces | fixed INT8 6.76 ms (was 6.49); 0 violations; ranking unchanged | `experiments/phase_c/2026-11-22-int8-controller-evaluation/README.md` |

## Section 5.8 and control bound (2026-11-23)

| Claim | Value | Source |
|---|---|---|
| Stack has no FP4 conv for sm_120 | TensorRT 10.9 FP4 conv -> FP16 tactics; CUTLASS 3.9.2 conv sm90/sm100 only | STATUS 2026-11-22 (A0) |
| A1: implicit FP4 conv vs cuDNN FP16 NHWC | 20/20 shapes, 1.31-2.24x | `experiments/phase_b/2026-11-22-implicit-conv/bench.json` |
| Correctness gate | bytes identical to pinned packer; >= 99.99% within 1 BF16 ulp | `check.json`, `e2e-check-equalized/` (same dir) |
| A2 frame ms, implicit FP4 vs production FP16 | 6.67/6.95, 8.59/9.14, 31.96/31.96, 22.94/27.30; CIs [-0.30,-0.26], [-0.58,-0.52], [-0.09,+0.10], [-4.45,-4.28] | `measure/summary.json` (same dir) |
| A3 dominant stage unchanged | 4/4 | `README.md` (same dir) |
| Accuracy, unequalized / equalized | PP KITTI 71.35/71.35; SECOND 69.51/69.26; DSVT 77.20/76.79; nuScenes 35.53/38.35 mAP, 54.31 NDS | `accuracy-unequalized/`, `accuracy/` (same dir) |
| Pinned FP4 reference / production DSVT | 76.38, 72.85, 75.67, 39.24 mAP; production DSVT 77.22 | same README; `results/tables/fp16_baseline_reproduction.tex` |
| Zeroed nonzero activations, channel blocks vs pinned | 2-3.6x (6.5-27.5% vs 3-7.6%) | STATUS 2026-11-22 (`diag_recipe.py`) |
| B1 selective tier | vs FP16* -0.025 to -0.19 ms; vs FP4 +0.39 to +5.18 ms; falsified | `experiments/phase_b/2026-11-22-selective-fp4/README.md` |
| C1 hindsight headroom | 0.02-1.33% over 11 cells, below NMS share; DSVT FP4 1.33% [0.88, 1.67], NMS 1.5% | `experiments/phase_c/2026-11-22-headroom-bound/bound.txt` |
| A5 bias correction accuracy | PP KITTI 75.60; SECOND 72.88; DSVT 75.45; nuScenes 33.30 mAP | `experiments/phase_b/2026-11-22-implicit-conv/accuracy-biascorr/` |
| A7 distillation QAT accuracy (Sec. 5.8, abstract) | PP KITTI 76.51; SECOND 72.86; DSVT 76.82; nuScenes 43.38 mAP / 57.29 NDS; <=14 min/config; 250 KITTI / 1000 nuScenes training frames | `experiments/phase_b/2026-11-22-implicit-conv/accuracy-qat/`, `qat/*/summary.json` |
| Implicit FP4 / production FP16 energy | 0.88 [0.87,0.90], 1.00 [0.97,1.03], 0.98 [0.95,1.02], 0.72 [0.71,0.74] | `experiments/phase_b/2026-11-22-implicit-conv/energy/summary.json` |
