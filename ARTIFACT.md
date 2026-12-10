# Artifact index for `report/report.tex`

Everything the report's numbers come from, by claim. Every experiment ran in Docker (`bmq:sparse-int8` on the GPU,
`bmq:latest` on the CPU; see `README.md` and `Dockerfile`). Registrations (claims fixed before measuring) are dated
entries in the `STATUS.md` Decisions Log. Datasets and the pretrained detector checkpoints are not in the repository.

## Kernels and model code

| What | Where |
|---|---|
| Packed NVFP4 implicit-GEMM convolution (sm_120a, 128x64 tiles, `-DBMQ_STAGES`, default 3) | `src/pipeline/native/nvfp4_implicit.{cu,cpp}`, Python side `src/pipeline/implicit_conv.py` |
| Original packer + CUTLASS FP4 GEMM, fused gather/epilogue paths | `src/pipeline/native/nvfp4*.{cu,cpp}`, `src/pipeline/fast_lowering.py`, `src/pipeline/fused_lowering.py` |
| FP16-input packer (P16 test) | `src/pipeline/native/nvfp4_pack16.{cu,cpp}` |
| TensorRT FP16 chains inside the FP4 path (E1) | `src/pipeline/trt_chain.py` |
| Equalization, bias correction, fine-tuning | `src/pipeline/implicit_equalize.py`, `src/pipeline/implicit_biascorr.py`, `experiments/phase_b/2026-11-22-implicit-conv/qat.py` |

## Inputs

| What | Where |
|---|---|
| The 20 distinct 3x3 convolution shapes and per-config calls | `experiments/phase_b/2026-11-22-implicit-conv/shapes.json` |
| KITTI frame IDs per role (sweep, calibration, controller, validation) | `experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json` |
| nuScenes frame tokens per role | `experiments/phase_a_setup/2026-10-04-nuscenes-prepared/data_manifest.json` |
| Fine-tuned packed-FP4 weights (fine-tuning output, 17 MB each) | `experiments/phase_b/2026-11-22-implicit-conv/qat/<config>/chain.pt` + `summary.json` |

SHA-256 of the fine-tuned weights:

```
1d89bbb7c1a99b23c184044dd3777c3b84066f9189073e6cecd189c8c340a2e1  qat/pointpillars_kitti/chain.pt
54ef850b477a500da03b587bdeb0a7e56e71c98ff67f0c4e497142cf476da460  qat/second_kitti/chain.pt
7993d2612ed8fc0ac3fa971391e04b4cb68b2050808fe00f7b4d602f4d485983  qat/pointpillars_nuscenes/chain.pt
7deea7eebb2f1eadc26a3f88bab46d9e3301f4f3f9610214a4eea07dd7e24004  qat/dsvt_kitti/chain.pt
```

## Results by report section

| Report | Data and scoring code |
|---|---|
| Opening figure (F11, teaser): frame latency relative to production FP16 | `experiments/phase_b/2026-12-03-iiswc/a4-headless/a4_results.json` (X3h), `scripts/render_teaser.py` |
| Sec. 5 latency (T7a, macros), G1/G2, F10 chain times, Y1c, CUTLASS comparison: headless reruns | `experiments/phase_b/2026-12-03-iiswc/a4-headless/` (`run_a4.sh`, `run_a4.log`, `x3h-day{A,B}-s{1,2,3}/`, `y1b-run*/`, `y1c-s*/`, `a2/`, `g1-cold/`, `g2-1500mhz/`), scored by `a4_score.py` -> `a4_results.json`; contaminated sessions kept as `x3h-dayB-rustdesk*` |
| IISWC additions: FP16 encoder/head (A3), INT8 tuning and CUTLASS FP8 (A6), batch sweep (A7), per-group precision (B2), kernel profiles (A5) | `experiments/phase_b/2026-12-03-iiswc/{a3-fp16,a6-int8,a7-batch,b2-mixed,a5-kernel}/`, each with its scorer and `*_results.json`; `run_rest.sh`; F12/F13 by `scripts/render_{roofline,pareto}.py` |
| Part II follow-ups (accuracy reward, point budget, precision invariance), review of related work | `experiments/phase_c/2026-12-03-{accuracy-reward,point-budget,precision-invariance,lit-review}/` |
| Sec. 3.1 unfused FP4, Fig. 1-2, Table 3 | `results/csvs/`, `scripts/render_*`, Phase B sweeps under `experiments/phase_b/` |
| Sec. 3.3 width crossover, Fig. 3 (model fits, held-out check) | `experiments/phase_b/2026-11-16-fp4-breakeven/{prediction.json,confirmation.txt}`, `scripts/fp4_breakeven_model.py` |
| Sec. 3.4 fused FP4 | `experiments/phase_b/2026-11-19-*`, `2026-11-20-fused-e2e-f3/`, `2026-11-21-f3-rerun/`, `2026-11-21-production-gap/` |
| Sec. 4 accuracy of the packed layout and fixes | `experiments/phase_b/2026-11-22-implicit-conv/{accuracy-unequalized,accuracy,accuracy-biascorr,accuracy-qat,select_recipe.json}/` |
| Sec. 5.1 sessions (Table 5a), attribution, kernel ablation, DRAM traffic | `experiments/phase_b/2026-11-24-reviewer-revision/{session1-3,attribution,kernels,traffic}/`, scored by `score.py` (two-level bootstrap: `two_level`) into `score.json` |
| Sec. 5.1 TensorRT chains in the FP4 path (E1), stage breakdown (E2), kernel profile | `experiments/phase_b/2026-11-24-reviewer-revision/{e1-session1-3,e2,e1b}/`, `score_e.py` -> `score_e.json` |
| Sec. 5.2 model tests (P16, M2) | `experiments/phase_b/2026-11-24-reviewer-revision/{p16,m2}.py`, `*_prediction.json`, `*-run{1,2,3}.json`, `*_check.txt` |
| Sec. 5.3 accuracy (Table 5b), weight-set rule (E4) | `results/csvs/final_results.json`, `scripts/render_final_results.py`, `experiments/phase_b/2026-11-24-reviewer-revision/e4_select.json` |
| Sec. 5.4 energy | `experiments/phase_b/2026-11-22-implicit-conv/energy-qat/summary.json` |
| Sec. 5.5 control (Table 6) and its robustness (not in the report) | `results/tables/autotuner_effectiveness_table.tex`, `results/tables/qlearning_robustness_table.tex`, `results/figures/qlearning_robustness_summary.pdf`, `experiments/phase_c/` |
| T7b, X1/X2/X2b/X4 accuracy (T7a and latency macros now from X3h above; X3 kept as the first campaign), F9 kernel categories (X7), X6 width-model confirmation | `experiments/phase_b/2026-11-25-best-baselines/` (`run_x.sh`, `run_x.log`, `x3-day{A,B}-s{1,2,3}/`, `x7/`, `x6*`), scored by `score_x.py` -> `score_x.json`; `scripts/render_final_results.py` -> `results/tables/{final_results_table,final_results_accuracy,x3_numbers}.tex`; `scripts/render_kernel_categories.py` -> `results/figures/kernel_categories.pdf` |
| Controller tables T3/F4 (artifact only since the 2026-11-25 rewrite) | `results/tables/autotuner_effectiveness_table.tex`, `results/figures/qlearning_robustness_summary.pdf` |
| Part II learned prediction (L1 latency, L2 kernel speedup vs width model, L3 prediction-driven point budget) | `experiments/phase_c/2026-12-07-learned/` (`features.py`, `knn.py`, `l1_latency.py`, `l2_kernel.py`, `l3_control.py` -> `*_results.json`) |
| Open review items: stage cross-check (X1), day C (X2), GPU-timed frontier (X3, F13), CUTLASS packed-output port (X4) | `experiments/phase_b/2026-12-07-open/` (`run_open.sh`, `score_open.py` -> `open_results.json`, `frontier_results.json`; `cutlass-port/make_port.py` -> `sm120_fp4out_fprop.py`, `x4_chain.py` -> `x4_results.json`, image `bmq:cutlass49`) |
| Break-even generality: half-bandwidth and clock tests, INT8/FP8 break-even, 43-detector width census (Sec. 5) | `experiments/phase_b/2026-12-09-breakeven-generality/` (`analysis.txt`, `cal-*.json`, `check-*.txt`, `width_census.json`) |
| Same-code FP16 comparison, energy of packed FP4 (Y8), other-GPU predictions (Y4) | `experiments/phase_b/2026-12-02-controlled/` (`score_y.json`, `y4_prediction.json`) |
| Hindsight-oracle bound (1.33%) | `experiments/phase_c/2026-11-22-headroom-bound/{bound.py,bound.txt}` |

Each paragraph of `report/report.tex` that states a number is followed by a `% Sources:` comment naming its files.
