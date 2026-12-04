# BMQ — Figure and Table Catalog

Committed items only. Do not add more without revisiting this file.
Rule: a **figure** exists only when the *shape* of data matters
(relationship, distribution, composition, trend) — everything else
is a **table** row. Save figures as `.pdf` + `.png`, caption in
`results/figures/captions.yaml`, axes labeled with units.

**Abbreviation used below:** TQL = Tabular Q-Learning, the
reinforcement learning autotuner (kernel-weighted/instance-based,
no neural network — see `METHODOLOGY.md` for the full RL
formulation: state, action, reward, and why "tabular" ≠ "not RL").

**2026-09-23 learning clarification:** conventional discrete-table Q-learning
is the `ema_tabular` baseline (now with a matched TD target, not reward-only EMA).
Kernel TQL is nonparametric Q-value approximation, not a literal discrete table.
Use the corrected transition-aware reference and frozen zero-shot definition
in METHODOLOGY.md for T3/T4 and F4/F5. The gamma=0 diagnostic fits the existing
sensitivity evaluation; no new figure/table is added.

**Note on the Phase 0 pilot:** `pilot_stage_share.pdf` (PointPillars/
KITTI, FP16 vs. INT8 only, ~50-100 frames) is proposal-only and
informal. It is **not** F1 — F1 is the full 4-config, 5-native-tier version.
Don't conflate the two.

**2026-09-29:** Config 2a is now SECOND/KITTI, replacing CenterPoint/KITTI.
The figure/table catalog and four-config panel count are unchanged.

**2026-10-07 approved scope:** F1/F2/T3/T5/T6 use five native tiers: FP16, BF16, FP8, INT8, FP4. FP4 remains the four-bit endpoint, and E1/E2 thresholds are unchanged. The four panels and existing figure/table catalog remain intact; no new item is added.

**2026-11-08 T5 rendering:** T5 adds the matched FP16 baselines (FP16*) beside each family under D1, and reports profiled kernel time only as context (never latency). Roofline bound is left for interpretation, with no automatic claim. No item is added.

**2026-11-17 report revision (Sameer: "I agree with all 4"):** F3, F5 and the replay T6 are dropped with replay
and the cross-config transfer test (STATUS.md Decisions Log, 2026-11-17). F4 loses panel (d), since memory size was
never varied. T3 covers PointPillars/KITTI only and drops the TensorRT-default column, which was never run. F1 now
evidences that the bottleneck does not migrate. A new T6 compares related work in one small table, reusing the
proposal's literature-gap table; it summarizes literature and adds no experiment. Energy stays in prose at the
FP16/FP4 endpoints, as below.

**2026-11-24 reader-revision items (Sameer: "1. Yes, add that"):** two items are added for the restructured report.
F1 is re-rendered without its fused group (`--f1-sweep-only`; the fused comparison is in T2's fused rows, F2 and T7),
at a smaller canvas so labels print larger, with hatch patterns per stage; F4's binned-TQL curve is dashed. Data
unchanged.
F8 is a TikZ figure drawn in `report/report.tex` (no data): (a) original FP4 dataflow vs (b) packed-convolution
dataflow, marking where full-precision activations are written and where conversion remains, and (c) the 16-value
scale group along the kernel window of one channel vs across 16 channels of one pixel. T7 is the definitive results
table (production FP16 vs packed-convolution FP4 per configuration: frame latency, change, energy ratio with 95% CI,
accuracy before/after fine-tuning vs FP16, each column labelled with its frame set). No packing-cost figure is added
(F7 and the text carry it). T3, T4, F4 and T5 stay in the body (no appendix is accepted for now).

**2026-11-24 second-review revision (Sameer: "Do ALL your recommendations and decisions and run it"):** T4 and F4
(controller robustness) leave the report to make room for the model tests and the TensorRT-in-path result; both stay
rendered in `results/` and are listed in `ARTIFACT.md`, and the report text keeps their key numbers in one sentence.
T7 panel (a) gains a column for TensorRT FP16 chains inside the FP4 path (E1). No other item changes.

**2026-11-22 fused cells and re-registered INT8 (Sameer: "Yes, add fused cells"; "Yes, register and rerun"):** F1 gains a last group per panel, FP16* and FP4 both on the fused code (F3 rerun, 2026-11-21); F2's matched panel gains the fused FP4 points (black edge); T2 gains one "(fused)" row per configuration. PointPillars INT8 uses the re-registered tuned calibration, re-measured with its matched FP16 (R6, 2026-11-22); its production-FP16 view is omitted (different day) and H3's NMS range uses its re-measured NMS latency. No item is added.

**2026-11-05 matched-baseline rendering:** under decision D1 and the A5 latency rule, F1 also shows each separately measured matched FP16 (FP16*) beside its backend family, and F2 has a matched panel and a production panel. No figure or table is added.

**2026-12-02 Y campaign (Sameer: "Do all these and run it and show me", approving the proposed Figure 1):** F10 is
added and placed as the report's first figure; F9 is re-rendered from the mean of the 3 clock-locked Y2 sessions
instead of the single X7 session. No other item changes.

**2026-11-25 top-venue revision (Sameer approved `PLAN_TOP_PAPER.md`: "Do ALL of it"; autotuner "Yeah sure, if
needed"):** F9 is added: stacked GPU kernel time per frame by kernel category (convolutions by library, packed FP4
convolution, copy/reformat, elementwise, other) for production FP16, best FP16, best INT8 and packed FP4, one panel per
configuration (X7). T7 becomes the campaign table: (a) frame latency of all six implementations from the same X3
sessions (2 days x 3 sessions), packed FP4 change vs production FP16, best FP16 and best INT8 with three-level CIs, and
energy; (b) accuracy for production and best FP16, INT8 post-training and fine-tuned, the original FP4 recipe, and
packed FP4 unequalized / equalized / fine-tuned (mean +- sd over 4 seeds). If the page limit requires it, T3 leaves the
body for the artifact and the autotuner is condensed to one paragraph with its key numbers.

## Figures (6 committed)

| ID | File | Shows | Evidence for |
|---|---|---|---|
| F1 | `stage_share_by_precision.pdf` | Stacked bar: each stage's % time-share, one panel per config (4 panels), one bar per precision tier within each | Central figure — the bottleneck does not migrate (dominant stage unchanged), backs E2/E3, all configs |
| F2 | `amdahl_predicted_vs_measured.pdf` | Line/scatter: Amdahl-predicted vs. measured end-to-end speedup, across precision tiers, all 4 configs overlaid (color=config) | **E1 — most important figure in the paper** |
| F4 | `qlearning_robustness_summary.pdf` | Multi-panel: (a) convergence curve with std-dev band across 5 seeds, (b) hyperparameter sensitivity heatmap (sigma × k), PointPillars/KITTI. Panel (c), safety count over time, dropped 2026-11-17: every count is 0 and per-frame counts were not stored; the count is in T4 | §6 — the robustness evidence, covering points 1/3/4/7 |
| F7 | `fp4_breakeven_by_width.pdf` | Log-log scatter: FP4 (pack+GEMM) speedup over FP16* vs. GEMM output width N; every LiDAR backbone GEMM shape (color=config), held-out shapes, pre-declared roofline model lines | **Headline (added 2026-11-16, Sameer: "Make idea 1 the headline")** — FP4 break-even is set by layer width; LiDAR layers sit below it |
| F8 | TikZ in `report/report.tex` | (a) original FP4 dataflow, (b) packed-convolution dataflow, (c) 16-value scale groups in the two layouts | What the packed NVFP4 convolution changes (added 2026-11-24) |
| F9 | `kernel_categories.pdf` | Stacked horizontal bars: GPU kernel time per frame by kernel category, production FP16 / best FP16 / best INT8 / packed FP4, one panel per config | Detector level: where the time differs between implementations is data movement around the convolutions (added 2026-11-25, X7) |
| F10 | `kernel_design.pdf` | Grouped horizontal bars: backbone_2d chain time with TensorRT FP16, TensorRT INT8, our packed INT8 and our packed FP4, relative to TensorRT FP16, one group per config; placed first in the report (Figure 1) | Kernel design, not bit width, decides INT8 vs FP4 (added 2026-12-02, Y1b) |

## Tables (7 committed)

| ID | File | Content |
|---|---|---|
| T1 | `fp16_baseline_reproduction.tex` | Published vs. measured accuracy (dataset-native metric), all 4 configs, delta |
| T2 | `master_observations_table.tex` | E1 (Amdahl gap %), E2 (bottleneck identity FP16 vs. FP4), E3 (NMS share growth), E4 (cross-config consistency) — one row per config per observation, threshold, measured value, confirmed? |
| T3 | `autotuner_effectiveness_table.tex` | PointPillars/KITTI only: fixed (no autotuner) / rule-based / plain-table TQL / kernel-TQL / hindsight reference / OpenPCDet default (gpu@0.1) — latency (frame time and controller overhead separately), mAP delta, deadline compliance, per precision tier |
| T4 | `qlearning_robustness_table.tex` | Multi-seed mean±std for key metrics; oracle-gap %; safety-violation raw count; hyperparameter sensitivity (sigma/k/epsilon) numeric backing for F4; convergence checkpoint; explicit plain-EMA vs. kernel-weighted comparison (oracle-gap and convergence speed side by side) |
| T5 | `hpc_counter_summary.tex` | perf (cache-miss rate, IPC) for CPU stages + Nsight Compute (SM/DRAM throughput %, roofline bound) for GPU backbone, per precision tier — explains E1's gap mechanistically |
| T6 | `related_work_comparison.tex` | Related-work comparison: LiDAR detector, real low-bit kernels timed, 4-bit, pipeline stage breakdown, shape/break-even analysis, Blackwell; one row per work, "Our study" last; unverified cells marked |
| T7 | `final_results_table.tex` | All six implementations per configuration (2026-11-25 campaign): frame latency, packed FP4 change vs production FP16 / best FP16 / best INT8 [three-level 95% CI], energy ratio; accuracy of FP16, INT8 (PTQ, fine-tuned) and packed FP4 (unequalized, equalized, fine-tuned mean +- sd over 4 seeds) (added 2026-11-24, extended 2026-11-25) |

## Explicitly Not Separate Figures (kept in CSVs / prose only)

Per-stage raw latency numbers (in T1/CSV), FPPI/LAMR curves (summary
number in T2/T3, full curve in CSV), memory/energy raw sweep
(summarized at FP16/FP4 endpoints only), per-seed individual
Q-learning runs (aggregated into F4/T4, not shown individually),
per-precision-tier trend across all internal/external baselines
(no-autotuner/rule-based/plain-EMA/kernel-TQL/oracle/OpenPCDet/
TensorRT) — reported as rows in T3 across tiers, not a dedicated
line-chart figure, consistent with figures being reserved for shape/
relationship claims and tables for value comparisons.

## Stretch (only if CenterPoint+nuScenes and/or DSVT+nuScenes attempted)

| ID | File | Shows |
|---|---|---|
| F6 | `stretch_config_summary.pdf` | F1/F2-style summary for the 4th grid cell |

## Completion Tracker (mirror in `STATUS.md`)

**Note (superseded 2026-11-17, replay dropped):** T6 (real-time replay) is a
deliberate, justified addition — it's the specific evidence that
elevates this project from pure offline characterization toward
closed-loop relevance for the IROS submission. Not scope creep;
don't add further items without the same level of justification —
see `AGENTS.md`'s Scope Discipline section for the general rule this
follows.

```
Phase 0 pilot (not counted): pilot figure [x]   gap table [x]
Committed — Figures: 6/6   Tables: 7/7   Total: 13/13 (F8, T7 added 2026-11-24; F9 added 2026-11-25)
  In the report since 2026-11-24 (second review): Figures 4/5, Tables 6/7 (F4, T4 artifact-only)
Stretch — F6: 0/1
```

**2026-12-03 8-page plan (Sameer: "Do your suggested steps", report/REPORT_PLAN_8PAGE.md):** T3 is rendered single-column
(same rows and latency data; the mAP-change column moves to the text and caption, labels shortened; renderer
scripts/render_controller.py). The report gains a short Takeaways section (text only). No item is added or removed.

**2026-12-03 opening figure (Sameer: "Do both of those things"):** F11 `teaser_frame_latency` is added: frame latency of
fused FP4, FP16 with the same surrounding code, packed FP4 and fine-tuned INT8 TensorRT relative to production FP16,
per configuration (the T7a X3 records, no new measurement; renderer scripts/render_teaser.py). It is the report's first
figure and summarizes RQ2's outcome.

**2026-12-04 IISWC plan figures (Sameer: "I did stop Rustdesk. Do the rest now", in reply to the question whether the
roofline may be added; both figures are in the approved report/IISWC_PLAN.md, A5 and B2):**
- F12 `roofline`: A5 roofline of the backbone_2d chain convolutions, one point per (chain, kernel) for TensorRT FP16,
  TensorRT INT8, our packed INT8, our packed FP4 and CUTLASS 4.9 FP4, ceilings implied by Nsight Compute's
  percent-of-peak (renderer scripts/render_roofline.py).
- F13 `precision_pareto`: B2 frame latency against full-validation accuracy per configuration: fp16_best, int8_best,
  packed FP4, and packed FP4 with one layer group in FP16 (renderer scripts/render_pareto.py).
