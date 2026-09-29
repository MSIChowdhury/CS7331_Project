# BMQ — Status

Update this file after every session. `AGENTS.md` stays static.

**Current phase:** Phase A setup — proposal submission confirmed by Sameer
**Last updated:** 2026-09-29
**Phase transition (2026-09-29):** Sameer confirmed proposal submission and
requested slow, phase-by-phase progress. The Phase A gate is satisfied.
Submission date/artifact receipt was not independently checked; this records
Sameer’s confirmation. Work is limited to Phase A setup, with review before
Phase B characterization.

**Current session (Phase A implementation):** Added readiness/provenance audit,
single-frame inference smoke, official nuScenes checkpoint downloader/strict-load
validator, and an opt-in profiling Compose overlay. Docker rebuild includes a
narrow np.int-to-int compatibility fix for the pinned BEV backbone. All 12 tests
pass. Baseline and profiling audit evidence are saved under
experiments/phase_a_setup/. Profiling checks pass with PERFMON and SYS_ADMIN;
RAPL is readable through a read-only mount of its real sysfs directory. NVML
power and total-energy counters work. No host sysctls or drivers changed.

All 400 pilot data files/checkpoint hashes verify. Native FP32 KITTI inference
on frame 000126 returns 17 finite detections. Official nuScenes PointPillar
weights downloaded and strict state-load passed; real nuScenes inference awaits
data. CenterPoint/KITTI config candidates are source-pinned, but the author's
published weight link is defunct. DSVT has a community KITTI training/config
report, with no downloadable checkpoint found in the checked sources. See
experiments/phase_a_setup/SOURCES.md for the search trail and limitations.
Native precision beyond pilot FP16/INT8 remains unverified. Phase A is incomplete;
no characterization, accuracy evaluation, controller work, or training started.

**Phase A incremental checkpoints** (operational breakdown of existing scope):
- [x] A1: Revalidate existing container and PointPillars CUDA dependencies.
- [x] A2: Profiling and NVML/RAPL access verified; reproducible opt-in
      container capabilities/mount recorded; default-container failures preserved.
- [ ] A3: Inventory and pin the four committed model configurations/checkpoints;
      verify native precision support without assuming FP4 from dtype presence.
- [ ] A4: Verify dataset readiness, split provenance, and per-config inference
      smoke checks; document outstanding accuracy/measurement prerequisites.
- [ ] A5: Review Phase A readiness with Sameer before Phase B.

**Next action:** Resolve remaining trained KITTI control artifacts and
authenticated nuScenes access; validate remaining precision paths. Any training
plan must account for costs excluded from the 85-hour proposal estimate. Keep
the four committed controls and review Phase A before Phase B.

**Historical Phase 0 session result:** Downloaded/verified 100 official KITTI frames and the
published checkpoint; built Docker environment; passed real CUDA NMS and
prediction-preserving smoke checks; all 9 retained pilot unit tests pass. Completed 50
validation frames × 2 tiers × 6 conditions × 100 measured repetitions,
plus 10 warmups per condition (60,000 saved measurement pairs).
Pooled end-to-end median: FP16 6.813 ms, INT8 6.556 ms (3.76% reduction).
Preprocessing/transfer remains the dominant stage; no identity migration
in this FP16/INT8 pilot. Current itemized planning budget: approximately 85
GPU-reservation hours (81.31 calculated), uncertain across configurations;
the original pilot-only extrapolation was 30.09 hours. INT8 accuracy has not been evaluated; substantial
activation drift is recorded. Following Sameer's approval of the proposal plan,
the two-page proposal now incorporates the measured results, pilot figure,
resource estimate, and explicit accuracy/generalization limitations.
Hardware corrections: RTX 5080 reports compute capability 12.0 (sm_120);
CPU identifies as AMD Ryzen 7 9800X3D, not Ryzen 9.

**Last action:** Implemented the approved BMQ-only repository cleanup. Deleted
71 superseded tracked files (including the already-removed old agent manual):
neural-policy training, 2D detector wrappers/loaders, precision-search baselines,
old study/metric code, configurations, scripts, tests, experiment placeholders,
and paper scaffolding. Removed stale bytecode as well; nothing was archived.
The active pilot has no imports from the removed modules. Updated the package
description, ignore rules, and README; retained all datasets, checkpoints,
engines, pilot measurements/manifests, figures, and the current proposal text.
Historical pilot extrapolation remains 30.09 hours; current planning budget
remains 85 hours. No later-phase implementation or new experiment was started.

**Cleanup validation (2026-09-23):** Rebuilt bmq:latest; all 9 retained tests
passed; all four pilot/data/diagnostic command-line help checks passed. RTX 5080
sm_120, OpenPCDet/TensorRT/nuScenes imports, CUDA NMS, and profiler executable
checks passed. The float4 dtype is still unavailable (existing Phase 0 exception).
Two-pass Docker LaTeX compilation produced a two-page PDF without warnings.
Tracked pilot artifacts and result figures are unchanged. Deleted tracked files
remain recoverable through Git history; generated bytecode can be regenerated.

**Prior validation:** Finalized proposal/proposal.tex against project_description.pdf;
compiled its two-page PDF in Docker, including references and the pilot figure.
Revised after Sameer's readability feedback: expanded the research questions,
controlled comparisons, measurement boundaries, interpretation of negative
results, and the autotuner's limits. Redesigned the same pilot figure at
proposal-column size with direct percentage labels and latency callouts;
retained the full share scale and signed residuals. Regenerated from existing
measurements (no new experiments; run artifacts unchanged). Both PDF pages
visually checked; clean two-pass LaTeX compilation and 9 Phase 0 tests passed.
**Historical next action (2026-09-23):** Final PDF review/submission was pending;
superseded by Sameer’s submission confirmation above.

**Earlier proposal revision (baselines/ablations/budget):** User-approved expansion
explicitly names discrete-table Q-learning, rules, fixed settings, deployment
defaults, uniform-weight and feature-removal ablations, and gamma=0 diagnostics.
Added paired five-seed evaluation and split/transfer controls. The itemized
subtotal is 32.5257 hours; 2.5x contingency gives 81.3142, rounded to an 85-hour
local reservation plan. Assumptions are in proposal/EVALUATION_BUDGET.md, not
new measurements. Existing figure and raw pilot artifacts remain unchanged.
Proposal compiles to two pages without warnings using reduced layout spacing,
not a smaller font or figure. No Phase A implementation or experiments started.

**Previous proposal revision (user-supplied text):** Replaced proposal/proposal.tex
exactly with Sameer's supplied Part I / Part II version, including individual
project attribution and deliverables. Verified exact source equality to the
supplied text. Its existing layout compiles to two pages without modification;
the actual pilot figure (not the placeholder) is embedded at the requested
1.8-inch maximum height. Two-pass Docker compilation has no warnings, and both
pages were visually checked. Measurements, figure assets, and implementation
are unchanged. This supersedes earlier proposal wording, not the Phase A gate.

**Learning-formulation revision (2026-09-23):** With Sameer's approval,
completed a focused primary-source literature check and corrected the design
from reward-only averaging to bootstrapped, non-neural kernel Q-learning.
The proposal now gives the controller a dedicated contribution/section and
equation. METHODOLOGY.md defines causal state, persistent one-knob transitions,
TD updates, training-only quality estimates, frozen zero-shot evaluation, and
a matched sequence reference. Gamma=0 checks whether sequential credit helps.
No learner was implemented and no experiment rerun. The two-page proposal
compiles cleanly; existing measurements and figure remain unchanged.

## Phase Checklist

```
0  Proposal pilot: measured; proposal submitted (user confirmed 2026-09-29)
   → PROPOSAL SUBMITTED? [x] Yes — Sameer authorized Phase A
A  Setup: in progress — see incremental checkpoints above
B  Characterization — Config 1 (PP+KITTI)        0/9
B  Characterization — Config 2a (CP+KITTI)       0/6
B  Characterization — Config 2b (PP+nuScenes)    0/6
B  Characterization — Config 2c (DSVT+KITTI)     0/6
B  HPC tooling (perf + Nsight Compute)            0/4
C  Baselines + pre-declared targets (internal+external)  0/8
C  Rule-based autotuner (all 4 configs)           0/5
C  Tabular Q-learning autotuner (Config 1 dev)    0/6
C  Q-learning robustness (all 7 requirements)     0/7
C  Plain-EMA vs. kernel-weighted ablation           0/2
C  Cross-config transfer test                       0/3
C  Real-time replay validation (frame-drop rate)     0/4
D  Stretch (CenterPoint+nuScenes)                 0/3
E  Report (≤10pp, ACM template)                   0/3
```

## Phase 0 Findings — Proposal Pilot

**Frames used:** 50 KITTI validation frames; 50 separate training frames for
calibration. Fixed seed 7331; IDs and hashes in
`experiments/phase_0_pilot/data_manifest.json`.

| Stage | FP16 latency (ms) | FP16 % share | INT8 latency (ms) | INT8 % share |
|---|---|---|---|---|
| Pillarize + transfer | 3.7740 | 56.22 | 3.7573 | 58.56 |
| PFN + scatter | 0.6805 | 10.14 | 0.6702 | 10.45 |
| Backbone | 0.9347 | 13.93 | 0.6824 | 10.64 |
| Head + NMS | 1.4293 | 21.29 | 1.3900 | 21.66 |

Stage values are means of paired per-frame median full-minus-ablated wall
times. Full-pipeline means of frame medians: 6.7125 / 6.4163 ms (4.41%
reduction). Ablation residuals: -0.1061 / -0.0836 ms; values are not forced
to add to 100%. Pooled full-pipeline median/p95: FP16 6.8125/8.8678 ms,
INT8 6.5562/8.5639 ms. Backbone marginal cost falls 27.0%.

**Original informal prediction (historical, not a verified premise):** pillarization+NMS
combined share rises measurably (e.g. ~20%→35-40%) because those two
stages were assumed invariant to backbone precision. The assumption is not
guaranteed: changed predictions can change NMS workload. See METHODOLOGY.md.
**Actual pillarize + isolated postprocessing share — FP16:** 65.79%
**INT8:** 67.96%. Postprocessing includes filtering and NMS, not just the
NMS kernel. Its isolated latency is 0.6422 / 0.6034 ms.
**Prediction confirmed?** Directionally a modest +2.17 percentage-point
increase; not the illustrative 20%→35–40% shift. Preprocessing/transfer
already dominates FP16 and remains dominant at INT8. This is a pilot
finding only, not a Phase B E1–E4 determination.

**Original pilot compute-hour estimate:** 12.03 sweep GPU-hours; **30.09 GPU-hours with
2.5x padding**. Uses 6.5644 ms mean across full-pipeline frame medians,
500 frames × 4 configs × 6 tiers × 110 repeats/warmups × 5 conditions.
Other configs may cost more; setup/download/model training excluded.
See `experiments/phase_0_pilot/run/compute_estimate.json`. Incorporated into
the original proposal's Computing Resources section with extrapolation caveats.
Superseded for current planning by the explicit ablation/baseline budget above;
historical run artifacts are preserved.

**Pilot figure:** `results/figures/pilot_stage_share.pdf` — [x] PDF + PNG + caption
**Literature-gap table:** [x] drafted in `proposal/proposal.tex` (selected,
verified comparisons; not an exhaustive novelty claim)
**Proposal draft:** [x] finalized two-page proposal compiled; measured results,
figure, limitations, and resource statement included; submission confirmed by Sameer on 2026-09-29
**Proposal submitted:** [x] Sameer confirmed on 2026-09-29 (Oct 31 deadline)

## Environment

```
[x] GitHub repo created (MSIChowdhury/CS7331_Project; main)
[x] Docker image builds (`bmq:latest`, CUDA 12.8.1 / PyTorch 2.7.1+cu128 / TensorRT 10.9.0.34)
[x] RTX 5080 visible in container (compute capability 12.0)
[x] OpenPCDet installed and importable (233f849; compiled CUDA NMS sanity check passed)
[x] nuscenes-devkit installed and importable (1.1.11)
[x] perf, taskset, hwloc available in container (counter access verified with profiling overlay)
[x] Nsight Compute (ncu) available in container (counter access verified with profiling overlay)
[x] torch.float4_e2m1fn probed: False (not a blocker for Phase 0 — INT8 only)
[x] KITTI downloaded (50 val + 50 calibration frames for Phase 0; full val deferred)
[ ] nuScenes downloaded (Phase B+ only, not needed for Phase 0)
[x] RAPL access: /host-powercap/intel-rapl/intel-rapl:0/energy_uj (profiling mount)
[x] NVML power and total-energy counter access verified (not an energy experiment)
```

## Figures/Tables — see `FIGURES.md` for the full catalog

```
Phase 0 pilot (not counted): pilot figure [x]   gap table [x]
Committed — Figures (F1–F5): 0/5   Tables (T1–T6): 0/6   Total: 0/11
Stretch — F6: 0/1
```

## Findings (Phase A Onward)

State confirmed/not-confirmed against thresholds in
`METHODOLOGY.md` — never redefine a threshold after seeing the
result. Report per config.

**FP16 baseline accuracy (dataset-native metric, published/measured):**

| Config | Metric | Published | Measured | Delta |
|---|---|---|---|---|
| PointPillars+KITTI | mAP_3d (mod., Car) | ~77.3 | — | — |
| CenterPoint+KITTI | mAP_3d (mod., Car) | ~78-81 (varies by config) | — | — |
| PointPillars+nuScenes | mAP | ~30-34 | — | — |
| DSVT+KITTI | mAP_3d (mod., Car) | Unverified; prior range withdrawn | — | — |

**Observation E1 (Amdahl's Law gap) — backs F2/T2, per config:**

| Config | Precision tier | Amdahl-predicted speedup | Measured speedup | Gap % | Confirmed (gap>15%)? |
|---|---|---|---|---|---|
| PP+KITTI | FP4 | — | — | — | — |
| CP+KITTI | FP4 | — | — | — | — |
| PP+nuScenes | FP4 | — | — | — | — |
| DSVT+KITTI | FP4 | — | — | — | — |

**Observation E2 (bottleneck identity change) — backs F1/T2, per config:**

| Config | Bottleneck at FP16 | Bottleneck at FP4 | Changed? |
|---|---|---|---|
| PP+KITTI | — | — | — |
| CP+KITTI | — | — | — |
| PP+nuScenes | — | — | — |
| DSVT+KITTI | — | — | — |

**Observation E3 (NMS share growth) — backs F1/T2, per config:**

| Config | NMS latency variance across tiers | NMS % share trend | Confirmed? |
|---|---|---|---|
| PP+KITTI | — | — | — |
| CP+KITTI | — | — | — |
| PP+nuScenes | — | — | — |
| DSVT+KITTI | — | — | — |

**Observation E4 (cross-config consistency, incl. CNN-vs-transformer) — synthesis:**

Do E1–E3 hold consistently across all 4 configs? — (report honestly
even if they diverge — a divergence is itself a finding). The
PP+KITTI vs. DSVT+KITTI comparison specifically tests whether this
is a general pipeline property or a CNN-specific one.

**HPC tooling explanation of E1 — backs T5:**

| Config | Precision | SM throughput % | DRAM throughput % | Roofline bound |
|---|---|---|---|---|
| PP+KITTI | FP16 | — | — | — |
| PP+KITTI | FP4 | — | — | — |

**Autotuner effectiveness — backs T3, per config (all internal + external baselines):**

| Config | Autotuner mode | Precision | Latency (ms) | mAP delta | Deadline met? |
|---|---|---|---|---|---|
| PP+KITTI | None (floor) | FP4 | — | — | — |
| PP+KITTI | Uniform-only (floor) | FP4 | — | — | — |
| PP+KITTI | Rule-based | FP4 | — | — | — |
| PP+KITTI | Plain-EMA TQL (ablation) | FP4 | — | — | — |
| PP+KITTI | Kernel-weighted TQL | FP4 | — | — | — |
| PP+KITTI | Oracle (ceiling) | FP4 | — | — | — |
| PP+KITTI | OpenPCDet default | FP4 | — | — | — |
| PP+KITTI | TensorRT default | FP4 | — | — | — |

**Pre-declared targets — backs §5/§6 of the report:**

| Comparison | Target | Result | Met? |
|---|---|---|---|
| Rule-based vs. no-autotuner, FP4 | ≥10% latency reduction, mAP drop <1.0 | — | — |
| Kernel-TQL vs. rule-based | Lower oracle-gap % | — | — |
| Kernel-TQL vs. plain-EMA TQL | Faster convergence and/or lower oracle-gap | — | — |
| Any autotuner vs. OpenPCDet/TensorRT default | Meaningful latency recovery, no proportional accuracy loss | — | — |

**Q-learning (reinforcement learning) robustness — backs F4/T4:**

| Requirement | Result |
|---|---|
| Multi-seed (n≥5) mean±std reward | — |
| Held-out eval performance (vs. train-set) | — |
| Hyperparameter sensitivity (sigma/k/epsilon grid) | — |
| Safety-violation count (target ~0) | — |
| Oracle-gap % | — |
| Convergence speed (# observations to stabilize) | — |

**Cross-config transfer test — backs F5:**

| Trained on | Evaluated on | Performance vs. native-trained | Degrades gracefully or fails? |
|---|---|---|---|
| PP+KITTI | PP+KITTI (native) | 100% (baseline) | — |
| PP+KITTI | CP+KITTI (transfer) | — | — |
| PP+KITTI | PP+nuScenes (transfer) | — | — |
| PP+KITTI | DSVT+KITTI (transfer — CNN→transformer, hardest case) | — | — |

**Real-time replay validation — backs F3(b)/T6 (Config 1, minimum):**

**Drop-detection sanity check (must pass before trusting numbers below):**
Synthetic-slow-config test result: — [ ] passed  [ ] not yet run

| Autotuner mode | Precision | Frame-drop rate | vs. no-autotuner |
|---|---|---|---|
| No-autotuner | FP4 | — | baseline |
| Rule-based | FP4 | — | — |
| Plain-EMA TQL | FP4 | — | — |
| Kernel-weighted TQL | FP4 | — | — |
| Oracle | FP4 | — | — |

**Pre-declared target:** kernel-weighted TQL reduces frame-drop rate
by ≥50% relative to no-autotuner, at FP4. **Met?** —

## Open Issues

- [x] RAPL path probed; use read-only real powercap mount
- [x] OpenPCDet pinned to 233f849829b6ac19afb8af8837a0246890908755
- [ ] DSVT model config/checkpoint to pin (via OpenPCDet model zoo) — TBD
- [ ] Transformer-specific precision handling for DSVT — QKV/FFN
      linear projections quantize like conv weights, but LayerNorm
      may need separate treatment (kept higher precision) similar to
      how BatchNorm is often handled — verify and report as its own
      finding, don't assume the conv-based approach transfers directly
- [x] nuscenes-devkit pinned to 1.1.11
- [ ] FP4/INT4 native kernel support on sm_120 for conv/sparse
      backbones — TBD (not needed for Phase 0)
- [ ] CPU NMS reference implementation choice — TBD
- [x] perf/ncu counter access verified inside the opt-in profiling container
- [ ] Memory buffer cap size and KD-tree rebuild frequency — start at
      max_size=10,000, rebuild every 100 new observations, tune if
      query latency or estimate quality suffers
- [ ] Async producer/consumer harness for real-time replay — genuine
      new engineering, not a config change. Budget ~1 week. If drop-
      detection sanity check fails or the harness proves buggy within
      that budget, fall back to batch-mode-only results and note
      replay validation as future work rather than letting it
      displace committed Phase B/C scope.
- [ ] Per-config decision-table thresholds for the rule-based
      autotuner may need separate calibration if E1-E3 magnitudes
      differ meaningfully across configs — check after Phase B

## Decisions Log

Only decisions that constrain future work — not narrative history.

- 2026-09-23 Repository synchronization: the latest user-edited proposal is
  authoritative for proposal wording. Fix its figure path for this repository
  without rewriting prose. Keep measured Phase 0 results distinct from future
  controller/switching-cost, accuracy, and cross-config claims. Preserve the
  original pilot compute JSON as historical; use the itemized 85-hour plan
  for current resources. All 18 tests pass in Docker; two-page PDF builds cleanly.
  Older decisions below retain historical hardware/scope labels where superseded.

- 2026-09-23 User-approved learning clarification: present bottleneck-aware
  downstream control and its transfer evaluation as a proposed contribution,
  not invention of Q-learning or kernels. Verified precedents and review
  limits are in proposal/LEARNING_REVIEW.md. This supersedes older reward-only
  pseudocode and claims that memory growth alone defines Q-learning.
- 2026-09-23 Match kernel/discrete learners on bootstrapped targets, rewards,
  transitions, data, and safety masks. `ema_tabular` is a legacy label for the
  corrected discrete TD baseline. Use gamma=0 as a narrow credit-assignment
  diagnostic within existing sensitivity analysis; do not manufacture costs
  or delays to create sequential benefit. No new configuration/action family.
  The rule-policy sketch also uses percent units consistently and a threshold
  from the existing action set; all policies obey one-knob decisions.
- 2026-09-23 Safety and transfer correction: quality is a frozen training-only
  estimate online, not per-frame AP or test-label feedback. Zero-shot means
  frozen memory/scaling/lookup and no exploration or updates. The sequence
  hindsight reference must obey persistent one-knob actions; per-frame greedy
  maximization is not a sequential oracle. Overhead, safety, and convergence
  remain empirical questions, not guarantees. Historical contrary wording in
  this log is superseded by these decisions and the corrected methodology.

- 2026-09-21 Phase 0 implementation: use the same TensorRT backend for FP16
  and INT8 backbone comparisons; keep PFN and head in FP32 and original GPU
  NMS fixed. Record the engine layer inspector output and reject an INT8
  build with no INT8 convolution. Native INT8 may have FP16 fallback layers;
  report coverage rather than claiming every operation is INT8.
- 2026-09-21 Measured hardware correction: Docker `nvidia-smi` reports
  RTX 5080 compute capability 12.0. Build CUDA extensions for sm_120.
  Source: https://developer.nvidia.com/cuda/gpus .
- 2026-09-21 Measurement clarification: include CPU preprocessing and
  transfers using synchronized wall time alongside CUDA events. PFN includes
  scatter; head+NMS is not NMS-only. Preserve signed marginal ablation costs
  and non-additivity instead of forcing them to sum to 100%.
- 2026-09-21 Compute estimate correction: use mean full-pipeline frame time,
  explicitly count full + 4 stage ablations and 10 warmups + 100 repeats,
  then apply the existing 2.5x padding. An average of stage times and omission
  of the ablation passes would undercount the planned work. Other pipelines'
  costs remain an extrapolation to revisit after proposal approval.
- 2026-09-21 Export-validation diagnostic on a calibration frame: FP32
  TensorRT versus original PyTorch relative L2 was 1.44e-5, supporting graph
  correctness. Native PyTorch FP16 drift was 3.9%; TensorRT FP16 drift 9.0%;
  TensorRT INT8 drift 81.6%. These are activation errors, not AP losses.
  The original implementation's 2% cross-precision export guard was replaced
  by a matching-precision FP32 graph check (threshold 0.001); reduced-precision
  drift is retained in metadata. Do not claim INT8 accuracy preservation from
  this latency-only pilot. Inspector found INT8 inputs/weights in 16 of 19
  convolution layers. Native execution is verified, quality remains untested.
- 2026-09-21 The smoke test caught default-stream assumptions in upstream
  CUDA NMS (`nms_kernel<<<blocks, threads>>>`, no current-stream argument).
  Keep OpenPCDet on its default stream; use explicit CUDA event dependencies
  to/from the TensorRT adapter's dedicated stream. Do not move the complete
  pipeline to a non-default stream without fixing upstream custom operators.
  The smoke test checks normal-forward equivalence and prediction-preserving
  ablations before accepting latency measurements.

- Added a standing **Scope Discipline** rule to `AGENTS.md` (before
  Hard Rules) — a general, forward-looking check for any future
  addition: state it as one falsifiable sentence, check the
  literature first, confirm it's real work rather than decorative
  complexity, default to NOT adding it. This generalizes something
  that was previously only applied ad hoc, one decision at a time
  (see every other entry in this log — RL→ILP→pure study→multi-
  network→multi-config→DSVT→replay all passed this check
  individually, but the check itself was never written down as a
  standing rule until now). `docs/METHODOLOGY.md` and
  `docs/FIGURES.md` both cross-reference it rather than restating it.

- Terminology clarified across all four files: the project explicitly
  states it uses **reinforcement learning** (spelled out, not just
  "RL") — specifically Tabular Q-Learning (TQL, now defined as an
  acronym at first use in METHODOLOGY.md and FIGURES.md). Previously
  "RL" only appeared when citing prior work or saying "never build
  deep RL," which left the project's own technique's RL status
  implicit rather than explicit. Now stated directly: this project
  DOES use RL — the deliberate choice was tabular/instance-based RL
  over deep RL, not "no RL at all." "Tabular" describes the value
  representation, not whether reinforcement learning is happening.

- DSVT promoted from a stretch mention to a full committed 4th
  config (Tier 2, architecture-class control), on KITTI, at the same
  depth as the other two Tier 2 controls (full E1-E4 sweep +
  autotuner cross-config transfer eval, no from-scratch autotuner
  retraining). Rationale: the project's claim was already architecture-
  agnostic in principle (the formal title never said "CNN"); DSVT
  makes that claim testable rather than assumed. This is a genuine
  scope increase — 4th config, 3rd Tier-2 control — accepted
  deliberately given "I think we can do it" rather than defaulted
  into. DSVT+nuScenes added as an additional optional stretch cell.
  Compute-hour estimate formula updated to `configs = 4`.

- Real-Time Replay Validation added as a committed Phase C addition,
  time-boxed to ~1 week. Purpose: closes the offline/logged-vs-
  closed-loop gap that separates a workshop-tier submission from a
  main-track-caliber one, without requiring a robot or simulator —
  the minimum viable step, aimed specifically at IROS 2027 (deadline
  March 1, 2027, confirmed). Batch-mode evaluation is NOT replaced —
  it remains correct for Observations E1-E4; replay is an additional
  final validation pass. Drop-detection must pass a synthetic-slow-
  config sanity check before any frame-drop number is trusted or
  reported — this is treated with the same seriousness as an
  Observation threshold, not a minor implementation detail.

- Explicit internal + external baseline structure added, with
  pre-declared targets (same falsifiability discipline as
  Observations E1-E4). Internal: no-autotuner, uniform-only,
  rule-based, plain-EMA-TQL (kept specifically as an ablation to
  prove the kernel-weighted upgrade was worth it), kernel-TQL,
  oracle. External: OpenPCDet/TensorRT defaults actually run;
  HAQ/QuantPipe/QPART/unified-framework/ReSPEC cited only (different
  domains/systems, not reproduced solo) — same treatment HAWQ-V3 got
  in the earlier CNN-quantization project.

- Tabular Q-learning upgraded from plain hash-table EMA to
  kernel-weighted/instance-based estimation (Atkeson/Moore/Schaal
  1997; Ormoneit & Sen 2002 lineage) — genuinely generalizes to
  nearby unseen states via distance-weighted k-NN over stored real
  observations, instead of defaulting unseen exact-states to zero.
  Still non-parametric: no neural network, no gradient descent.
  Hyperparameters changed from (alpha, epsilon) to (sigma, k,
  epsilon). Added 7th robustness requirement: convergence/estimate-
  stability speed, measured directly rather than only argued
  theoretically via the 1/alpha EMA memory-length argument.

- Scope expanded per official CS7331 project description: proposal
  is 1-2 pages (not 2-3/11pt/four-section from an earlier, different
  course doc), final report ≤10 pages + refs in ACM template, Oct 31
  deadline confirmed by explicit instruction
- 3 committed pipeline×dataset configs, one GPU (RTX 5080) throughout
  — satisfies the course's "multiple benchmarks/configurations"
  requirement without committing to the full 2×2 grid (4th cell is
  stretch)
- Tabular Q-learning promoted from stretch to committed, with 6
  explicit, non-negotiable robustness requirements (see
  `docs/METHODOLOGY.md`) — "robust" is a checklist, not a claim
- Compute resources: local only (RTX 5080 + Ryzen 9 9800X3D), no
  ACCESS/NRP — Phase 0 pilot's measured latency extrapolates directly
  to the required GPU-hour estimate, this is why Phase 0 must run
  before the proposal is written, not just before Phase A
- HPC tooling added: perf/taskset/hwloc for CPU stages, Nsight
  Compute for GPU backbone kernels — explains Observation E1
  mechanistically (compute- vs. memory-bound) rather than just
  reporting the Amdahl's-Law gap as an unexplained number
- Terminology: "router" renamed to "autotuner" throughout — same
  design, positions the work against HAQ/Kernel Tuner/TVM/Bayesian
  Bits in the paper's background section
- Backbone precision stays exogenous — the autotuner reacts to it,
  never chooses it
- Executing agent is Codex via AGENTS.md
