# BMQ — Study Methodology

**2026-10-07 approved scope:** five native tiers (FP16, BF16, FP8 E4M3, signed INT8, FP4 E2M1), four configurations, 20 required cells. Native INT4 is excluded from the active sweep after the tested routes widened to S8/S8; its negative evidence is retained. Active commands and gates are documented in experiments/phase_a_setup/2026-10-07-five-native-scope/README.md. Historical six-tier modules/artifacts remain unchanged. All 20 contracts and explicit A5 review are still required.

Formal title: Bottleneck Migration Under Backbone Quantization in
LiDAR 3D Object Detection Pipelines on Blackwell GPUs

Read this before implementing any phase. This is the design spec;
`AGENTS.md` has the operating rules and hard limits, including
**Scope Discipline** — before spec'ing out any new technique,
signal, or config in this file, that section's 4-point check applies.
This file's own history (see `STATUS.md` Decisions Log) is the
evidence for why that check exists.

## Course Constraints (CS7331, confirmed from the official project description)

- **Proposal:** 1-2 pages, due **Oct 31**. Sections: problem
  investigated / project goals, proposed methodology, expected
  experimental setup, and **required computing resources** (ACCESS/
  NRP hour estimate if used — not used here, see Compute Resources
  below).
- **Final report:** ≤10 pages + references, **ACM conference
  template**, written as a research paper, sufficient depth to
  plausibly extend into a workshop submission.
- **Oral presentation:** 20 minutes, conference-style.
- Section 3 of the course description requires: a clear research
  question, quantitative evaluation, multiple
  benchmarks/configurations (not a single result), analysis of
  *why* (architecture/compiler/runtime causes), reproducible
  methodology. Every phase below is designed against this checklist.

## Phase 0 — Proposal Pilot (Before Everything Else)

**Implementation clarification (2026-09-21):** the local RTX 5080 reports
compute capability 12.0 (sm_120); older sm_100 references in the static operating
instructions are stale. Phase 0 uses the same TensorRT backend in both precision conditions,
changes only `backbone_2d`, and keeps PFN/head FP32 and OpenPCDet GPU NMS
fixed. Native INT8 layer coverage is recorded; a purely floating-point
fallback is rejected. CUDA events are accompanied by synchronized wall
timing to include CPU preprocessing and transfers. Stage ablation deltas
are marginal contributions, not necessarily an additive decomposition.
Head+NMS is measured as a group, with a separate isolated postprocessing
measurement; neither should be misreported as pure NMS kernel time.
The executable compute estimate uses full-pipeline time and explicitly
counts all five full/ablation conditions plus warmups before applying 2.5x
padding; this corrects the original rough formula's omissions. See
`experiments/phase_0_pilot/README.md` for the implemented protocol.

**Goal:** one real measured result, one compute-hour estimate for
the proposal's required resource statement, and one literature-gap
table. Deliberately narrow — not a preview of the full four-config study.

**Scope:**
- Pipeline: PointPillars (via OpenPCDet) only
- Dataset: KITTI only
- Precision: FP16 vs. INT8 backbone only (INT8 has the most reliable
  native kernel path, de-risking the pilot itself)
- Data: 50–100 KITTI val frames, latency only — no accuracy
  evaluation needed in Phase 0
- Stages measured: pillarization, PFN, 2D CNN backbone, head + NMS

**Method — stage ablation:**
```python
# For each stage S in [pillarize, pfn, backbone, head_nms]:
#   1. Run the full pipeline, cache the input to S
#   2. Run again with S replaced by a no-op returning a cached
#      constant output (same shape/dtype)
#   3. cudaEvent_t: warmup 10, measure 100, median+p95
#   4. delta = full_pipeline_latency - ablated_pipeline_latency
#      ≈ stage S's marginal contribution to total latency
```

**Completed pilot (2026-09-21):** backbone marginal cost fell 27.0%, but
pooled end-to-end median fell 3.76% (6.813 to 6.556 ms). Preprocessing/transfer
was already dominant and its share rose from 56.22% to 58.56%. There was no
bottleneck identity change. This is consistent with the backbone contributing
only about 14% of baseline time, not evidence of an Amdahl gap.

The original informal expectation of roughly 20% -> 35–40% combined
pillarization/NMS share did not materialize; the measured preprocessing plus
isolated postprocessing shares were 65.79% -> 67.96%. These are pilot findings,
not revisions to the Phase B thresholds. Only the backbone changes precision:
PFN/head remain FP32. NMS settings stay fixed, but changed predictions can
change its workload, so absolute NMS latency is not structurally guaranteed
invariant. The detector's accuracy is untested; recorded feature drift is
not AP loss. Full provenance and caveats: experiments/phase_0_pilot/run/REVIEW.md.

**Compute resources:** the historical pilot calculation correctly uses mean
full-pipeline frame time (not the mean of stage costs), 110 warmup/measured
runs, and five full/ablation conditions:
~~~
t = 0.006564384465004878 seconds
H_sweep = t * 500 * 4 * 6 * 110 * 5 / 3600 = 12.0347 hours
H_original = H_sweep * 2.5 = 30.0868 hours
~~~
Those saved artifacts remain unchanged. The historical six-tier proposal added calibration/reference profiling, learning/baseline/ablation evaluation and paced replay (32.5257 hours before contingency; 85-hour rounded study reservation). The approved five-tier working revision recomputes those packages: 27.1047 hours before contingency, 67.7618 with the same 2.5x allowance, rounded to **70 study reservation hours**. The separately approved 27.9211-hour DSVT training allowance is unchanged; the combined rounded planning envelope is **100 hours**. Full-split accuracy and other uncertain overhead remain in contingency rather than being automatically scaled as measured costs. This is an extrapolation, not
measured usage or an upper bound. Exact assumptions and exclusions:
proposal/EVALUATION_BUDGET.md.

**Outputs:**
- results/figures/pilot_stage_share.pdf and .png, caption in captions.yaml.
  Proposal-only, **not** the full-study F1.
- Current proposal/proposal.tex and compiled two-page proposal/proposal.pdf.
- A compact related-work table positioning HAQ, kernel RL, IPA, and ReSPEC.
  This is not an exhaustive novelty claim. Verified scope and limitations:
  proposal/LEARNING_REVIEW.md and proposal/SOURCES.md. Older speculative
  related-work lists are not evidence of a confirmed literature gap.

**Proposal drafting:** write `proposal/proposal.tex` — **1-2 pages**,
sections: Problem/Goals, Methodology, Experimental Setup, Computing
Resources (per the course description, not a fixed page-count/font
spec beyond "1-2 pages"). Use the pilot's stage-share number, the
compute-hour estimate, and the gap table.

**Gate: do not proceed to Phase A until the proposal is submitted.**

---

## Plan (Phase A Onward)

Quantize each pipeline's precision-adjustable backbone across five native
precision tiers, across four committed pipeline×dataset
configurations, on one GPU. At each tier/config, measure every
stage's real latency and energy independently (stage ablation). Test
whether Amdahl's Law predicts end-to-end speedup, whether the
bottleneck's identity changes, whether NMS's cost share grows while
its absolute cost doesn't — and whether all of this holds
consistently across a different CNN backbone density (SECOND's
sparse backbone), a different sensor density regime (nuScenes'
32-beam LiDAR), and — the strongest generalization test — a
completely different backbone architecture *class* (DSVT's
transformer backbone, vs. the other three configs' CNNs). Use
`perf`/Nsight Compute to explain *why* any Amdahl's-Law gap exists,
not just that it exists. Close with a rule-based autotuner and a
rigorously validated tabular Q-learning autotuner — a reinforcement
learning technique, deliberately lightweight (no neural network,
no deep RL) — including a cross-config transfer test spanning both
CNN-to-CNN and CNN-to-transformer transfer.

## Pipelines and Datasets — Tiered, Multi-Config

**2026-09-29 implementation revision:** Sameer authorized replacing the
CenterPoint/KITTI sparse-CNN control with pretrained SECOND/KITTI.
Falsifiable question: does the observed bottleneck pattern persist when the
dense PointPillars backbone is replaced by a sparse-CNN pipeline on KITTI?
SECOND is an established detector, not a new method proposed here; its pinned
[OpenPCDet config/checkpoint](https://github.com/open-mmlab/OpenPCDet/blob/233f849829b6ac19afb8af8837a0246890908755/README.md)
avoids training a replacement CenterPoint checkpoint. No new configuration,
figure, evaluation axis, or algorithm is added. This is a pipeline comparison:
voxelization and other model components also differ, so it does not isolate
convolution sparsity alone. DSVT remains the committed transformer control.
The submitted proposal is preserved; instructor acknowledgment of this
post-submission revision is not recorded. See STATUS.md's Decisions Log.



**One GPU throughout: RTX 5080 (Blackwell, sm_120).** Multiplicity
comes from pipeline × dataset combinations, not hardware platforms.

**The claim is backbone-architecture-agnostic, not CNN-specific.**
The Amdahl's-Law/bottleneck-migration argument only requires that
some stage is precision-adjustable and some other stages
(voxelization/pillarization, NMS) retain their algorithms/settings across
precision — their runtime invariance must still be measured, particularly
when quantization changes NMS inputs. Nothing about the argument depends on the adjustable
stage being a CNN. Wherever this file previously said "2D CNN
backbone," read it as "the pipeline's precision-adjustable feature-
extraction backbone" — CNN for three of the four committed configs,
transformer for the DSVT control.

| Config | Pipeline | Dataset | Role | Depth |
|---|---|---|---|---|
| 1 (deep-dive) | **PointPillars** (dense 2D CNN backbone) | **KITTI** | Primary — full development happens here | Full 5-tier sweep, full stage ablation, Observations E1–E4, full rule-based + Q-learning autotuner development and robustness validation |
| 2 (pipeline control) | **SECOND** (sparse CNN backbone, via OpenPCDet) | **KITTI** | Tests whether findings depend on dense-vs-sparse *CNN* backbone architecture | Full 5-tier sweep, stage ablation, Observations E1–E4, autotuner cross-config transfer eval (no retraining) |
| 2 (dataset control) | **PointPillars** | **nuScenes** (32-beam, denser/different point distribution) | Tests whether findings depend on sensor/dataset characteristics | Same as above |
| 2 (architecture-class control) | **DSVT** (Dynamic Sparse Voxel Transformer, via OpenPCDet) | **KITTI** | Tests whether findings depend on the backbone being a CNN *at all* — the strongest generalization test, CNN vs. transformer | Same as above |
| stretch | CenterPoint | nuScenes | Joint pipeline+dataset cell — only if Configs 1–2 are fully complete | Same, if attempted |
| stretch (optional) | DSVT | nuScenes | Joint architecture-class+dataset cell | Same, if time remains after the above |

**Why three controls, each isolating one dimension:** SECOND
tests sparse-vs-dense *within* the CNN family; nuScenes tests
sensor/dataset density; DSVT tests CNN-vs-transformer at the
architecture-class level. Each control changes exactly one variable
relative to the Tier 1 baseline (all three hold KITTI fixed except
the dataset control, which is the one deliberately varying it). The
joint-effect cells (both dataset and architecture varying at once)
add value but not a new *dimension* of evidence — correctly stretch,
not core.

**DSVT-specific methodology note:** DSVT operates on dynamic voxels
rather than fixed pillars — the first stage is voxelization, not
pillarization, though it plays the identical structural role (raw
points → per-voxel features, precision-invariant to backbone
quantization). Its backbone consists of transformer blocks (self-
attention + FFN), not conv layers — precision tiers apply to the
QKV/FFN linear projections the same way they'd apply to conv
weights, but **LayerNorm, like BatchNorm, typically needs separate
handling** (often kept at higher precision even when surrounding
layers are aggressively quantized) — treat this as its own
mini-finding to report, not an assumption to bake in silently.

**Dataset-native evaluation (do not force one protocol onto others):**
```
KITTI:     IoU-based 3D AP, easy/moderate/hard difficulty, per class
nuScenes:  center-distance-based matching, mAP averaged over
           {0.5, 1, 2, 4}m thresholds, NDS (composite score:
           mAP + translation/scale/orientation/velocity/attribute error)
```
Accuracy numbers are NOT directly comparable across datasets in
absolute terms — report them per-dataset, native protocol. Hardware
metrics (latency, energy, time-share %) ARE directly comparable
across all four configs and are the primary cross-config axis for
Observations E1–E4.

**Sweep set:** fixed 200–500 frames per config for the precision ×
stage-ablation grid. Full val split (per dataset) reserved for final
reported accuracy metrics only.

## Quantization Spectrum

Six committed points, backbone only, across all four configurations:
`FP16 → BF16 → FP8 → INT8 → FP4`. The authoritative precision,
coverage, fallback and comparison rules are in [PRECISION_CONTRACT.md](PRECISION_CONTRACT.md).
Native weighted arithmetic must be established for the selected implementation;
fake quantization is an accuracy diagnostic and cannot substitute for native
performance. TensorRT INT4 weight-only execution is not native W4A4 arithmetic.
Unsupported cells remain visible and untestable until implemented or an explicit
scope revision is approved. Existing PointPillars higher-precision transposed
convolutions remain disclosed mixed-precision paths, pending a frozen comparison
policy; this clarification neither expands fallback permissions nor narrows scope.
Record weights, activations, accumulator/output types, scaling, normalization,
functional operators and deployment conversion costs separately. Stage dtypes,
engine operand formats and captured instructions are distinct evidence levels.

## HPC Tooling — Explaining *Why*, Not Just Reporting Numbers

This directly targets the course's "analysis, not just
implementation" requirement.

**CPU-side stages (pillarization, PFN's CPU portions):**
```bash
# Pin the process to a fixed core set for reproducible measurement
taskset -c 0-7 python run_stage.py --stage pillarize

# Hardware counters — cache behavior, IPC, not just wall-clock
perf stat -e cache-misses,cache-references,instructions,cycles,\
LLC-load-misses,LLC-load-misses ./run_stage_binary

# Document topology once for the report's reproducibility section
hwloc-ls > results/csvs/host_topology.txt
```

**GPU-side backbone kernels (Nsight Compute, per precision tier):**
```bash
ncu --metrics \
  sm__throughput.avg.pct_of_peak_sustained_elapsed,\
  dram__throughput.avg.pct_of_peak_sustained_elapsed,\
  sm__warps_active.avg.pct_of_peak_sustained_active \
  --target-processes all python run_backbone.py --precision fp4
```
Classify each precision tier's backbone kernel as compute-bound or
memory-bound. This is the direct explanation for **Observation E1**:
if measured speedup falls short of Amdahl's-Law prediction, Nsight
Compute data shows whether that's because the FP4 kernel path is
memory-bound (doesn't benefit from the compute-throughput increase)
rather than just asserting a gap exists. Report in T5.

## Detection Metrics (Per Dataset's Native Protocol)

```python
# KITTI: mAP_3d per class (Car/Pedestrian/Cyclist), easy/moderate/hard
# nuScenes: mAP (center-distance, averaged over 4 thresholds), NDS
# Both: recall, specificity (image-level TN/FP framing), FPPI, LAMR
#       — computed identically across datasets since these don't
#       depend on the matching protocol the same way AP does
```

## Observations — Pre-Declared, Falsifiable, Tested Per Config

| | Claim | Test | Threshold | Configs |
|---|---|---|---|---|
| **E1** | Amdahl's Law over-predicts real end-to-end speedup at aggressive backbone precision | Amdahl-predicted vs. measured speedup, per tier | gap > 15% at FP4 | All 4 |
| **E2** | The bottleneck stage's identity changes as backbone precision drops | argmax-latency stage, FP16 vs. FP4 | identity changes | All 4 |
| **E3** | NMS's absolute cost stays roughly flat while its % share grows | NMS latency variance vs. % share, across tiers | latency varies <10%, share rises materially | All 4 |
| **E4** | Findings are consistent across CNN density (sparse vs. dense), dataset (KITTI vs. nuScenes), **and backbone architecture class (CNN vs. transformer)** | Compare E1–E3 results across Configs 1, 2a (SECOND), 2b (nuScenes), 2c (DSVT) | report per-config, don't assume consistency — the CNN-vs-transformer comparison (Config 1 vs. 2c) is the strongest test of whether this is a general pipeline property or a CNN-specific one | Cross-config synthesis |

F2 (Amdahl-predicted vs. measured speedup, all 4 configs overlaid)
is the single most important figure — the direct test of whether
the simple model holds, or whether something else (sync overhead, a
memory-bound kernel, a CPU-bound stage) actually drives behavior.

## Baselines and Targets — Autotuner Evaluation (Phase C)

**Same discipline as the Observations above, applied to Phase C:**
the *characterization* (Phase B, Observations E1–E4) uses reference
points — FP16, each precision tier, the Amdahl-Law prediction — and
never claims to "beat" them, only measures relative to them. The
*autotuner* comparisons below are real baselines: "better than X" is
an actual, falsifiable claim here, with targets pre-declared before
running the comparison, same reasoning as the Observation thresholds.

### Internal Baselines (All Runnable, All Committed)

**2026-09-23 approved proposal revision:** explicit matched ablations and the
original 85 GPU-reservation-hour planning envelope were specified in
`proposal/EVALUATION_BUDGET.md`. In addition to the discrete-table and gamma=0
comparisons, use uniform-neighbor weighting and bottleneck-feature removal to
test the existing kernel/bottleneck claims. These are controls, not new learning
algorithms or figure families. The note fixes split, seed, tuning-budget, and
overhead accounting assumptions; it supersedes the rough 30.09-hour projection
for current proposal planning, without altering the saved pilot measurements.

| Baseline | Role | What it tests |
|---|---|---|
| No-autotuner (fixed CPU NMS, threshold=0.5, any precision) | Floor | Does reacting to bottleneck migration matter at all? |
| Uniform-precision-only (precision varies, no downstream reconfiguration) | Floor | Isolates the autotuner's contribution from the precision sweep's own effect |
| Rule-based autotuner | Proposed (simple) | The baseline the kernel-weighted TQL (Tabular Q-Learning — a reinforcement learning technique, full formulation in "Tabular Q-Learning Autotuner" below) needs to beat to justify its added complexity |
| Discrete-table Q-learning (legacy `ema_tabular` label; corrected TD update below) | Proposed (ablation) | Same transition/reward/discount as kernel TQL; tests the value of generalization rather than a different learning objective |
| Kernel-weighted tabular Q-learning (TQL) | Proposed (full) | The main contribution |
| Oracle (hindsight sequence reference under the same action constraints) | Reference | Bounds attainable return in the measured transition model; immediate best-action enumeration alone is not a sequential oracle |

**Discrete-table baseline (2026-09-23 correction):** retain the legacy
`ema_tabular` result label, but use the same TD target as kernel TQL.
The old immediate-reward EMA was a myopic estimator, not general discounted
Q-learning. A gamma=0 diagnostic below makes that distinction explicit.
```python
target = reward if terminal else reward + gamma * max_supported_safe_Q(next_state)
Q[state_bucketed, action] += alpha * (target - Q[state_bucketed, action])
# Match reward, safety mask, gamma, alpha, data, and exploration across variants.
```

### External Baselines

**Actually run (feasible solo, real comparison):**

| Baseline | Why |
|---|---|
| OpenPCDet default inference config | Free — already the dependency. The honest "what a practitioner gets doing nothing extra" baseline. |
| TensorRT deployment defaults (if OpenPCDet's export path supports it for these detectors) | The realistic "practitioner's best effort without this project's contribution" |

**Cited only, not reproduced (different research systems, out of
scope solo — same treatment as HAWQ-V3 got in the prior CNN-
quantization project: analytical differentiation, not a runtime port):**

| Work | Why cited, not run |
|---|---|
| HAQ, QuantPipe/QPART, "Unified Resource-Aware Framework" | Solve adjacent problems (precision selection itself, or edge/LLM/MoE routing) in different domains |
| ReSPEC | Closest precedent (RL vs. heuristic for robot reconfiguration) but multispectral sensing, not LiDAR detection |

### Targets — Pre-Declared Before Running the Comparison

| Comparison | Target |
|---|---|
| Rule-based vs. no-autotuner, at FP4 | ≥10% latency reduction, mAP drop <1.0 |
| Kernel-weighted TQL vs. rule-based | Lower oracle-gap % (TQL should close more of the ceiling than the fixed rule table) |
| Kernel-weighted TQL vs. plain-EMA TQL | Faster convergence (fewer observations to stabilize, robustness pt. 7) and/or lower oracle-gap |
| Any autotuner vs. OpenPCDet/TensorRT default | Meaningful latency recovery at aggressive precision, without proportional accuracy loss — modest framing: "informed reconfiguration beats doing nothing," not "beats a competing research system" |

If a target isn't met, report that honestly — same falsifiability
discipline as Observations E1–E4. A missed target is still a finding.

## Rule-Based Pipeline Autotuner (Committed)

Evaluated per config. This is an autotuner in the same sense as
Optuna/Kernel Tuner/TVM (offline search) and HAQ (learned) — same
three components: search space (NMS variant, confidence threshold),
tuning signal (measured bottleneck state), constrained objective
(minimize latency, bounded accuracy loss). Distinction from that
lineage: HAQ tunes precision itself; Kernel Tuner/TVM tune kernel
config; Bayesian Bits tunes bit-width. This autotuner tunes
**downstream pipeline configuration**, treating backbone precision
as exogenous — deliberately, to avoid collapsing into the
already-considered bandit-for-kernel-selection design.

```python
# src/autotuner/rule_based.py
def route(backbone_precision: str, current_bottleneck: str,
          nms_share_pct: float, faster_nms: str) -> dict:
    """Closed-form dispatch, built directly from Observations E1-E3.
    Same decision table structure applied per config — thresholds
    may need per-config calibration if E1-E3 magnitudes differ."""
    config = {"nms_variant": "cpu", "confidence_threshold": 0.5}
    if backbone_precision == "fp4" and current_bottleneck == "head_nms":
        config["nms_variant"] = faster_nms  # calibrated per config (was "gpu")
    if backbone_precision == "fp4" and nms_share_pct > 35.0:
        config["confidence_threshold"] = 0.7
    return config
```

**Correction (2026-11-16, Sameer: "Option 2"):** the placement move goes to the
NMS placement that calibration profiling measured as faster for that config,
not always to GPU. PP KITTI calibration found CPU NMS faster at every tier
(GPU +0.8-1.7% of the frame; INT8 tie), so there the rule makes no placement
move. Uncalibrated configs must be calibrated before the rule runs on them.

This is a target configuration, not permission to apply two actions at once.
For matched controller comparisons, move toward it with one eligible supported
knob-setting action per decision (placement first, then threshold; otherwise
hold). Apply the same calibrated safety filter as the learner. The corrected
35% comparison uses percentage units and 0.7 belongs to the common action set;
the older 0.35/0.6 sketch was inconsistent with those definitions.

**Evaluation:** no-autotuner vs. rule-based, at each precision tier,
each config. Report latency, accuracy delta, deadline-compliance
(assume 100ms / 10Hz).

## Tabular Q-Learning Autotuner (Committed — Robustness Is Not Optional)

**Formulation correction, 2026-09-23 (design only).** TQL remains a
committed non-neural RL controller. The conventional Q-table is the discrete
baseline; the kernel version is more precisely nonparametric Q-value
approximation. Existing labels remain for continuity. The old immediate-reward
average omitted next-state bootstrapping and is superseded here. We claim no
new Q-learning rule or convergence theorem; bounded memory and approximate
states do not inherit classical tabular guarantees.

**Falsifiable contribution:** does bottleneck-conditioned kernel Q-learning
reduce the hindsight-reference gap relative to rule-based and discrete-table
Q-learning under matched accuracy constraints, and retain that advantage on
unseen detector/dataset configurations? The contribution sought is this control
formulation and evaluation, not kernel weighting itself. See
[the focused literature review](proposal/LEARNING_REVIEW.md). This corrects the
committed design: no new detector, neural model, action family, or figure.

### State, transitions, and sequential justification

A decision occurs before the current frame's postprocessing. State contains:
fixed episode precision; **previous completed frame** stage timings and dominant
stage; current occupied-pillar/voxel count already available from preprocessing;
and current configuration c=(NMS placement, confidence threshold). Never use
the current frame's eventual latency or ground-truth labels to select its action.
First-frame timing features use a documented calibration initialization.
Include feature acquisition, decisions, updates, inference, and real switching
costs in total controller latency.

Use one-hot precision/bottleneck categories, not an arbitrary precision ordinal.
Standardize continuous features with training-only statistics, frozen at
evaluation and transfer. The table baseline buckets the same information.

The existing five actions remain:
~~~
set NMS=CPU; set NMS=GPU; set threshold=0.3; set threshold=0.5; set threshold=0.7
~~~
Each sets **one** knob and preserves the other: c_next=apply(c,action).
Setting a knob to its existing value holds the configuration. Changing both
knobs may require two decisions. This is the existing action design's sequential
coupling, not a claim that detector outputs change the physical scene.
Measure actual switching/handoff costs; do not invent penalties, queues, or
delays to make RL beneficial. Report the one-knob restriction as a limitation.

Next state is formed when the next workload context arrives, with the retained
configuration and completed timings. Precision is exogenous and fixed within
an episode; reset, split boundary, or precision change terminates it without
bootstrapping. Fixed/shuffled KITTI object-detection frames form **ordered
workloads, not verified driving sequences**. Actual temporal replay claims need
verified sequence data. These features are a partial observation, not a proven
Markov state.

Provisional gamma=0.9 weights roughly ten future decisions; the rationale is
short-horizon configuration persistence, not a vehicle-control horizon.
Use alpha=0.1 for both learners. Within the existing sensitivity evaluation,
compare gamma=0 against 0.9 with other settings fixed, and alpha in
{0.05,0.1,0.2} using training/validation only. Gamma=0 is the myopic
immediate-reward diagnostic. Persistence does not prove useful long-horizon
credit assignment: if measured costs are negligible and greedy actions suffice,
report that outcome rather than manufacturing an RL advantage.
Record gamma, alpha, episode ordering, and all support/quality-lookup settings
in run metadata alongside the existing ResultRows; do not conflate diagnostics
that differ in these settings.

### Reward, safety, and unavailable online accuracy

AP/mAP is a dataset-level metric, not a per-frame online observation.
Build a quality/safety lookup on training/calibration data using native accuracy
for each precision/configuration (and only predefined workload bins with enough
samples). Estimated_drop_pp is nonnegative AP/mAP percentage-point loss relative
to the same-precision fixed configuration. Report native precision loss versus
FP16 separately so the controller cannot hide it. Freeze the lookup before
evaluation; test labels never enter action selection or updates.

Retain the original latency/penalty scales, with explicit estimated quality:
~~~
r = -total_latency_ms
if estimated_drop_pp >= 1.0: r -= 50 * estimated_drop_pp
if total_latency_ms > 100: r -= 100
~~~
Eligibility requires calibrated drop <1.0 pp and predicted latency <=100 ms.
This is an empirical filter, **not a safety guarantee**. If no supported eligible
action exists, use a documented validated fixed fallback and log the event;
do not claim it will satisfy constraints on an unseen workload.

Evaluate true policy accuracy afterward on predefined held-out groups/full
splits. Report latency violations per frame and accuracy violations per labeled
evaluation group, with denominators; never invent per-frame AP. Nonzero
violations trigger investigation. True zero-shot transfer freezes the Tier-1
quality lookup as well as the learner; unknown target-domain quality is a
limitation, not permission to use Tier-2 labels to repair the policy.

### Bootstrapped kernel Q-learning (pseudocode, not implementation)

Memory contains real transitions (s,a,r,s_next,terminal) and TD-updated scalar
values q_i, FIFO-capped initially at 10,000. Query up to k same-action nearby
records with normalized Gaussian distance weights:
~~~
Q_hat(s,a) = sum_i w_i*q_i / sum_i w_i
w_i = exp(-distance(s,s_i)**2 / (2*sigma**2))
y = r                                  if terminal
y = r + gamma*max_b Q_old(s_next,b)      otherwise
q_new = Q_old(s,a) + alpha*(y-Q_old(s,a))
append_fifo(s,a,r,s_next,terminal,q_new)
~~~
The maximum is over supported eligible next actions. Query the pre-update
memory to form targets; no recursively evaluated lookahead. Use stable
normalization. Kernel weights are deterministic, not trained neural parameters.
Storing only r_i would reproduce the old reward-only estimator, not this update.
At gamma=0, use y=r directly without querying next-state values.

Initialize supported values/coverage offline from training-only calibration,
with documented priors. Fix a training-selected support radius; an empty or
distant neighborhood returns "unsupported," not optimistic zero (rewards are
negative). Defer unsupported nonterminal TD targets until offline coverage is
repaired; do not silently label them terminal or invent zero future value.
During online operation, abstain to the fixed fallback and log unsupported
transitions. Both learners receive the same data and exploration budget.

Epsilon-greedy selection (initial epsilon=0.05) only uses supported eligible
actions. Online adaptation uses the frozen quality lookup, never held-out
labels. **Zero-shot transfer is a separate frozen-policy evaluation:** freeze
Q memory, scaling, safety lookup, and hyperparameters; disable exploration and
updates. Later target-domain adaptation, if reported, is not zero-shot.

KD-tree rebuilding (initially every 100 observations), pending-buffer searches,
and TD updates must be timed. Sub-millisecond overhead is a target, not a fact.
This approximate kernel TD design is not a reproduction of the complete
Ormoneit--Sen algorithm and inherits no convergence proof from it.

### Matched reference and fair comparisons

The five actions connect six joint settings (two placements x three thresholds).
For the same ordered workload, enumerate feasible transitions and compute a
finite-horizon discounted hindsight reference by backward dynamic programming,
using the same action restrictions and measured configuration/transition costs.
The reference shares the frozen quality proxy used for reward; true native
accuracy is evaluated separately for every policy. If hardware history is not
represented in that model, label it a model-based reference, not a rigorous
physical-system ceiling. Immediate best-action enumeration is only a myopic
diagnostic, not a sequential oracle.

Report return differences and gap closure relative to the fixed baseline:
(G_ref-G_policy)/(G_ref-G_fixed), only when the denominator is positive and
non-negligible. Otherwise report the raw gap and mark the ratio undefined.
Do not divide blindly by a possibly negative oracle return. Existing T3/T4 and
F4/F5 accommodate these checks; no new figure or experiment family is added.

**Robustness requirements — all committed, all reported:**

1. **Multi-seed evaluation.** Train/evaluate with ≥5 random seeds
   (exploration randomness, frame-order randomness). Report mean±std
   for every metric, not a single run. Preserve within-sequence order for
   verified temporal data; randomize episode order, not causal transitions.
2. **Held-out train/eval split.** Pretrain the memory on one subset of
   sweep frames/sequences; evaluate online performance on a disjoint,
   unseen subset. Never report performance on frames the memory was
   pretrained on.
3. **Hyperparameter sensitivity.** Sweep kernel bandwidth `sigma`,
   neighbor count `k`, and exploration rate `epsilon` across a small
   grid (e.g., sigma ∈ {0.5, 1.0, 2.0}, k ∈ {10, 25, 50}, epsilon ∈
   {0.02, 0.05, 0.1}); show performance isn't fragile to the choice.
   Report as a small table, not just the chosen defaults.
4. **Safety-violation count.** During online deployment, count how
   many times an executed action actually violated a hard constraint
   despite being drawn from the "safe" set (offline labels can be
   imperfect on new frames). Report the raw count. Target ~0.
5. **Oracle-gap comparison.** Report how close the autotuner's
   cumulative discounted reward gets to the matched hindsight sequence
   reference above, disclosing transition-model assumptions and mismatch.
6. **Cross-config zero-shot transfer test.** Pretrain the memory on
   Config 1 (PointPillars/KITTI) only. Evaluate it, without any
   retraining, on Config 2a (SECOND/KITTI), Config 2b
   (PointPillars/nuScenes), and **Config 2c (DSVT/KITTI — the
   hardest transfer case, since the state features were shaped by
   observing a CNN backbone's latency profile and DSVT's transformer
   backbone may have a qualitatively different latency/precision
   relationship)**. Report whether performance holds, degrades
   gracefully, or fails outright for each — the CNN-to-transformer
   transfer result is the most informative of the three, whichever
   way it goes.
7. **Convergence / estimate-stability speed.** For a fixed set of
   representative states, track `estimate_Q(s,a,D,...)` after every
   M new observations are added to the memory (e.g. M=25) and report
   how quickly the estimate stabilizes (variance across successive
   checkpoints drops below a small tolerance). This is what turns
   "adapts quickly" into a measurement, not a promise. Nearby observations
   may help or introduce bias. The earlier 1/alpha argument is not a
   convergence bound for bootstrapped Q-learning; report instability too.

**Evaluation (all committed):** no-autotuner / rule-based / kernel-
weighted tabular Q-learning, per config, per precision tier, with
all seven robustness points above reported for the Q-learning
condition specifically.

## Real-Time Replay Validation (Toward Closed-Loop Relevance)

**Why this exists:** every experiment so far — Phase B's characterization,
Phase C's autotuner comparisons — runs in *batch mode*: pull a frame,
process it, measure it, move to the next, regardless of how long it
took. The 100ms/10Hz deadline exists only as a penalty term in the
reward function. This is a legitimate, controlled way to measure
latency/accuracy/energy, but it is offline/logged evaluation, not a
demonstration that the autotuner helps in a system where a missed
deadline has a real consequence. This section closes that gap
without requiring a robot or simulator — the minimum viable step
toward closed-loop relevance, specifically aimed at making the
IROS submission's evidence stronger than pure characterization.

**What changes:** frames are paced at the dataset's native sensor
rate (10Hz) in real wall-clock time via an async producer/consumer
harness, instead of processed back-to-back. If the pipeline is still
busy with frame *t* when frame *t+1* arrives, frame *t+1* is
**dropped**, not queued — this is what "missing the deadline" means
for a real perception system, and it is a genuinely different,
stronger evaluation signal than a latency number in a CSV.

```python
# src/pipeline/replay_harness.py — sketch, not literal signatures
import asyncio, time

async def frame_source(sequence, period_s=0.1, queue=None):
    """Pushes frames onto the queue at the native sensor rate,
    independent of whether the consumer has finished the previous one."""
    next_tick = time.perf_counter()
    for frame in sequence:
        await queue.put((frame, next_tick))
        next_tick += period_s
        await asyncio.sleep(max(0, next_tick - time.perf_counter()))

async def pipeline_consumer(queue, config, autotuner, results):
    while True:
        frame, arrival_deadline = await queue.get()
        now = time.perf_counter()
        if now > arrival_deadline + period_s:
            # pipeline was still busy when this frame's slot passed —
            # count as DROPPED, do not process it late
            results.log_dropped(frame, config, autotuner.mode)
            continue
        result = await run_pipeline_async(frame, config, autotuner)
        results.log_result(result, on_time=(time.perf_counter() <= arrival_deadline + period_s))
```

**Metric — frame-drop rate:**
```python
frame_drop_rate = n_dropped_frames / n_total_frames
# Reported per config, per precision tier, per autotuner mode.
# This is the primary new evidence for real-world applicability —
# more legible to a robotics audience than a latency-in-ms table,
# because it's the thing that actually degrades map/tracking
# continuity in a deployed system.
```

**Validation requirement (this is the real risk — treat it as
seriously as any Observation threshold):** before trusting any
frame-drop numbers, confirm the drop-detection logic against a
deliberately-slow synthetic config (e.g., an artificially delayed
pipeline stage) and verify it reports the expected drop rate. Do
not report frame-drop results until this sanity check passes —
an incorrectly wired async harness can silently absorb GPU queueing
latency (undercounting drops) or misfire on normal jitter
(overcounting drops), and either failure mode would invalidate the
headline IROS-facing result.

**Evaluation:** re-run the Phase C autotuner comparison (no-
autotuner / rule-based / plain-EMA-TQL / kernel-TQL / oracle) through
the replay harness, on Config 1 (PointPillars/KITTI) at minimum
(extend to Configs 2a/2b if time allows after Config 1 is validated).
This is an *additional* final pass layered on top of the batch-mode
results, not a replacement — batch mode remains the correct
methodology for the controlled per-stage/per-tier characterization
in Observations E1–E4.

**Pre-declared target:** kernel-weighted TQL reduces frame-drop rate
by ≥50% relative to no-autotuner, at FP4, under real-time replay.
Report honestly if this isn't met — same discipline as every other
target in this project.

**Time-boxed scope (do not let this expand past ~1 week):**
```
1-2 days: build and unit-test the async producer/consumer harness
1-2 days: re-run Phase C's already-designed comparisons through it
1-2 days: validate drop-detection against the synthetic-slow-config
          sanity check before trusting any reported number
```
If the async harness introduces bugs that can't be resolved within
this budget, fall back to reporting batch-mode results only and
note the replay validation as future work — do not let this displace
committed Phase B/C scope.

## Result Schema

```python
@dataclass
class ResultRow:
    experiment: str            # pilot, stage_ablation, precision_sweep,
                                # autotuner_eval, rl_eval, rl_transfer,
                                # realtime_replay
    evaluation_mode: str         # batch, replay — never conflate the two;
                                  # batch is for Observations E1-E4, replay
                                  # is the closed-loop-relevance validation
    pipeline: str                # pointpillars, second, dsvt (centerpoint: stretch only)
    dataset: str                  # kitti, nuscenes
    backbone_precision: str       # fp16, bf16, fp8, int8, fp4
    stage: str | None             # pillarize, pfn, backbone, head_nms, None=full
    autotuner_mode: str         # none, uniform_only, rule_based,
                                  # ema_tabular, kernel_tabular, oracle,
                                  # openpcdet_default, tensorrt_default
    nms_variant: str | None
    confidence_threshold: float | None

    # Detection quality — dataset-native
    map_metric: float              # KITTI mAP_3d or nuScenes mAP, per protocol
    nds: float | None              # nuScenes only
    recall: float
    specificity: float
    fppi: float
    lamr: float

    # Hardware
    stage_latency_ms: float | None
    total_latency_ms: float
    latency_p95_ms: float
    frame_drop_rate: float | None   # replay evaluation only
    gpu_energy_mj: float
    cpu_energy_uj: float | None
    peak_memory_mb: float

    # HPC counters (perf / ncu, where applicable)
    cache_miss_rate: float | None
    ipc: float | None
    sm_throughput_pct: float | None
    dram_throughput_pct: float | None
    roofline_bound: str | None     # compute, memory

    # Derived
    time_share_pct: float | None
    amdahl_predicted_speedup: float | None
    measured_speedup: float | None

    # RL-specific (rl_eval / rl_transfer rows only)
    seed: int | None
    train_config: str | None       # which config the memory was pretrained on
    eval_config: str | None        # which config it's being evaluated on (transfer test)
    safety_violations: int | None
    oracle_gap_pct: float | None
    sigma: float | None             # kernel bandwidth
    k_neighbors: int | None
    epsilon: float | None
    memory_size: int | None         # buffer size at time of this observation
    convergence_checkpoint: int | None  # which M-step checkpoint (robustness pt. 7)
    estimate_variance: float | None     # Q_hat variance at this checkpoint
```

## Compute Resources

Local only — RTX 5080 (Blackwell, GB203, 16GB GDDR7, sm_120) + AMD Ryzen 7
9800X3D. No ACCESS or NRP allocation requested. Current proposal budget:
approximately 70 study reservation hours plus the unchanged 27.92-hour DSVT training allowance (100-hour rounded combined envelope), based on the pilot and explicit planned
workloads. See proposal/EVALUATION_BUDGET.md for formulas, contingency, replay
wall-time accounting, and exclusions. This is not actual GPU usage.

## Report Structure

Target ≤10 pages + references, ACM conference template.

```
§1 Introduction — the gap: quantizing a detector backbone doesn't
   guarantee the pipeline gets faster, and it's untested whether
   that holds across architectures/datasets. Cite the gap table.
§2 Background — Blackwell FP4/NVFP4, Amdahl's Law, prior adaptive
   quantization-aware routing (learned, edge/LLM-focused), prior
   autotuning lineage (HAQ/Kernel Tuner/TVM/Bayesian Bits), prior
   heuristic robot reconfiguration (ReSPEC and others)
§3 Methodology — 4 configs (incl. CNN-vs-transformer architecture
   class), stage-ablation, HPC tooling (perf/ncu)
§4 Characterization Results — Observations E1–E4, per config (F1,
   F2, T1, T2), HPC-counter explanation of E1 (T5)
§5 Baselines and Autotuner Evaluation — internal/external baselines,
   pre-declared targets, Rule-Based Autotuner design + evaluation (T3)
§6 Tabular Q-Learning Autotuner — kernel-weighted design, all 7
   robustness results (F3, F4, T4) including plain-EMA ablation
   comparison, cross-config transfer test
§7 Real-Time Replay Validation — frame-drop rate under live sequence
   pacing, the closed-loop-relevance evidence (F3 extended, T6) —
   this is the section to lead with for an IROS-facing framing
§8 Discussion & Future Work
§9 Conclusion
```
