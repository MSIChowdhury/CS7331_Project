# BMQ — Study Methodology

Formal title: Bottleneck Migration Under Backbone Quantization in
LiDAR 3D Object Detection Pipelines on Blackwell GPUs

Read this before implementing any phase. This is the design spec;
`AGENTS.md` has the operating rules and hard limits, including
**Scope Discipline** — before spec'ing out any new technique,
signal, or config in this file, that section's 4-point check applies.
This file's own history (see `docs/STATUS.md` Decisions Log) is the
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
compute capability 12.0 (sm_120); the earlier sm_100 references below are
stale. Phase 0 uses the same TensorRT backend in both precision conditions,
changes only `backbone_2d`, and keeps PFN/head FP32 and OpenPCDet GPU NMS
fixed. Native INT8 layer coverage is recorded; a purely floating-point
fallback is rejected. CUDA events are accompanied by synchronized wall
timing to include CPU preprocessing and transfers. Stage ablation deltas
are marginal contributions, not necessarily an additive decomposition.
Head+NMS is measured as a group, with a separate isolated postprocessing
measurement; neither should be misreported as pure NMS kernel time.
The executable compute estimate uses full-pipeline time and explicitly
counts all five full/ablation conditions plus warmups before applying 2.5x
padding; the original rough formula below omits these factors. See
`experiments/phase_0_pilot/README.md` for the implemented protocol.

**Goal:** one real measured result, one compute-hour estimate for
the proposal's required resource statement, and one literature-gap
table. Deliberately narrow — not a preview of the full 3-config study.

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

**Predicted direction, and why:** pillarization and NMS don't touch
the backbone's weights — their absolute latency is structurally
invariant to backbone precision. Only PFN and backbone can actually
get faster when the backbone is quantized. So if the backbone speeds
up and the invariant stages don't move, the invariant stages become
a *larger share of a smaller total* — arithmetic, not a claim about
neural networks specifically.

**Expected outcome:** pillarization + NMS combined share rises
measurably between FP16 and INT8 (e.g., ~20%→35-40% would be a
clean, informative result).

**Two outcomes, both useful — pre-declare this so neither reads as a
failure after the fact:**
- Share grows as predicted: confirms the core premise at n=2
  precision points, motivates the full 3-config, 6-tier study.
- Backbone's measured INT8 speedup is smaller than naive FLOPs-based
  expectation: also useful — means the backbone was never as
  dominant a cost as assumed, an even stronger motivator, and ties
  directly into Observation E1 later.

Template for the proposal: *"We expect quantizing the backbone to
reduce its own latency substantially, but because pillarization and
NMS costs are structurally invariant to backbone precision, we
expect their combined share of total pipeline time to grow from
approximately X% to Y% between FP16 and INT8 — demonstrating that
precision-focused optimization alone yields diminishing end-to-end
returns as the pipeline's other stages become the limiting factor."*
Fill in X/Y once the pilot runs.

**Compute-hour estimate (required by the proposal's Computing
Resources section):**
```python
# From the pilot's measured per-frame latency at each stage/precision:
seconds_per_frame_avg = mean(pilot_latencies)  # across stages, FP16+INT8
frames_per_config = 500  # sweep set size, per config
configs = 4              # PointPillars/KITTI, CenterPoint/KITTI,
                          # PointPillars/nuScenes, DSVT/KITTI
precision_tiers = 6
repeats_for_measurement_stability = 100  # cudaEvent_t measurement runs

# Rough extrapolation — pad by 2-3x for accuracy-eval passes (full val
# split, not just the sweep set), autotuner training/eval passes, and
# perf/ncu profiling overhead (both add real wall-clock time on top
# of the raw pipeline runs)
estimated_gpu_hours = (
    seconds_per_frame_avg * frames_per_config * configs
    * precision_tiers * repeats_for_measurement_stability
) / 3600 * 2.5  # padding factor
```
Report the resulting number directly in the proposal: *"This project
uses local compute resources only — an RTX 5080 (Blackwell, GB203,
16GB GDDR7) and AMD Ryzen 9 9800X3D workstation. No ACCESS or NRP
allocation is requested. Based on Phase 0 pilot measurements, we
estimate approximately N GPU-hours for the complete study."*

**Outputs:**
- `results/figures/pilot_stage_share.pdf` — stacked bar, FP16 vs.
  INT8, 4 stages each. Informal, proposal-only — **not** F1.
- Literature-gap table (zero additional experiments):

| Prior work | Mechanism | Domain | What's missing |
|---|---|---|---|
| ReSPEC, pavement-robot reconfiguration, cable-robot heuristic control | Heuristic/rule-based reconfiguration | General robotics | Not triggered by measured quantization-induced bottleneck migration |
| Scalable HW acceleration of NMS (block-NMS, AHSA) | NMS-specific speedup | ASIC/hardware design | Not tied to backbone precision as a trigger condition |
| QuantPipe, QPART, "Unified Resource-Aware Framework" | Learned/trained adaptive quantization-aware routing | Edge inference, LLMs, MoE | Learned (not simple/interpretable); not robotics LiDAR detection |
| HAQ, Kernel Tuner/TVM/Ansor, Bayesian Bits | Autotuning: precision (HAQ), kernel config (Kernel Tuner/TVM), bit-width (Bayesian Bits) | Generic ML/HPC | None tune *downstream pipeline config reactively to* precision |
| ReSPEC (RL vs. heuristic comparison) | RL beats heuristic for sensor reconfiguration | Multispectral sensing | Different domain; doesn't test cross-architecture/cross-dataset transfer |
| **This project** | **Bottleneck migration measured across 3 pipeline×dataset configs, then rule-based + validated tabular Q-learning autotuning, with cross-config transfer testing** | **LiDAR 3D detection (PointPillars, CenterPoint; KITTI, nuScenes)** | — |

**Proposal drafting:** write `proposal/proposal.tex` — **1-2 pages**,
sections: Problem/Goals, Methodology, Experimental Setup, Computing
Resources (per the course description, not a fixed page-count/font
spec beyond "1-2 pages"). Use the pilot's stage-share number, the
compute-hour estimate, and the gap table.

**Gate: do not proceed to Phase A until the proposal is submitted.**

---

## Plan (Phase A Onward)

Quantize each pipeline's precision-adjustable backbone across six
precision tiers, across four committed pipeline×dataset
configurations, on one GPU. At each tier/config, measure every
stage's real latency and energy independently (stage ablation). Test
whether Amdahl's Law predicts end-to-end speedup, whether the
bottleneck's identity changes, whether NMS's cost share grows while
its absolute cost doesn't — and whether all of this holds
consistently across a different CNN backbone density (CenterPoint's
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

**One GPU throughout: RTX 5080 (Blackwell, sm_100).** Multiplicity
comes from pipeline × dataset combinations, not hardware platforms.

**The claim is backbone-architecture-agnostic, not CNN-specific.**
The Amdahl's-Law/bottleneck-migration argument only requires that
some stage is precision-adjustable and some other stages
(voxelization/pillarization, NMS) are structurally invariant to that
precision — nothing about the argument depends on the adjustable
stage being a CNN. Wherever this file previously said "2D CNN
backbone," read it as "the pipeline's precision-adjustable feature-
extraction backbone" — CNN for two of the four committed configs,
transformer for the third control.

| Config | Pipeline | Dataset | Role | Depth |
|---|---|---|---|---|
| 1 (deep-dive) | **PointPillars** (dense 2D CNN backbone) | **KITTI** | Primary — full development happens here | Full 6-tier sweep, full stage ablation, Observations E1–E4, full rule-based + Q-learning autotuner development and robustness validation |
| 2 (pipeline control) | **CenterPoint** (sparse CNN backbone, via OpenPCDet) | **KITTI** | Tests whether findings depend on dense-vs-sparse *CNN* backbone architecture | Full 6-tier sweep, stage ablation, Observations E1–E4, autotuner cross-config transfer eval (no retraining) |
| 2 (dataset control) | **PointPillars** | **nuScenes** (32-beam, denser/different point distribution) | Tests whether findings depend on sensor/dataset characteristics | Same as above |
| 2 (architecture-class control) | **DSVT** (Dynamic Sparse Voxel Transformer, via OpenPCDet) | **KITTI** | Tests whether findings depend on the backbone being a CNN *at all* — the strongest generalization test, CNN vs. transformer | Same as above |
| stretch | CenterPoint | nuScenes | Joint pipeline+dataset cell — only if Configs 1–2 are fully complete | Same, if attempted |
| stretch (optional) | DSVT | nuScenes | Joint architecture-class+dataset cell | Same, if time remains after the above |

**Why three controls, each isolating one dimension:** CenterPoint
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

Six points, backbone only, applied identically across all 4 configs:
`FP16 → BF16 → FP8 → INT8 → FP4 → INT4`. Use Blackwell-native
NVFP4/MXFP4 where kernel support allows; fall back to fake-quant
otherwise. Record which path was used per measurement, per config.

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
| **E4** | Findings are consistent across CNN density (sparse vs. dense), dataset (KITTI vs. nuScenes), **and backbone architecture class (CNN vs. transformer)** | Compare E1–E3 results across Configs 1, 2a (CenterPoint), 2b (nuScenes), 2c (DSVT) | report per-config, don't assume consistency — the CNN-vs-transformer comparison (Config 1 vs. 2c) is the strongest test of whether this is a general pipeline property or a CNN-specific one | Cross-config synthesis |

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

| Baseline | Role | What it tests |
|---|---|---|
| No-autotuner (fixed CPU NMS, threshold=0.5, any precision) | Floor | Does reacting to bottleneck migration matter at all? |
| Uniform-precision-only (precision varies, no downstream reconfiguration) | Floor | Isolates the autotuner's contribution from the precision sweep's own effect |
| Rule-based autotuner | Proposed (simple) | The baseline the kernel-weighted TQL (Tabular Q-Learning — a reinforcement learning technique, full formulation in "Tabular Q-Learning Autotuner" below) needs to beat to justify its added complexity |
| Plain hash-table EMA Q-learning (pre-upgrade design, kept as an ablation — see snippet below) | Proposed (ablation) | Tests whether the kernel-weighted upgrade (see "Tabular Q-Learning Autotuner" below) was actually worth building, not just assumed to be |
| Kernel-weighted tabular Q-learning (TQL) | Proposed (full) | The main contribution |
| Oracle (brute-force best action per frame) | Ceiling | Not something to beat — bounds how much room remains (robustness pt. 5) |

**Plain-EMA baseline, kept runnable exactly as originally designed**
(bucketed state, not the kernel-weighted continuous-feature version):
```python
# Internal ablation only — NOT the committed design, kept specifically
# to prove the kernel-weighted upgrade was worth it.
state_bucketed = (backbone_precision, bucket(stage_latency_pillarize),
                   bucket(stage_latency_pfn), bucket(stage_latency_backbone),
                   bucket(stage_latency_head_nms), current_bottleneck,
                   bucket(num_occupied_pillars), nms_variant, confidence_threshold)
Q[state_bucketed, action] += alpha * (reward - Q[state_bucketed, action])
# alpha swept same as the kernel-weighted version's sigma/k/epsilon grid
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
          nms_share_pct: float) -> dict:
    """Closed-form dispatch, built directly from Observations E1-E3.
    Same decision table structure applied per config — thresholds
    may need per-config calibration if E1-E3 magnitudes differ."""
    config = {"nms_variant": "cpu", "confidence_threshold": 0.5}
    if backbone_precision in ("fp4", "int4") and current_bottleneck == "head_nms":
        config["nms_variant"] = "gpu"
    if backbone_precision in ("fp4", "int4") and nms_share_pct > 0.35:
        config["confidence_threshold"] = 0.6
    return config
```

**Evaluation:** no-autotuner vs. rule-based, at each precision tier,
each config. Report latency, accuracy delta, deadline-compliance
(assume 100ms / 10Hz).

## Tabular Q-Learning Autotuner (Committed — Robustness Is Not Optional)

**This IS reinforcement learning (RL).** Tabular Q-Learning (TQL,
the abbreviation used throughout this file from here on) is a
classical reinforcement learning algorithm — the autotuner learns,
through trial-and-error interaction with the pipeline and a reward
signal (defined below), which action is best in which situation,
purely from experience. That trial-and-error-guided-by-reward
structure is the defining property of reinforcement learning. Being
explicit about this matters because this project deliberately does
NOT use **deep** RL (a neural-network-based policy trained via
gradient descent) — it uses RL, just the lightweight, tabular kind.
Do not read "tabular" as "not RL" — it is RL; "tabular" describes
*how* the Q-values are represented and estimated, not whether
reinforcement learning is happening.

**Kernel-weighted, instance-based — not a plain hash-table EMA, and
not a neural network.** No weights, no gradient descent, no loss
minimized via backprop. This is classical instance-based/lazy RL
(locally weighted value estimation — Atkeson, Moore & Schaal 1997;
kernel-based RL — Ormoneit & Sen 2002): store real observations,
estimate a Q-value at decision time by kernel-weighting the nearest
stored observations in continuous state space. "Learning" is simply
the memory growing; a new observation in a *nearby* state
immediately improves estimates for similar states, without needing
~10 repeats of the *exact same* discretized state (the limitation of
a plain EMA table). Online, pretrained offline first to avoid unsafe
cold-start exploration on live data.

**State — two representations, kept side by side:**
```python
# Discretized (for reporting/interpretability, e.g. Observation tables)
state_bucketed = (
    backbone_precision, bucket(stage_latency_pillarize),
    bucket(stage_latency_pfn), bucket(stage_latency_backbone),
    bucket(stage_latency_head_nms), current_bottleneck,
    bucket(num_occupied_pillars), nms_variant, confidence_threshold,
)

# Continuous feature vector (for kernel distance — what the
# autotuner actually uses to estimate Q-values)
state_features = np.array([
    precision_ordinal,           # 0-5, FP16..INT4
    stage_latency_pillarize_ms, stage_latency_pfn_ms,
    stage_latency_backbone_ms, stage_latency_head_nms_ms,
    bottleneck_onehot,           # 4-dim
    num_occupied_pillars,
    nms_variant_binary, confidence_threshold,
])
```

**Action space** (unchanged, 5 discrete choices):
```python
actions = [
    ("nms_variant", "cpu"), ("nms_variant", "gpu"),
    ("confidence_threshold", 0.3), ("confidence_threshold", 0.5),
    ("confidence_threshold", 0.7),
]
```

**Reward** (unchanged):
```python
def reward(latency_ms, map_delta, budget_ms=100):
    r = -latency_ms
    if abs(map_delta) > 1.0: r -= 50 * abs(map_delta)
    if latency_ms > budget_ms: r -= 100
    return r
```

**Memory and kernel-weighted estimation:**
```python
# Bounded memory: D = {(state_features_i, action_i, reward_i)}
# FIFO-capped (e.g. max_size=10,000) so query cost stays bounded
# as deployment continues over long sessions.

def estimate_Q(s, a, D, k=25, sigma=1.0):
    """
    Kernel-weighted (Gaussian/RBF) average over the k nearest stored
    observations that used action a:

        Q_hat(s,a) = sum_i w_i * r_i / sum_i w_i
        w_i = exp( -||s - s_i||^2 / (2 * sigma^2) )

    over i in kNN(s, a, k) — the k nearest stored (state, reward)
    pairs, restricted to observations where action == a.
    """
    candidates = [(s_i, r_i) for (s_i, a_i, r_i) in D if a_i == a]
    if len(candidates) < k:
        return 0.0 if len(candidates) == 0 else weighted_avg(s, candidates, sigma)
    nearest = k_nearest_neighbors(s, candidates, k)  # KD-tree query
    return weighted_avg(s, nearest, sigma)
```

**Real-time cost check:** a KD-tree query over a capped buffer
(≤10,000 points, ~9-dim feature space) is sub-millisecond — the
KD-tree is rebuilt periodically (e.g. every 100 new observations,
not every frame) with new arrivals brute-force-searched against a
small pending buffer in the interim, a standard pattern for online
nearest-neighbor use. This stays comfortably inside the 100ms frame
budget, same conclusion as the plain-table version, now with actual
generalization instead of exact-match lookup.

**Safe online deployment (structure unchanged, estimation upgraded):**
```python
epsilon = 0.05
if random() < epsilon:
    action = random_choice(safe_actions(state))  # excludes anything
                                                    # offline data flagged
                                                    # as constraint-violating
else:
    action = argmax_a estimate_Q(state_features, a, D, k, sigma)
observed_reward = execute_and_measure(action)
D.append((state_features, action, observed_reward))  # FIFO-capped
```

**Robustness requirements — all committed, all reported:**

1. **Multi-seed evaluation.** Train/evaluate with ≥5 random seeds
   (exploration randomness, frame-order randomness). Report mean±std
   for every metric, not a single run.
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
   cumulative reward gets to the best achievable per-frame
   configuration (brute-force over the 5 actions on the eval set).
6. **Cross-config zero-shot transfer test.** Pretrain the memory on
   Config 1 (PointPillars/KITTI) only. Evaluate it, without any
   retraining, on Config 2a (CenterPoint/KITTI), Config 2b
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
   "adapts quickly" from a theoretical claim (per the 1/alpha
   argument for the plain-table version) into a measured number for
   the kernel-weighted version specifically — expected to be *faster*
   than the plain-table's ~10-revisits-of-the-exact-state bound,
   since nearby observations now contribute immediately, not just
   exact repeats.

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
    pipeline: str                # pointpillars, centerpoint, dsvt
    dataset: str                  # kitti, nuscenes
    backbone_precision: str       # fp16, bf16, fp8, int8, fp4, int4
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

Local only — RTX 5080 (Blackwell, GB203, 16GB GDDR7) + AMD Ryzen 9
9800X3D. No ACCESS or NRP allocation requested. Estimated GPU-hours
computed from Phase 0 pilot extrapolation (see Phase 0 section) —
fill in the actual number in `docs/STATUS.md` once Phase 0 completes,
and carry it into the proposal.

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
