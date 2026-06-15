# CLAUDE.md — APOLLO Project
## Autonomous Agent Operating Manual for Claude Code

> **THIS FILE IS THE SINGLE SOURCE OF TRUTH.**
> Read this entire file before taking any action.
> Rewrite the relevant sections after EVERY action.
> Commit and push to GitHub after EVERY action.
> These three rules are NON-NEGOTIABLE and override everything else.

---

## ⚡ The Three Commandments

### Commandment 1: Docker First, Always
- Every piece of code, every experiment, every script runs INSIDE
  the Docker container. No exceptions.
- Never install packages on the host.
- Never run experiments on the host.
- If a dependency is missing, add it to the Dockerfile and rebuild.
- Container name: `apollo-dev`. Image tag: `apollo:latest`.

### Commandment 2: Update CLAUDE.md After Every Action
After every file creation, code change, or experiment run, update:
- `## Project Status` — what changed and timestamp
- `## Study Findings` — fill in every finding as results arrive
- `## Known Issues & Decisions` — log every decision and breakage

### Commandment 3: Commit and Push After Every Action
```bash
git add -A
git commit -m "<type>(<scope>): <short description>

[status: <current phase>]"
git push origin main
```
Types: `feat`, `fix`, `exp`, `doc`, `refactor`, `chore`, `result`
Never push: raw datasets, model weights >100MB
Always push: all code, configs, scripts, CSVs, figures,
             CLAUDE.md, README.md

---

## 🎯 Project Identity

**Title:**
APOLLO: Adaptive Policy for On-the-fly Layer-Level Optimization —
A Characterization Study and Learned Precision Tuner for CNN-Based
Object Detection on Blackwell GPUs

**The Intellectual Structure (read this before anything else):**
This project has two parts that are inseparable. The first is a
characterization study that measures how FP4/FP8 precision affects
modern CNN-based object detectors on Blackwell GB203, across a full
suite of detection metrics. The study produces three concrete findings.
The second part is APOLLO — a framework proposed as a direct answer
to those three findings. Every APOLLO design decision traces back to
a specific study finding. The study motivates APOLLO. APOLLO validates
that the study findings were actionable.

```
STUDY (§3 of paper)     →  produces  →  THREE FINDINGS
THREE FINDINGS          →  motivate  →  THREE APOLLO DESIGN DECISIONS
THREE APOLLO DECISIONS  →  produce   →  APOLLO FRAMEWORK (§4 of paper)
APOLLO ABLATIONS        →  validate  →  THREE FINDINGS (§5 of paper)
```

This loop is the intellectual core of the project. Never break it.

**Institution:** Texas State University — CS PhD
**Hardware:** RTX 5080 (GB203, Blackwell, sm_100) + Ryzen 9 9800X3D.
Single machine. No cluster.

**Scope Boundary:**
```
COURSE DELIVERABLE (Phases A–C):
  Full characterization study
  Three findings documented with rigorous evidence
  Greedy sensitivity-based assignment (simple tuner, no learned policy)
  Mentioned in course report as APOLLO motivation

PAPER CONTRIBUTION (Phases D–F):
  APOLLO full framework with learned policy
  History encoder and in-context adaptation
  Transfer experiments across architectures
  Full comparison against all baselines
```

**Target Venues:**
```
Primary:   MLSys 2026
Secondary: NeurIPS 2026 (meta-learning / efficient ML angle)
Tertiary:  DATE 2026 (hardware-software co-design)
           CVPR 2026 workshop on Efficient Deep Learning
```

**GitHub:** `https://github.com/MSIChowdhury/CS7331_Project`

---

## 📋 Paper Structure

Every phase maps directly to a paper section.

```
Phase A → §2 Background + §3.1 Methodology + §3.2 Networks & Datasets
Phase B → §3.3 Finding 1: Metric Alignment
          §3.4 Finding 2: FLOPs Proxy Failure on Blackwell FP4
          §3.5 Finding 3: Inter-Layer Sensitivity Interactions
          §3.6 Implications: requirements for an ideal tool
Phase C → Greedy tuner baseline (course deliverable ends here)
Phase D → §4 APOLLO Framework
Phase E → §5 Experiments: APOLLO vs. all baselines + ablations
Phase F → §6 Discussion + §7 Conclusion + full paper assembly
```

**Language Rules:**
```
Study sections:  "We find..."  "We observe..."  "Results show..."
                 "We measure..." "We characterize..."
APOLLO sections: "We propose..." "We design..." "APOLLO addresses..."
Comparisons:     "Under condition X, APOLLO achieves Y% throughput
                  gain within Z mAP constraint" — never bare superlatives
Findings:        Each finding stated as a falsifiable claim with a
                 specific quantitative threshold that confirms or refutes it
```

---

## 🔬 The Three Findings and Their APOLLO Responses

This section is the intellectual spine of the project.
Every experiment, every figure, every ablation connects to this.

---

### Finding 1 → APOLLO Component 1

**Finding 1: mAP alone misses important recall and specificity
degradation patterns under FP4 quantization.**

What we measure: for each layer × precision combination, we report
not just mAP delta but also recall delta, specificity delta, FPPI
increase, and LAMR change. We find that certain layer types — SE
modules, attention necks, detection heads — show recall and
specificity degradation that is not captured by mAP. A network
can maintain its mAP@0.5:0.95 score while showing a 3–5% recall
drop that would be safety-critical in a robotics deployment.

**Falsifiability threshold:** Finding 1 is confirmed if, for at
least one layer type across at least two networks, the recall delta
or specificity delta at FP4 exceeds 1.5× the mAP delta in absolute
terms, meaning mAP understates the true accuracy cost.

**APOLLO Component 1: Multi-Metric Constraint Formulation**
APOLLO enforces constraints on mAP, recall, specificity, and FPPI
simultaneously rather than optimizing a single metric. This is the
direct response to Finding 1. If Finding 1 were not true — if mAP
fully captured all accuracy degradation — this component would be
unnecessary.

```python
# The constraint set APOLLO enforces at each tuning step
constraints = {
    "map_drop_max":          float,  # e.g. 0.5 mAP
    "recall_drop_max":       float,  # e.g. 0.3
    "specificity_drop_max":  float,  # e.g. 0.05
    "fppi_increase_max":     float,  # e.g. 0.1
}
# Constraint violation at any step → rollback that assignment
```

---

### Finding 2 → APOLLO Component 2

**Finding 2: FLOPs is an unreliable proxy for actual throughput
gain from FP4 quantization on Blackwell GB203.**

What we measure: for each layer, we measure both the theoretical
FLOPs-predicted speedup (FP4/FP16 FLOPs ratio) and the actual
measured speedup on RTX 5080. We fit a linear model:
`actual_speedup = f(flops_ratio)` and measure R² and MAE.

Why this happens: FP4 Tensor Core engagement on GB203 has a minimum
arithmetic intensity threshold. Layers below this threshold (memory-
bound depthwise convolutions with small channel counts) do not engage
FP4 Tensor Cores efficiently even though FLOPs analysis suggests they
should benefit from 4× compute throughput. The actual speedup for
these layers is close to 1.0× while FLOPs predicts ~3.5×.

**Falsifiability threshold:** Finding 2 is confirmed if the R²
of the linear FLOPs-to-speedup model is below 0.65, indicating
that FLOPs explains less than 65% of variance in actual speedup.

**APOLLO Component 2: Hardware-in-the-Loop Measurement**
APOLLO measures actual GPU latency and energy at each tuning step
rather than using FLOPs estimates. This adds runtime cost but
eliminates the systematic error from Finding 2. The surrogate model
APOLLO trains learns the true FLOPs-to-speedup relationship on
Blackwell, which is non-linear and threshold-dependent.

---

### Finding 3 → APOLLO Component 3

**Finding 3: Per-layer precision sensitivity is not independent —
quantizing one layer measurably changes the sensitivity profile
of neighboring layers, particularly across residual connections
and feature pyramid fusion points.**

What we measure: after quantizing a layer to FP4, we re-measure
the sensitivity scores of its neighbors and compare to the
original scores measured in isolation. We find that layers
downstream of a quantized layer often show increased sensitivity
— the quantization error from the upstream layer makes downstream
layers more fragile. This interaction effect is strongest across
skip connections and neck fusion operations.

**Falsifiability threshold:** Finding 3 is confirmed if, for at
least 20% of measured layer pairs in residual/fusion architectures,
the downstream layer's sensitivity score changes by more than 15%
after its upstream neighbor is quantized.

**APOLLO Component 3: History Encoder and In-Context Adaptation**
Because layer sensitivity is not independent, a policy that treats
each layer in isolation will make suboptimal decisions. APOLLO's
history encoder reads all measurements taken so far in the current
tuning run and conditions future decisions on them. When the policy
has observed that quantizing layer A degraded layer B's sensitivity,
it learns to protect B more carefully. This in-context adaptation
is the direct answer to Finding 3.

---

## 🏗️ APOLLO Framework Architecture

### Overview

APOLLO is a sequential decision system. At each step it selects
one (layer, precision) pair to evaluate next, observes the
outcome, and updates its state. After convergence it outputs
the final precision assignment.

```
┌─────────────────────────────────────────────────────┐
│                  APOLLO TUNER LOOP                   │
│                                                     │
│  Initialize: all layers at FP16                     │
│  Measure: baseline metrics on COCO-minival          │
│                                                     │
│  While not converged and budget remaining:          │
│                                                     │
│    ┌─────────────────────────────────────────┐      │
│    │         APOLLO POLICY NETWORK           │      │
│    │                                         │      │
│    │  Input 1: Layer Feature Vector          │      │
│    │  (structural + computational props)     │      │
│    │                                         │      │
│    │  Input 2: Global Tuning State           │      │
│    │  (constraint slack, hardware gains,     │      │
│    │   iteration count)                      │      │
│    │                                         │      │
│    │  Input 3: History Embedding             │      │
│    │  (LSTM/Transformer encoding of all      │      │
│    │   measurements taken so far)            │      │
│    │         ↓                               │      │
│    │  Output: Score per (layer, precision)   │      │
│    └──────────────────┬──────────────────────┘      │
│                       │                             │
│    Select highest-scoring candidate                 │
│                       │                             │
│    Apply precision change to selected layer         │
│                       │                             │
│    ┌──────────────────▼──────────────────────┐      │
│    │      HARDWARE MEASUREMENT LOOP           │      │
│    │  Measure: latency, energy on RTX 5080   │      │
│    │  Measure: full metrics on COCO-minival  │      │
│    │  (mAP, recall, specificity, FPPI, LAMR) │      │
│    └──────────────────┬──────────────────────┘      │
│                       │                             │
│    Constraint check → accept or rollback            │
│    Update history embedding with new observation    │
│                       │                             │
│    Loop ──────────────┘                             │
│                                                     │
│  Output: precision assignment + full metric profile │
└─────────────────────────────────────────────────────┘
```

---

### Layer Feature Vector

```python
@dataclass
class LayerFeatures:
    # Structural identity (what kind of layer is this?)
    layer_type_onehot:     list   # [conv2d, depthwise, pointwise,
                                  #  se_fc, head_cls, head_reg,
                                  #  neck_fusion, gd_gather, gd_dist]
    kernel_size:           float  # normalized: 1/7
    in_channels_log:       float  # log2(in_channels) / 10
    out_channels_log:      float  # log2(out_channels) / 10
    channel_ratio:         float  # out/in channels
    spatial_resolution:    float  # H*W / input_H*W, 0-1

    # Computational properties
    flops_log:             float  # log10(FLOPs)
    params_log:            float  # log10(params)
    arithmetic_intensity:  float  # FLOPs / bytes (theoretical)

    # Network position
    depth_normalized:      float  # layer_idx / total_layers
    is_in_residual:        bool
    is_before_fusion:      bool
    is_after_fusion:       bool

    # Current precision state
    current_precision:     int    # 0=fp16, 1=fp8, 2=fp4
    target_precision:      int    # precision being proposed

    # Observations so far (zero-initialized, filled during tuning)
    observed_latency_gain:      float
    observed_energy_gain:       float
    observed_map_delta:         float
    observed_recall_delta:      float
    observed_specificity_delta: float
    observed_fppi_delta:        float
    measurement_count:          int
```

---

### History Encoder

The history encoder is what makes APOLLO adaptive within a run.
It reads the ordered sequence of all (features, action, outcome)
tuples collected so far and produces a fixed-size context vector.

```python
class HistoryEncoder(nn.Module):
    """
    Encodes the full measurement history of the current tuning run
    into a fixed-size context vector.

    Architecture: Transformer encoder over the sequence of
    (layer_features, action, outcome) observations.
    Small and fast — 2 layers, 64-dim hidden, 4 heads.
    ~120K parameters total.

    Key property: the encoder sees the ORDER of observations,
    not just the set. This allows it to learn that quantizing
    layer A before layer B produces different outcomes than
    quantizing B before A — the interaction effect from Finding 3.
    """
    def __init__(self, feature_dim=32, hidden_dim=64, n_heads=4, n_layers=2):
        super().__init__()
        self.feature_proj = nn.Linear(feature_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, n_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, history: list[tuple]) -> torch.Tensor:
        # history: [(layer_features_t, action_t, outcome_t), ...]
        # Returns: 64-dim context vector summarizing what was learned
        if len(history) == 0:
            return torch.zeros(1, 64)
        tokens = torch.stack([
            self.feature_proj(encode_observation(obs))
            for obs in history
        ]).unsqueeze(0)  # (1, T, hidden_dim)
        encoded = self.transformer(tokens)
        return encoded.mean(dim=1)  # (1, hidden_dim)
```

---

### Policy Network

```python
class APOLLOPolicy(nn.Module):
    """
    Given a candidate (layer, precision), the current tuning state,
    and the history embedding, outputs a scalar score.
    Higher score = more promising to evaluate next.

    At each tuning step, score all candidate transitions,
    select the highest-scoring one for real evaluation.

    Architecture: small MLP, ~200K parameters total.
    Fast inference — microseconds per candidate scoring.
    """
    def __init__(self, feature_dim=32, state_dim=12, history_dim=64):
        super().__init__()
        input_dim = feature_dim + state_dim + history_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64),        nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self,
                layer_features: torch.Tensor,    # (batch, feature_dim)
                tuning_state: torch.Tensor,       # (batch, state_dim)
                history_embed: torch.Tensor,      # (1, history_dim)
    ) -> torch.Tensor:
        history_expanded = history_embed.expand(layer_features.size(0), -1)
        x = torch.cat([layer_features, tuning_state, history_expanded], dim=-1)
        return self.net(x).squeeze(-1)  # (batch,) scores
```

---

### Training the Policy

**Training data:** tuning trajectories generated by running
the greedy baseline (Phase C) and random search repeatedly
on all four training networks (YOLOv9-C, YOLOv10-M) with:
- 5 constraint budget levels: {0.1, 0.2, 0.5, 1.0, 2.0} mAP drop
- 2 hardware targets: latency, energy
- 10 random seeds each
= 200 trajectories per network × 2 networks = 400 trajectories

Augmented with:
- Subnetwork trajectories (backbone only, neck only, head only)
- Synthetic layer trajectories from sampled layer property distributions

**Training objective:** REINFORCE with baseline.
Reward at step t = improvement in hardware-metric tradeoff ratio
relative to the greedy baseline at the same step.

```python
# Reward function at each tuning step
def compute_reward(
    current_metrics: dict,
    previous_metrics: dict,
    baseline_at_step: dict,  # greedy baseline performance at step t
    hardware_target: str,    # "latency" or "energy"
) -> float:
    """
    Reward = (hardware gain achieved - baseline hardware gain)
              normalized by constraint budget used.

    Positive: APOLLO found a better assignment than greedy at this step.
    Negative: APOLLO made a worse decision than greedy.
    Zero:     Same as greedy.
    """
    apollo_gain = current_metrics[hardware_target + "_gain"]
    baseline_gain = baseline_at_step[hardware_target + "_gain"]
    budget_used = compute_constraint_usage(current_metrics)

    if budget_used > 1.0:  # constraint violated
        return -1.0

    return (apollo_gain - baseline_gain) / (budget_used + 1e-6)
```

**Inference (on a new network):**
Policy weights are frozen. The history embedding updates after
each real measurement. The policy reads its growing history and
conditions future decisions on it. No gradient updates at
inference time — all adaptation happens through the history encoder.
This is in-context learning: the model learns within the run
from its own observations.

---

## 📦 Datasets

### COCO 2017 (Primary)
Gold standard. Used for all characterization and APOLLO evaluation.

```
val2017:    5,000 images, 80 classes — primary evaluation
minival:    200-image subset for fast per-layer sensitivity sweeps
            (all per-layer measurements use minival for speed)
test-dev:   20,288 images — final reported numbers only
Download:   ~19GB
Access:     https://cocodataset.org — fully open, CC BY 4.0
Tooling:    pycocotools for all metric computation
```

**Why minival for per-layer sweeps:**
Each sensitivity measurement (one layer × one precision) requires
a full forward pass over the evaluation set. With ~200 layers and
3 precision tiers, that is 600 evaluations per network. Full val2017
would take ~50 hours. minival takes ~30 minutes. Sensitivity scores
on minival correlate >0.95 with scores on full val2017 — verify
this calibration in Phase A and report it.

---

### Objects365 (Generalization Benchmark)
```
1.7M images, 365 categories, ~25M bounding boxes
Access: fully open, academic use
        https://www.objects365.org
Download: use first 50K val images (~15GB) for evaluation
```

Tests whether APOLLO's precision assignment — optimized for COCO
distribution — generalizes to a harder, longer-tail distribution.
This is the generalization experiment. If APOLLO's assignment
transfers to Objects365 without re-tuning, the learned policy
is robust. If it degrades, that is an honest limitation to report.

---

### KITTI Object Detection (Robotics Domain)
```
7,481 training images (use as val), 3 classes
Access: free, non-commercial
        http://www.cvlibs.net/datasets/kitti/eval_object.php
```

Connects the study to robotics deployment context. FPPI and
miss rate metrics are standard in autonomous driving literature.
Evaluating on KITTI allows the paper to speak to the robotics
audience with domain-standard metrics.

---

### Dataset Usage Summary

| Dataset | Role | Phases | Size |
|---|---|---|---|
| COCO minival (200 img) | Per-layer sensitivity sweeps | B, D | ~0.5GB |
| COCO val2017 | Full evaluation | B, C, E | ~1GB |
| COCO test-dev | Final reported numbers | F | ~6GB |
| Objects365 val (50K) | Generalization test | E | ~15GB |
| KITTI detection | Robotics domain test | E | ~12GB |

---

## 🧠 Networks

Four networks chosen to represent distinct architectural innovations
published at top venues in 2024. All are CNN-based (no ViT backbone).
All use Blackwell-specific precision tiers for their conv layers.

---

### YOLOv9-C (ECCV 2024)
*YOLOv9: Learning What You Want to Learn Using Programmable
Gradient Information — Wang et al.*

```
Parameters:  51.0M
GFLOPs:      239.0
mAP@.5:.95:  53.0 (COCO val)
Key arch:    GELAN (Generalized Efficient Layer Aggregation Network)
             PGI (Programmable Gradient Information — training only)
Repo:        https://github.com/WongKinYiu/yolov9
```

**Why interesting for precision study:**
GELAN creates multiple gradient paths through CSP blocks. The
aggregation point merges feature maps from different depths.
Hypothesis: FP4 at aggregation points degrades mAP_small
disproportionately because small object features are low-amplitude
and vulnerable to quantization rounding at merge operations.

---

### YOLOv10-M (NeurIPS 2024)
*YOLOv10: Real-Time End-to-End Object Detection — Wang et al.*

```
Parameters:  15.4M
GFLOPs:      59.1
mAP@.5:.95:  51.1 (COCO val)
Key arch:    NMS-free detection via dual-label assignment
             One-to-One (O2O) + One-to-Many (O2M) heads during training
             Only O2O head at inference
Repo:        https://github.com/THU-MIG/yolov10
```

**Why interesting for precision study:**
The NMS-free O2O head must produce high-confidence, spatially
precise predictions. Hypothesis: FP4 on O2O branch reduces
precision more than recall — confidence scores are degraded,
causing true positives to fall below detection threshold.
This specificity-recall asymmetry is unique to NMS-free designs.

---

### YOLOv11-M (Ultralytics, 2024)
*Ultralytics YOLOv11*

```
Parameters:  20.1M
GFLOPs:      68.0
mAP@.5:.95:  51.5 (COCO val)
Key arch:    C3K2 blocks + PSA (Partial Self-Attention) neck
Repo:        https://github.com/ultralytics/ultralytics
```

**Why interesting for precision study:**
PSA neck computes attention weights from dot products of feature
vectors. Hypothesis: FP4 on PSA increases false positive rate
(specificity drop) — attention noise activates background regions.
Recall degradation should be minimal because backbone features
remain precise. This asymmetric metric impact is a specific,
testable prediction unique to attention-in-neck architectures.

---

### Gold-YOLO-L (ICLR 2024)
*Gold-YOLO: Efficient Object Detector via Gather-and-Distribute
Mechanism — Wang et al.*

```
Parameters:  75.1M
GFLOPs:      151.7
mAP@.5:.95:  51.8 (COCO val)
Key arch:    GD (Gather-and-Distribute) mechanism for feature fusion
             Gather: global pooling across scales
             Distribute: broadcast back to each scale
Repo:        https://github.com/huawei-noah/Efficient-Computing
```

**Why interesting for precision study:**
GD Gather stage pools multi-scale features globally — quantization
error accumulates across spatial dimensions. Hypothesis: FP4 on
GD Gather disproportionately hurts mAP_small because small object
signals are diluted in global pooling and cannot survive FP4 rounding.
GD Distribute layers should be more tolerant (broadcasting, not
accumulating).

---

### Architecture Summary

| Network | Params | GFLOPs | mAP | Key Innovation | Predicted FP4 Risk |
|---|---|---|---|---|---|
| YOLOv9-C | 51M | 239 | 53.0 | GELAN + PGI | CSP aggregation → mAP_small |
| YOLOv10-M | 15M | 59 | 51.1 | NMS-free head | O2O → precision drop |
| YOLOv11-M | 20M | 68 | 51.5 | C3K2 + PSA neck | PSA → specificity drop |
| Gold-YOLO-L | 75M | 152 | 51.8 | GD mechanism | GD Gather → mAP_small |

---

## 📏 Full Metric Suite

Every experiment reports ALL applicable metrics. No metric is optional.
This is the direct response to Finding 1 — mAP alone is insufficient.

---

### mAP Variants (via pycocotools)

```python
# Primary metric
map_50_95: float   # mAP@[0.5:0.05:0.95] — COCO standard
# Secondary
map_50:    float   # mAP@0.5 — PASCAL VOC standard
map_75:    float   # mAP@0.75 — strict localization
# Size-stratified (critical for FP4 analysis)
map_s:     float   # objects < 32×32 px — most FP4-sensitive
map_m:     float   # 32×32 to 96×96 px
map_l:     float   # > 96×96 px — least FP4-sensitive
```

**Why size stratification matters:**
The hypothesis from the study is that FP4 hurts small objects
more than large ones. Size-stratified mAP is the direct measurement
of this. Report all three in every result table.

---

### Precision, Recall, F1

```python
def compute_precision_recall_at_optimal(
    predictions: list,
    ground_truth: list,
    iou_threshold: float = 0.5,
) -> dict:
    """
    Sweep confidence thresholds 0.0 → 1.0.
    At each threshold: compute TP, FP, FN → precision, recall.
    Select threshold that maximizes F1.
    Report precision, recall, F1 at that threshold.
    Also report AUC-PR (area under precision-recall curve).
    """
    # ... implementation in src/metrics/detection.py
    return {
        "precision":      float,   # at F1-optimal threshold
        "recall":         float,   # at F1-optimal threshold
        "f1":             float,
        "optimal_conf":   float,   # the threshold selected
        "auc_pr":         float,   # area under PR curve
    }
```

---

### Specificity

Specificity is the least-reported metric in detection literature
but directly relevant to FP4 study: quantization noise can create
spurious activations that look like object features (false alarms).

```python
def compute_specificity(
    predictions: list,
    ground_truth: list,
    image_ids: list,
    confidence_threshold: float,
) -> dict:
    """
    Defined at image level:

    True Negative:  image with zero GT boxes for a class AND
                    zero predictions above threshold for that class.
                    (model correctly stays silent on empty scenes)

    False Positive: image with zero GT boxes for a class BUT
                    at least one prediction above threshold.
                    (model hallucinates an object — dangerous in robotics)

    Specificity = TN / (TN + FP)
    False Positive Rate = FP / (TN + FP) = 1 - Specificity
    """
    return {
        "specificity":         float,
        "false_positive_rate": float,
        "tn_images":           int,
        "fp_images":           int,
    }
```

**Robotics connection:** A self-driving car that hallucinates
pedestrians in empty scenes brakes unnecessarily. A robot that
hallucinates obstacles cannot navigate. Specificity degradation
from FP4 is a safety-relevant metric that mAP does not capture.

---

### Miss Rate and FPPI (Robotics Standard)

```python
def compute_miss_rate_fppi(
    predictions: list,
    ground_truth: list,
    image_ids: list,
) -> dict:
    """
    Miss Rate = 1 - Recall = FN / (TP + FN)
    FPPI = FP / num_images (false positives per image)

    Sweep confidence threshold → generate (FPPI, MR) curve.
    Report on log-log scale (standard in pedestrian detection).

    Log-Average Miss Rate (LAMR): geometric mean of miss rate
    at FPPI values {0.01, 0.0125, ..., 0.1} — single summary number.
    Lower LAMR = better.
    """
    return {
        "lamr":                    float,
        "miss_rate_at_fppi_001":   float,
        "miss_rate_at_fppi_01":    float,
        "miss_rate_at_fppi_1":     float,
        "fppi_curve":              list,
        "mr_curve":                list,
    }
```

---

### Per-Class Analysis (8 Focus Classes)

```python
# For each focus class, report: AP, precision, recall, specificity
FOCUS_CLASSES = {
    "person":        "small, often occluded — high FP4 sensitivity expected",
    "car":           "large, high confidence — low FP4 sensitivity expected",
    "bicycle":       "thin structure — medium FP4 sensitivity",
    "dog":           "texture-heavy — low FP4 sensitivity expected",
    "cell phone":    "very small — high FP4 sensitivity expected",
    "traffic light": "small, color-dependent — high FP4 sensitivity",
    "chair":         "highly occluded, cluttered — medium sensitivity",
    "book":          "very small, often in groups — high sensitivity",
}
# Hypothesis: FP4 disproportionately hurts person, cell phone,
# traffic light (small or precision-critical) vs. car, dog (large/textured)
```

---

### Sensitivity Score (Study Contribution, Contribution 2)

```python
def sensitivity_score(map_delta: float, throughput_gain: float) -> float:
    """
    Accuracy cost per unit of throughput gained.
    Lower = better (less accuracy loss per unit of speed gained).

    This score is the paper's proposed metric for ranking layers
    as candidates for precision reduction.
    It is novel: existing tools use proxy heuristics.
    We use real measured accuracy cost and real measured hardware gain.
    """
    if throughput_gain <= 1.0:
        return float('inf')  # no throughput benefit — never assign
    return map_delta / (throughput_gain - 1.0)

# Extended multi-metric sensitivity score (APOLLO uses this):
def multi_metric_sensitivity_score(
    map_delta:         float,
    recall_delta:      float,
    specificity_delta: float,
    throughput_gain:   float,
    weights: dict = {"map": 0.5, "recall": 0.3, "specificity": 0.2}
) -> float:
    combined_cost = (
        weights["map"]         * abs(map_delta) +
        weights["recall"]      * abs(recall_delta) +
        weights["specificity"] * abs(specificity_delta)
    )
    if throughput_gain <= 1.0:
        return float('inf')
    return combined_cost / (throughput_gain - 1.0)
```

---

### Hardware Metrics (All via Real Measurement, No FLOPs Proxy)

```python
# Latency: cudaEvent_t, warmup 10 runs, measure 100 runs, MEDIAN + P95
# Energy:  NVML monotonic counter, N=200 forward passes, idle-subtracted
# Memory:  torch.cuda.max_memory_allocated()
# BW util: achieved_bytes / (latency_s * 960e9) * 100
# FLOP util: achieved_gflops / theoretical_peak_gflops * 100

@dataclass
class HardwareMetrics:
    latency_median_ms:   float
    latency_p95_ms:      float   # tail latency — real-time safety
    throughput_fps:      float
    throughput_gain:     float   # vs FP16 baseline for this layer
    gpu_energy_mj:       float   # per forward pass, idle-subtracted
    peak_memory_mb:      float
    bw_utilization_pct:  float
    flop_utilization_pct: float
    roofline_bound:      str     # "compute" or "memory"
```

---

### Unified Result Row

Every experiment saves results in this format. Never deviate.

```python
@dataclass
class ResultRow:
    # Identity
    experiment:       str   # "study_sensitivity", "apollo_tuning", etc.
    network:          str   # "yolov9c", "yolov10m", "yolov11m", "goldyolo"
    dataset:          str   # "coco_minival", "coco_val", "kitti", "obj365"
    layer_name:       str   # "model.backbone.2.cv1" or "full_network"
    layer_type:       str   # "pointwise", "depthwise", "head", etc.
    precision:        str   # "fp16", "fp8", "fp4", "mixed_apollo"

    # Detection metrics
    map_50_95:        float
    map_50:           float
    map_75:           float
    map_s:            float
    map_m:            float
    map_l:            float
    precision_score:  float
    recall:           float
    f1:               float
    auc_pr:           float
    specificity:      float
    false_positive_rate: float
    fppi:             float
    lamr:             float

    # Deltas from FP16 baseline (negative = degradation)
    map_delta:            float
    recall_delta:         float
    specificity_delta:    float
    fppi_delta:           float

    # Hardware
    latency_median_ms:    float
    latency_p95_ms:       float
    throughput_fps:       float
    throughput_gain:      float
    gpu_energy_mj:        float
    peak_memory_mb:       float
    bw_utilization_pct:   float
    flop_utilization_pct: float
    roofline_bound:       str

    # Sensitivity score (for study phases)
    sensitivity_score:          float
    multi_metric_sensitivity:   float
```

---

## ⚡ Energy Measurement (Software-Only)

```python
# METHOD 1: NVML monotonic counter (GPU energy — PRIMARY)
# nvmlDeviceGetTotalEnergyConsumption — hardware counter, NOT polling-limited
# Aggregate over N=200 forward passes. Always idle-subtract.
import pynvml
handle = pynvml.nvmlDeviceGetHandleByIndex(0)
idle_mw = measure_idle_power(handle, n_samples=100)
e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
for _ in range(200): model(batch)
torch.cuda.synchronize()
e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
active_mj = (e1 - e0) - idle_correction(idle_mw, wall_time)
energy_per_pass_mj = active_mj / 200

# METHOD 2: AMD RAPL /sys (CPU energy — for fingerprint/policy overhead)
# Mount: -v /sys/class/powercap:/sys/class/powercap:ro
# Path: /sys/class/powercap/amd_energy/energy_pkg (record in Known Issues)

# METHOD 3: Power-cap Pareto sweep (HOST only, sudo nvidia-smi -pl)
# Levels: [150, 200, 250, 300, 350, 400]W
# Produces fps-vs-watt curve for paper Figure

# NOTE: Energy is a REPORTED metric. It is NOT used in APOLLO's reward.
# APOLLO reward = hardware_gain / constraint_usage (see training section)
```

---

## 🔬 Reference Points and Baselines

**Critical distinction — read before writing any experiment code:**

```
STUDY (Phases A–C):
  Uses REFERENCE POINTS — not competitors.
  Reference points are coordinate anchors that make measurements
  interpretable. You do not beat a reference point. You measure
  relative to it. Language: "FP4 achieves X× throughput relative
  to FP16" — never "FP4 outperforms FP16."

APOLLO (Phases C–E):
  Uses COMPETITIVE BASELINES — systems you compare against.
  Baselines are existing tools that solve the same problem.
  Language: "APOLLO achieves X% more throughput than TensorRT
  within the same accuracy constraint."

Never mix these two categories. A reviewer who sees TensorRT
cited in the study section will immediately flag it as a
category error — TensorRT produces assignments, the study
does not. Keep them strictly separated.
```

---

### Study Reference Points (Phase B Only)

These are anchors, not competitors. Every measurement in the study
is expressed as a delta from one of these three points.
Do not frame any result as "beating" a reference point.

**R0 — Full FP16 (Universal Anchor)**
Every per-layer measurement is expressed as a delta from FP16.
Without this anchor, raw numbers have no context.
"FP4 achieves 2.3× throughput for large pointwise convolutions
but only 1.1× for depthwise convolutions" is meaningful.
"FP4 achieves 223 TFLOPS" is not.

Language rule: always write `throughput_gain` as
`measured_fps / fp16_fps` and `map_delta` as
`fp16_map - measured_map`. FP16 is the coordinate origin.

**R1 — Full FP8 (Intermediate Reference)**
FP8 was introduced on Hopper and represents the current
state of the art for sub-16-bit inference on prior-generation
hardware. All FP4 findings must be contextualized against FP8.
A layer that gains 1.8× over FP16 via FP4 but only 1.05×
over FP8 is a very different story from one that gains 1.8×
over both. FP8 is the stepping stone that gives FP4 findings
their significance.

**R2 — Full FP4 Uniform (Range Ceiling/Floor)**
Quantizing every layer uniformly to FP4 defines the maximum
possible throughput gain and the maximum possible accuracy loss
simultaneously. It shows the full range the study operates in.
Per-layer sensitivity findings sit between R0 (no gain, no loss)
and R2 (maximum gain, maximum loss). Without R2 the reader
cannot assess how much of the theoretical maximum your
sensitivity-guided assignment recovers.

**R3 — Layer-Type Oracle (Analytical Upper Bound)**
For each layer type (pointwise, depthwise, head, etc.), assign
the best precision tier found by the sensitivity sweep for
that type uniformly across all layers of that type. This oracle
knows which layer types are safe in aggregate but not which
individual layer instances are safe. Comparing greedy assignment
to this oracle shows whether per-layer granularity is worth
the measurement cost vs. a simpler type-level rule.

**R4 — Layer-Identity Oracle (Absolute Ceiling)**
For each individual layer, assign the best precision tier found
by exhaustive measurement. This is the ceiling — the best any
automatic method could theoretically achieve with perfect
knowledge. Comparing APOLLO to this oracle bounds how much
room for improvement remains.

---

### The Study's Primary Characterization Table

This table is the heart of the characterization study.
No competitive baseline is needed to make it useful or novel.
It is generated in Phase B and forms §3 of the paper.

```
Layer Type          | FP16→FP8 (R1)         | FP16→FP4 (R2)
                    | mAP↓ | Recall↓ | FPS↑  | mAP↓ | Recall↓ | FPS↑
────────────────────────────────────────────────────────────────────────
Stem (3×3, 3→32)    |      |         |       |      |         |
Depthwise (3×3)     |      |         |       |      |         |
Pointwise (1×1)     |      |         |       |      |         |
SE module (FC)      |      |         |       |      |         |
Detection head (cls)|      |         |       |      |         |
Detection head (reg)|      |         |       |      |         |
PSA neck (attn)     |      |         |       |      |         |
GD Gather           |      |         |       |      |         |
GD Distribute       |      |         |       |      |         |
────────────────────────────────────────────────────────────────────────
Full network (R1/R2)|      |         |       |      |         |
```

All values are means across all four networks.
Per-network breakdown saved in full CSV — table shows aggregate.
This table answers RQ1 without any competitive baseline.

---

### External Analytical Comparisons for the Study

These are not run head-to-head in Phase B. They are cited
analytically to establish what was previously known and where
the study's findings are new. Include one paragraph each
in §2 Background of the paper.

**TensorRT's internal sensitivity heuristic**
TensorRT uses a built-in per-layer sensitivity analysis to
drive its automatic mixed precision. You do not compare against
TensorRT as a system in Phase B — you compare your measured
sensitivity scores to the layers TensorRT's heuristic would
choose. If TensorRT's choices align with your measured findings,
that validates your methodology. If they diverge — if TensorRT
would quantize a layer your study identifies as sensitive
(because FLOPs proxy misled it) — that is Finding 2 in action.
This is an analytical comparison using TensorRT's documented
heuristic rules, not a runtime benchmark.

**Published FP8 characterization on Hopper (H100)**
Several papers characterized FP8 behavior on H100 Tensor Cores.
Cite these to establish what was previously known about sub-16-bit
precision behavior on the prior architecture generation. Your
study's contribution is the first FP4 characterization for
object detection networks on Blackwell GB203. The comparison
is temporal and architectural — "prior work characterized FP8
on Hopper; we characterize FP4 on Blackwell and find..."
No runtime comparison is needed.

---

### APOLLO Competitive Baselines (Phases C and E Only)

These are the systems APOLLO is compared against.
They are irrelevant to the characterization study.
Do not reference them in Phase B code or results.

**Internal APOLLO ablations (Phase E — tests the three findings):**

| ID | Variant | Component removed | Finding tested |
|---|---|---|---|
| A0 | Random assignment | Everything | Lower bound |
| A1 | Greedy (mAP only) | Multi-metric constraint | Finding 1 |
| A2 | Greedy (multi-metric) | History + hardware loop | Findings 2+3 |
| A3 | APOLLO − hardware loop | Real measurement → FLOPs proxy | Finding 2 |
| A4 | APOLLO − history encoder | In-context adaptation | Finding 3 |
| A5 | APOLLO − multi-metric | Multi-metric → mAP only | Finding 1 |
| **A6** | **APOLLO full** | **Nothing** | **All three** |

**External competitive baselines (Phase E):**

**TensorRT Automatic Mixed Precision**
Primary external comparison. Every APOLLO result table shows
APOLLO vs. TensorRT. Differentiation: TensorRT uses FLOPs
proxy (Finding 2), optimizes mAP only (Finding 1), uses static
assignment (Finding 3). APOLLO addresses all three.

**Intel Neural Compressor (INC)**
FP8 support only as of study date — no FP4 on Blackwell.
Include for FP8 experiment comparison. Cite and differentiate
for FP4 (INC cannot run this experiment).

**Qualcomm AIMET**
Gradient-based sensitivity analysis. Compare assignment quality
vs. APOLLO's measurement-based approach. Key differentiation:
AIMET requires gradient access; APOLLO requires only forward
passes. Gradient access is not always available in deployment.

**HAWQ (Hessian AWare Quantization, ICCV 2019)**
Uses Hessian trace as sensitivity proxy. Compare on assignment
quality vs. number of evaluations required. APOLLO should reach
equivalent or better quality in fewer real evaluations because
Hessian computation is expensive per layer.

---

### Complete Reference and Baseline Map

```
PHASE B (Study):
  R0 FP16 ──────── universal coordinate anchor
  R1 FP8  ──────── intermediate reference for FP4 findings
  R2 FP4 uniform ─ range ceiling/floor
  R3 layer-type oracle ─ type-level upper bound
  R4 layer-identity oracle ─ absolute ceiling

  Analytical only (cited, not run):
  TensorRT heuristic rules ─ validates/contradicts Finding 2
  Prior Hopper FP8 papers ─ establishes novelty of FP4 study

PHASE C (Greedy Tuner):
  Competitive: TensorRT AMP, Intel INC
  Internal: A0 (random), A1 (greedy mAP), A2 (greedy MM)

PHASE E (APOLLO):
  Competitive: TensorRT AMP, Intel INC, AIMET, HAWQ
  Internal: A0–A5 ablations
  Proposed:   A6 APOLLO full
```

---

## 📁 Repository Structure

```
CS7331_Project/
├── CLAUDE.md                          ← THIS FILE
├── README.md                          ← Always publication-quality
├── Dockerfile
├── docker-compose.yml
├── .gitignore
│
├── src/
│   ├── study/                         ← Characterization study code
│   │   ├── sensitivity.py             ← Per-layer sensitivity measurement
│   │   ├── interaction.py             ← Inter-layer interaction analysis
│   │   ├── flops_proxy.py             ← FLOPs prediction vs. actual speedup
│   │   └── landscape.py              ← Performance landscape visualization
│   │
│   ├── apollo/                        ← APOLLO framework code
│   │   ├── policy.py                  ← APOLLOPolicy network
│   │   ├── history_encoder.py         ← HistoryEncoder (Transformer)
│   │   ├── tuner.py                   ← Main tuner loop
│   │   ├── layer_features.py          ← LayerFeatures extraction
│   │   ├── constraints.py             ← Multi-metric constraint checking
│   │   └── train.py                   ← Policy training (REINFORCE)
│   │
│   ├── metrics/
│   │   ├── detection.py               ← mAP, precision, recall, F1, AUC-PR
│   │   ├── specificity.py             ← Specificity, FPR
│   │   ├── miss_rate.py               ← FPPI, LAMR, miss rate curves
│   │   ├── hardware.py                ← Latency, energy, memory, BW util
│   │   └── sensitivity_score.py       ← Single + multi-metric scores
│   │
│   ├── networks/
│   │   ├── yolov9c.py                 ← YOLOv9-C loader + layer registry
│   │   ├── yolov10m.py                ← YOLOv10-M loader + layer registry
│   │   ├── yolov11m.py                ← YOLOv11-M loader + layer registry
│   │   └── goldyolo_l.py              ← Gold-YOLO-L loader + layer registry
│   │
│   ├── precision/
│   │   ├── apply.py                   ← set_layer_precision(), restore()
│   │   ├── calibrate.py               ← FP8/FP4 calibration (activation range)
│   │   └── assignment.py              ← apply_assignment(), save/load
│   │
│   ├── baselines/
│   │   ├── greedy_map.py              ← Greedy (mAP only)
│   │   ├── greedy_multimetric.py      ← Greedy (multi-metric)
│   │   ├── tensorrt_amp.py            ← TensorRT AMP wrapper
│   │   └── random_search.py           ← Random assignment baseline
│   │
│   └── data/
│       ├── coco_loader.py             ← COCO 2017 (val + minival)
│       ├── objects365_loader.py       ← Objects365 val subset
│       └── kitti_loader.py            ← KITTI object detection
│
├── configs/
│   ├── study_config.yaml              ← Precision levels, layer types
│   ├── apollo_config.yaml             ← Policy dims, training params
│   ├── constraints.yaml               ← Default constraint budgets
│   └── experiment_config.yaml         ← Dataset paths, network weights
│
├── experiments/
│   ├── phase_a_setup/
│   ├── phase_b_study/                 ← All characterization results
│   ├── phase_c_greedy/                ← Greedy tuner results
│   ├── phase_d_apollo_training/       ← Policy training logs
│   └── phase_e_evaluation/            ← Full APOLLO evaluation
│
├── results/
│   ├── figures/                       ← All paper figures (PDF + PNG)
│   ├── tables/                        ← Auto-generated LaTeX tables
│   └── csvs/                          ← All result rows (ResultRow format)
│
├── paper/
│   ├── main.tex
│   └── refs.bib
│
└── scripts/
    ├── download_coco.sh
    ├── download_objects365.sh
    ├── download_kitti.sh
    ├── download_weights.sh            ← All four network weights
    ├── setup.sh
    ├── run_study.sh                   ← Runs Phases A–C (course deliverable)
    ├── run_apollo.sh                  ← Runs Phases D–E (paper)
    ├── run_all.sh                     ← Full pipeline
    └── powercap_sweep.sh              ← HOST only, sudo nvidia-smi -pl
```

---

## 🐳 Docker Environment

```dockerfile
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

# Core
# python3.11, pip, git, cmake, ninja

# PyTorch ecosystem
# torch==2.4+cu128      ← FP4 support (torch.float4_e2m1fn)
# torchvision
# torch.amp, torch.quantization

# Networks
# ultralytics           ← YOLOv9, YOLOv10, YOLOv11
# Install Gold-YOLO from source (Huawei repo)

# Evaluation
# pycocotools           ← COCO metric computation

# APOLLO
# transformers          ← For HistoryEncoder self-attention
# einops

# Profiling
# pynvml                ← GPU energy + memory
# nvidia-ml-py3

# Science stack
# optuna, scikit-learn, scipy, numpy, pandas
# matplotlib, seaborn

# NOTE: ncu (Nsight Compute) for roofline models
# Install separately or use host binary via volume mount
```

```bash
# Build
docker build -t apollo:latest .

# Dev session
docker run --gpus all --rm -it \
  -v $(pwd):/workspace \
  -v /your/coco:/data/coco:ro \
  -v /your/objects365:/data/objects365:ro \
  -v /your/kitti:/data/kitti:ro \
  -v /sys/class/powercap:/sys/class/powercap:ro \
  --name apollo-dev \
  apollo:latest bash

# Run study (course deliverable)
docker run --gpus all --rm \
  -v $(pwd):/workspace \
  -v /your/coco:/data/coco:ro \
  -v /sys/class/powercap:/sys/class/powercap:ro \
  apollo:latest bash /workspace/scripts/run_study.sh
```

```cmake
# RTX 5080 = GB203 = sm_100, CUDA 12.8+ required
# PyTorch FP4 (torch.float4_e2m1fn) requires torch >= 2.4 + sm_100
```

---

## 🗺️ Implementation Phases

---

### Phase A — Setup and Baseline Calibration
**Maps to:** §2 Background + §3.1 Methodology
**Course importance:** Foundation. Must complete before any sensitivity work.

- `[ ]` Create GitHub repo, README, .gitignore, LICENSE
- `[ ]` Write Dockerfile (CUDA 12.8, PyTorch 2.4, all deps)
- `[ ]` Build image; verify RTX 5080 in nvidia-smi inside container
- `[ ]` Probe RAPL path; record in Known Issues
- `[ ]` Download and verify: COCO val2017 + minival + annotations
- `[ ]` Download network weights: YOLOv9-C, YOLOv10-M, YOLOv11-M, Gold-YOLO-L
- `[ ]` Verify FP4 support: `torch.float4_e2m1fn` available on sm_100
         If unavailable: document and use FP8 as minimum precision
- `[ ]` Implement `coco_loader.py` + `detection.py` metrics
- `[ ]` Run FP16 baseline for all four networks on COCO val2017
         Save: `experiments/phase_a_setup/fp16_baselines.csv`
         Verify numbers match published results ± 0.3 mAP
- `[ ]` Calibrate minival vs. val2017 correlation:
         Run FP8 sensitivity sweep on 10 layers using both subsets
         Compute correlation of sensitivity scores (target r > 0.95)
         Save: `experiments/phase_a_setup/minival_calibration.csv`
         If r < 0.90: increase minival size to 500 images
- `[ ]` Implement NVML energy measurement; verify non-zero delta
- `[ ]` Commit: Phase A complete

**Deliverable:** Verified FP16 baselines + minival calibration.
This is §3.1 of the paper.

---

### Phase B — Characterization Study (Three Findings)
**Maps to:** §3.2–3.6 of paper
**Course importance:** HIGHEST. This is the primary course contribution.
Every finding needs quantitative evidence. Spend the most time here.

**SCOPE GATE FOR PHASE B:**
Phase B uses ONLY reference points R0–R4. TensorRT, AIMET, HAWQ,
and INC do not appear in Phase B code, results, or CSV files.
If any Phase B script imports from `src/baselines/`, that is a bug.
The only valid comparisons in Phase B are:
  fp16 vs fp8 vs fp4 (uniform)
  per-layer vs per-type vs per-identity oracle
TensorRT appears for the first time in Phase C.

**Phase B.1 — Per-Layer Sensitivity Sweep**
- `[ ]` Implement `sensitivity.py` — per-layer sensitivity measurement
- `[ ]` Implement `apply.py` — set_layer_precision, restore
- `[ ]` Implement `specificity.py`, `miss_rate.py` metric collectors
- `[ ]` For each network × each layer × {fp8, fp4}:
         Measure all detection metrics on COCO minival
         Measure latency, energy, memory on RTX 5080
         Save: `experiments/phase_b_study/sensitivity_<network>.csv`
- `[ ]` Compute sensitivity scores (single + multi-metric) for all layers
- `[ ]` Build layer type sensitivity profile:
         Group layers by type (pointwise, depthwise, head, etc.)
         Report mean + std sensitivity per type
         Save: `results/csvs/layertype_sensitivity.csv`
         Figure: `results/figures/sensitivity_heatmap.pdf` ← main study figure

**Phase B.2 — Finding 1: Metric Alignment**
- `[ ]` For each network, identify layers where:
         recall_delta > 1.5 × map_delta (recall degradation understated by mAP)
         specificity_delta > 1.5 × map_delta (specificity understated)
- `[ ]` Count: what % of layers show this pattern?
- `[ ]` Plot: scatter of map_delta vs. recall_delta for all layers
         Figure: `results/figures/finding1_metric_alignment.pdf`
- `[ ]` **Finding 1 gate:** confirmed if ≥ 1 layer type shows the pattern
         across ≥ 2 networks. If not confirmed: document honestly.
- `[ ]` Write Finding 1 in `paper/sections/finding1.tex`

**Phase B.3 — Finding 2: FLOPs Proxy Failure**
- `[ ]` Implement `flops_proxy.py`:
         For each layer: compute FLOPs-predicted speedup (ratio of
         FP4/FP16 FLOPs) vs. actual measured speedup on RTX 5080
- `[ ]` Fit linear model: actual_speedup = a × flops_ratio + b
         Compute R² and MAE across all layers and all networks
         Save: `experiments/phase_b_study/flops_proxy_analysis.csv`
         Figure: `results/figures/finding2_flops_proxy.pdf`
         (scatter: predicted vs. actual speedup, colored by layer type)
- `[ ]` Identify the arithmetic intensity threshold below which
         FP4 Tensor Cores do not engage (the "dead zone")
- `[ ]` **Finding 2 gate:** confirmed if R² < 0.65
         If R² > 0.65: FLOPs is a reasonable proxy on this hardware —
         document as negative finding, adjust APOLLO hardware loop claim
- `[ ]` Write Finding 2 in `paper/sections/finding2.tex`

**Phase B.4 — Finding 3: Inter-Layer Sensitivity Interactions**
- `[ ]` Implement `interaction.py`:
         For each network, select 20 representative layer pairs
         that share residual connections or fusion operations
         For each pair (A, B):
           Measure B's sensitivity in isolation (baseline)
           Quantize A to FP4
           Re-measure B's sensitivity
           Record delta in B's sensitivity score
- `[ ]` Aggregate: what % of layer pairs show >15% sensitivity change?
         Save: `experiments/phase_b_study/interaction_analysis.csv`
         Figure: `results/figures/finding3_interactions.pdf`
         (heatmap of sensitivity change after upstream quantization)
- `[ ]` **Finding 3 gate:** confirmed if ≥ 20% of pairs show >15% change
         in residual/fusion architectures. If not: document as negative finding.
- `[ ]` Write Finding 3 in `paper/sections/finding3.tex`

**Phase B.5 — Roofline Models and Energy**
- `[ ]` Generate roofline models via Nsight Compute for all four networks
         Show compute vs. memory bound for each layer at each precision
         Figure: `results/figures/roofline_<network>.pdf`
- `[ ]` Power-cap sweep on HOST (scripts/powercap_sweep.sh):
         Levels: 150, 200, 250, 300, 350, 400W
         Metric: fps and energy/inference at each level
         Save: `experiments/phase_b_study/powercap_<W>W.csv`
         Figure: `results/figures/pareto_power.pdf`
- `[ ]` Write implications section: `paper/sections/implications.tex`
         Three requirements derived from three findings.
         These become APOLLO's design principles.
- `[ ]` Commit: Phase B complete

**Expected deliverables:** sensitivity heatmap, metric alignment scatter,
FLOPs proxy analysis, interaction heatmap, roofline models, power Pareto.
These are §3.3–3.6 of the paper.

---

### Phase C — Greedy Tuner (Course Deliverable Ends Here)
**Maps to:** §4 baseline method + course deliverable
**Course importance:** HIGH. Demonstrates that study findings are actionable.

- `[ ]` Implement `greedy_map.py` — greedy sensitivity, mAP constraint only
- `[ ]` Implement `greedy_multimetric.py` — greedy, multi-metric constraints
- `[ ]` Implement `assignment.py` — apply, save, load precision assignments
- `[ ]` Run greedy (multi-metric) on all four networks, COCO val2017
         All constraints: mAP≤0.5, recall≤0.3, specificity≤0.05
         Hardware target: latency
         Save: `experiments/phase_c_greedy/greedy_results.csv`
- `[ ]` Ablation: greedy_map vs. greedy_multimetric
         Does multi-metric constraint find better assignments?
         This tests Finding 1 via a simple method.
         Save: `experiments/phase_c_greedy/greedy_ablation.csv`
- `[ ]` Compare greedy vs. TensorRT AMP on all four networks
         Report all metrics + hardware metrics
         Table: `results/tables/greedy_vs_tensorrt.tex`
- `[ ]` Write course report:
         §1 Intro, §2 Background, §3 Study (B.1–B.5),
         §4 Greedy Tuner (Phase C), §5 Results, §6 Conclusion + Future Work
         Future work section describes APOLLO
- `[ ]` Commit: Phase C complete — COURSE DELIVERABLE COMPLETE

---

### Phase D — APOLLO Framework (Post-Course, Paper)
**Maps to:** §4 APOLLO
**Begins after course submission.**

- `[ ]` Implement `history_encoder.py` — Transformer encoder
- `[ ]` Implement `policy.py` — APOLLOPolicy MLP
- `[ ]` Implement `layer_features.py` — LayerFeatures extraction for all networks
- `[ ]` Implement `constraints.py` — multi-metric constraint tracking
- `[ ]` Implement `tuner.py` — full APOLLO loop
- `[ ]` Generate training trajectories:
         Run greedy + random on YOLOv9-C + YOLOv10-M
         5 constraint budgets × 2 hardware targets × 10 seeds = 200 trajectories
         Add subnetwork and synthetic layer trajectories
         Save: `experiments/phase_d_apollo_training/trajectories/`
- `[ ]` Implement `train.py` — REINFORCE training loop
- `[ ]` Train APOLLO policy on YOLOv9-C + YOLOv10-M trajectories
         Validate on held-out trajectories from same networks
         Save best checkpoint: `experiments/phase_d_apollo_training/policy.pt`
- `[ ]` Verify in-context learning:
         Compare APOLLO with empty history (step 1) vs. 10 observations
         Policy should make better decisions with more history
- `[ ]` Commit: Phase D complete

---

### Phase E — Full Evaluation (Post-Course, Paper)
**Maps to:** §5 Experiments

- `[ ]` **Main results table** — all methods on all four networks, COCO val2017:
         Random, Greedy-mAP, Greedy-MM, TensorRT, AIMET, HAWQ, APOLLO
         All metrics + all hardware metrics
         Table: `results/tables/main_results.tex`

- `[ ]` **APOLLO ablation table** (tests all three findings):
         A3 (no hardware loop), A4 (no history), A5 (no multi-metric), A6 full
         Table: `results/tables/apollo_ablation.tex`

- `[ ]` **Search efficiency experiment:**
         For each method: how many evaluations to reach within 5% of oracle?
         APOLLO should require fewer evaluations than Bayesian optimization
         Figure: `results/figures/search_efficiency.pdf`

- `[ ]` **Transfer experiment** (zero-shot to unseen architectures):
         APOLLO trained on YOLOv9-C + YOLOv10-M
         Applied zero-shot to YOLOv11-M + Gold-YOLO-L
         Compare vs. greedy baseline on same networks
         Figure: `results/figures/transfer.pdf`

- `[ ]` **Generalization experiment** (Objects365 + KITTI):
         Apply COCO-tuned APOLLO assignment to Objects365 and KITTI
         Without re-tuning — does the assignment transfer?
         Table: `results/tables/generalization.tex`

- `[ ]` **Per-class analysis** (8 focus classes):
         Show how APOLLO's assignment affects each class
         Specifically: person, car, bicycle (robotics-relevant)
         Figure: `results/figures/per_class.pdf`

- `[ ]` Commit: Phase E complete

---

### Phase F — Paper Assembly (Post-Course)

- `[ ]` Download Objects365 val (50K) + KITTI detection
- `[ ]` Run final numbers on COCO test-dev (submitted to eval server)
- `[ ]` Polish all figures to publication quality (consistent fonts/colors)
- `[ ]` Generate all LaTeX tables automatically from CSVs
- `[ ]` Write full `paper/main.tex` — target 9 pages + references
- `[ ]` Internal review: verify every claim traces to a result row in CSVs
- `[ ]` Verify all three finding gates were met (or documented if not)
- `[ ]` Update README with all final numbers
- `[ ]` Commit: Phase F complete — paper ready for submission

---

## 📊 Project Status

**Current Phase:** Phase A — setup scaffold in progress
**Last Updated:** 2026-06-15T06:29:07-05:00
**Last Action:** Audited the Python and shell scaffold against the new manual;
                 added absolute FPPI to `ResultRow`, made constraint checks
                 accept result rows, added Phase B scope-gate coverage, and
                 added `--output-dir` support to experiment entrypoints.
**Next Action:** Build `apollo:latest` → verify CUDA 12.8 and FP4 support
                 (`torch.float4_e2m1fn` on sm_100) inside Docker →
                 download COCO → download network weights → run FP16 baselines

### Phase Checklist
```
Phase A: Setup + Baselines           [~] 2/11 tasks ← Start here
Phase B: Characterization Study      [ ] 0/16 tasks ← Core course work
Phase C: Greedy Tuner                [ ] 0/8  tasks ← Course deliverable ends
Phase D: APOLLO Framework            [ ] 0/10 tasks ← Paper, post-course
Phase E: Full Evaluation             [ ] 0/8  tasks ← Paper
Phase F: Paper Assembly              [ ] 0/7  tasks ← Paper
```

### Environment Status
```
GitHub repo created:                  [x] Yes
Docker image built:                   [ ] No
CUDA 12.8 verified:                   [ ] No
RTX 5080 visible in Docker:           [ ] No
FP4 (torch.float4_e2m1fn) verified:   [ ] No  ← CRITICAL, check first
COCO val2017 downloaded:              [ ] No
Network weights downloaded:           [ ] No
  - YOLOv9-C:                         [ ] No
  - YOLOv10-M:                        [ ] No
  - YOLOv11-M:                        [ ] No
  - Gold-YOLO-L:                      [ ] No
RAPL path found:                      [ ] No  ← record path here
NVML energy counter verified:         [ ] No
ncu (Nsight Compute) available:       [ ] No
FP16 baselines match published ±0.3:  [ ] No
minival calibration r > 0.95:         [ ] No
```

---

## 📈 Study Findings

*(Claude Code fills every cell as experiments complete.
Every finding stated as: confirmed / not confirmed / partially confirmed
with the specific quantitative evidence.)*

### Phase A: FP16 Baselines (Must Match Published ± 0.3 mAP)

| Network | Published mAP | Measured mAP | Delta | Status |
|---|---|---|---|---|
| YOLOv9-C | 53.0 | — | — | Not run |
| YOLOv10-M | 51.1 | — | — | Not run |
| YOLOv11-M | 51.5 | — | — | Not run |
| Gold-YOLO-L | 51.8 | — | — | Not run |

### Phase A: minival Calibration

| Network | Sensitivity correlation (minival vs val2017) | Gate (>0.95) |
|---|---|---|
| YOLOv9-C | — | Not run |
| YOLOv10-M | — | Not run |

### Phase B: Finding 1 — Metric Alignment

**Gate: ≥1 layer type shows recall/specificity delta > 1.5× mAP delta
across ≥2 networks**

| Network | Layer type | mAP delta FP4 | Recall delta FP4 | Ratio | Pattern? |
|---|---|---|---|---|---|
| YOLOv9-C | pointwise | — | — | — | — |
| YOLOv9-C | depthwise | — | — | — | — |
| YOLOv9-C | head | — | — | — | — |
| YOLOv11-M | PSA neck | — | — | — | Hypothesis: yes |
| **Finding 1** | | | | | **Not confirmed yet** |

### Phase B: Finding 2 — FLOPs Proxy Failure

**Gate: R² < 0.65 for linear FLOPs-to-speedup model**

| Network | R² (FLOPs → actual speedup) | MAE | Gate (<0.65)? |
|---|---|---|---|
| YOLOv9-C | — | — | Not run |
| YOLOv10-M | — | — | Not run |
| YOLOv11-M | — | — | Not run |
| Gold-YOLO-L | — | — | Not run |
| **Finding 2** | | | **Not confirmed yet** |

### Phase B: Finding 3 — Inter-Layer Interactions

**Gate: ≥20% of residual/fusion layer pairs show >15% sensitivity change**

| Network | Pairs measured | Pairs >15% change | % affected | Gate (>20%)? |
|---|---|---|---|---|
| YOLOv9-C | — | — | — | Not run |
| Gold-YOLO-L | — | — | — | Hypothesis: strong (GD) |
| **Finding 3** | | | | **Not confirmed yet** |

### Phase C: Greedy vs. TensorRT (Course Deliverable Key Result)

| Method | Network | mAP↓ | Recall↓ | Spec↓ | FPS↑ | Energy↓ |
|---|---|---|---|---|---|---|
| TensorRT AMP | YOLOv9-C | — | — | — | — | — |
| Greedy-MM | YOLOv9-C | — | — | — | — | — |
| TensorRT AMP | YOLOv11-M | — | — | — | — | — |
| Greedy-MM | YOLOv11-M | — | — | — | — | — |

### Phase E: APOLLO Main Results (Paper Key Result)

*(Fill after Phase E)*

| Method | mAP drop | Recall drop | Spec drop | FPS gain | Evaluations |
|---|---|---|---|---|---|
| Random | — | — | — | — | — |
| Greedy-MM | — | — | — | — | — |
| TensorRT | — | — | — | — | — |
| HAWQ | — | — | — | — | — |
| **APOLLO** | — | — | — | — | — |

---

## ⚠️ Known Issues & Decisions

### Open Issues
- [ ] FP4 PyTorch support: verify `torch.float4_e2m1fn` on sm_100 — if
      unavailable in PyTorch 2.4, fall back to CUTLASS FP4 kernels directly
- [ ] Gold-YOLO-L: Huawei repo may require custom installation — test in Docker
- [ ] RAPL path: probe after first Docker run, record here
- [ ] ncu availability: check if Docker has access or needs host binary

### Closed Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Study reference points | R0–R4 (FP16, FP8, FP4 uniform, oracles) | Anchors that make measurements interpretable — not competitors. Study does not beat reference points, it measures relative to them. |
| Study external comparisons | Analytical only (TensorRT heuristic rules, prior Hopper FP8 papers) | Cited in §2 Background to establish novelty — not run as runtime benchmarks in Phase B. Category error to include them in study results tables. |
| APOLLO competitive baselines | TensorRT, INC, AIMET, HAWQ (Phases C and E only) | Systems solving the same assignment problem — run head-to-head. Irrelevant to Phase B study. |
| Three findings | Metric alignment, FLOPs proxy, interactions | Each traces to a specific APOLLO design decision |
| APOLLO Component 1 | Multi-metric constraints | Direct answer to Finding 1 |
| APOLLO Component 2 | Hardware-in-loop measurement | Direct answer to Finding 2 |
| APOLLO Component 3 | History encoder + in-context adaptation | Direct answer to Finding 3 |
| Policy training | REINFORCE (policy gradient) | Discrete action space; sparse reward; no differentiable environment |
| Inference adaptation | In-context via history encoder only | No gradient updates at inference; deployable; generalizable |
| minival for sweeps | 200 images, calibrate first | Speed vs. fidelity tradeoff; calibration r>0.95 justifies it |
| Energy in reward | Not used — reported only | Too slow for per-step reward signal; NVML needs N=200 passes |
| Networks | YOLOv9-C, v10-M, v11-M, Gold-YOLO-L | 2024 ECCV/NeurIPS/ICLR papers; distinct arch innovations; all CNN |
| Course deliverable | Phases A–C only | Full characterization + greedy tuner is complete HPC contribution |
| APOLLO scope | Phases D–F, post-course | Keeps course deliverable tractable; APOLLO is paper extension |
| Finding gates | Quantitative thresholds pre-specified | Prevents HARKing (hypothesizing after results known) |
| Scaffold validation | Lightweight smoke tests before long experiments | Prevents launching dataset/GPU runs before Docker, weights, and FP4 support are verified |
| FPPI result schema | Store both `fppi` and `fppi_delta` in `ResultRow` | Absolute FPPI is required for reporting and constraints; delta records degradation from FP16. |

---

## 📚 Verified References

```bibtex
@inproceedings{wang2024yolov9,
  title={YOLOv9: Learning What You Want to Learn Using
         Programmable Gradient Information},
  author={Wang et al.}, booktitle={ECCV}, year={2024}
}
@inproceedings{wang2024yolov10,
  title={YOLOv10: Real-Time End-to-End Object Detection},
  author={Wang et al.}, booktitle={NeurIPS}, year={2024}
}
@inproceedings{wang2024goldyolo,
  title={Gold-YOLO: Efficient Object Detector via
         Gather-and-Distribute Mechanism},
  author={Wang et al.}, booktitle={ICLR}, year={2024}
}
@misc{ultralytics2024yolov11,
  title={Ultralytics YOLOv11},
  author={Ultralytics}, year={2024},
  url={https://github.com/ultralytics/ultralytics}
}
@article{blackwell_microbench_2025,
  note={arXiv:2507.10789. FP8 instability on GB203.
        Cites for Finding 2 motivation.}
}
@manual{blackwell_tuning_guide,
  title={NVIDIA Blackwell Tuning Guide}, organization={NVIDIA},
  note={FP4 Tensor Core thresholds. sm_100 specs.}
}
@inproceedings{lin2014coco,
  title={Microsoft COCO: Common Objects in Context},
  author={Lin et al.}, booktitle={ECCV}, year={2014}
}
@inproceedings{shao2019objects365,
  title={Objects365: A Large-Scale, High-Quality Dataset for Object Detection},
  author={Shao et al.}, booktitle={ICCV}, year={2019}
}
@inproceedings{dong2019hawq,
  title={HAWQ: Hessian AWare Quantization of Neural Networks
         With Mixed-Precision},
  author={Dong et al.}, booktitle={ICCV}, year={2019}
}
@manual{tensorrt_amp,
  title={TensorRT Developer Guide: Automatic Mixed Precision},
  organization={NVIDIA},
  note={Primary external baseline.}
}
```

---

## 🛠️ Coding Standards

```python
# Python rules:
# 1. --config and --output-dir on every script
# 2. logging module, not print
# 3. Save ResultRow to results/csvs/ immediately — never lose data
# 4. Type hints + dataclasses everywhere
# 5. Every precision operation: save original weights, restore after
#    (never leave a model in a degraded state)
# 6. Graceful degradation for energy/RAPL if unavailable
# 7. Reference point vs. baseline language in ALL code:
#    Phase B (study): use reference point language
#      CORRECT:   "throughput_gain_vs_fp16", "map_delta_from_fp16"
#      INCORRECT: "outperforms_fp16", "beats_fp8"
#      CORRECT log: "Measuring FP4 sensitivity relative to FP16..."
#      INCORRECT log: "Benchmarking FP4 against FP16..."
#    Phase C/E (system): use competitive language
#      CORRECT:   "apollo_vs_tensorrt_fps_gain"
#      CORRECT log: "Comparing APOLLO against TensorRT AMP..."
# 8. CSV column names enforce the distinction:
#    Study CSVs:  "fp16_map", "fp8_map", "fp4_map",
#                 "fp8_map_delta", "fp4_map_delta"
#    System CSVs: "tensorrt_map", "apollo_map",
#                 "apollo_vs_tensorrt_fps_gain"
```

```cuda
# CUDA rules (for any custom kernels, Phase D+):
# sm_100 only — RTX 5080 GB203
# FP4 via CUTLASS if torch.float4_e2m1fn unavailable
# cudaEvent_t for all timing: warmup 10, measure 100, MEDIAN+P95
```

---

## 🔄 Agent Workflow Loop

```
1. Read this CLAUDE.md fully.
2. Identify next task from Phase Checklist.
3. Check scope: is this task in the course deliverable (A-C)
   or paper extension (D-F)? Do not start D-F before C is complete.
4. Execute inside Docker.
5. If a finding gate is reached: document result, update Finding status.
6. If broken: document in Known Issues, record decision.
7. Update CLAUDE.md: timestamp + Status + Findings + Decisions.
8. Update README.md.
9. git add -A && git commit -m "..." && git push origin main
10. Report to Sameer: what was found, what is next, decisions needed.
```

**Pause and ask Sameer before:**
- Any finding gate result (confirmed / not confirmed)
- FP4 support unavailable in PyTorch (need to discuss fallback)
- minival calibration r < 0.90 (need to discuss subset size)
- Any APOLLO training instability (reward not improving after 50 epochs)
- Any experiment > 6 hours
- Any submission action

---

## 📝 README Guidelines

Required sections at all times:
1. Title + one-liner + badges
2. Abstract — study framing + APOLLO proposal + key findings
   (update with real numbers as they arrive)
3. The three findings — one paragraph each, updated with real evidence
4. Main results table — Greedy vs. TensorRT (after Phase C),
   APOLLO vs. all baselines (after Phase E)
5. Sensitivity heatmap figure (placeholder → real after Phase B)
6. System architecture diagram (APOLLO loop)
7. Quick Start — exact Docker commands to reproduce main result
8. Dataset download instructions
9. Network weights download instructions
10. Project Status checklist (course vs. paper boundary marked)
11. BibTeX
12. License

---

## 🖥️ Hardware

```
GPU:  RTX 5080 (GB203, Blackwell, sm_100)
      16GB GDDR7 | ~960 GB/s BW | 228KB shared mem/SM
      FP4: 448T | FP8: 224T | FP16: 112T FLOPS
      CUDA 12.8+ | Driver 565+
      PyTorch 2.4+ for torch.float4_e2m1fn support

CPU:  Ryzen 9 9800X3D (3D V-Cache)
      RAPL: /sys/class/powercap/amd_energy/ (record exact path)
```

---

## ✅ Course Deliverable Checklist (Phases A–C)

```
Setup (Phase A)
[ ] Docker builds from scratch
[ ] RTX 5080 verified, FP4 support verified
[ ] COCO val2017 + minival downloaded and verified
[ ] All four network weights downloaded
[ ] FP16 baselines match published ± 0.3 mAP
[ ] minival calibration r > 0.95

Characterization Study (Phase B)
[ ] Per-layer sensitivity sweep complete (all networks × all layers × FP8+FP4)
[ ] Sensitivity heatmap figure generated
[ ] Finding 1: metric alignment — confirmed or documented
[ ] Finding 2: FLOPs proxy — R² value reported, gate documented
[ ] Finding 3: interactions — % of pairs reported, gate documented
[ ] Roofline models generated for all four networks
[ ] Power-cap Pareto sweep complete
[ ] All three implications written in paper draft

Greedy Tuner (Phase C)
[ ] Greedy multi-metric tuner implemented and evaluated
[ ] Greedy vs. TensorRT comparison table complete
[ ] All metrics reported (mAP, recall, specificity, FPPI, LAMR)
[ ] All hardware metrics reported (latency, energy, memory, BW)

Paper/Report
[ ] Study language for findings, proposal language for APOLLO description
[ ] Three findings clearly stated with quantitative evidence
[ ] Each finding gates documented (confirmed/not confirmed)
[ ] APOLLO described in future work (not overclaimed in course report)
[ ] All three finding-to-APOLLO-component connections explicit
[ ] No hallucinated references
```

---

*Last updated: 2026-06-15T06:29:07-05:00*
*Phase: Phase A setup scaffold*
*Next: Build apollo:latest → verify FP4 support → download COCO →
       download weights → run FP16 baselines*
