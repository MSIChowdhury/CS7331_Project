# AGENTS.md

**Bottleneck Migration Under Backbone Quantization in LiDAR 3D
Object Detection Pipelines on Blackwell GPUs** (internal short name:
BMQ). Does quantizing a LiDAR 3D detection backbone actually make
the pipeline faster, or does the bottleneck just migrate somewhere
else — and does that answer hold across different pipelines and
datasets? Characterization study (RTX 5080, Blackwell sm_100) across
4 committed pipeline×dataset configurations (including a CNN-vs-
transformer backbone comparison), plus a committed online autotuner
that reacts to the migration — one version rule-based, one version
using reinforcement learning (specifically tabular Q-learning, not
deep RL — no neural network). Solo CS7331 project.

**Sequencing: Phase 0 (pilot) runs first, produces the proposal
(1-2 pages, due Oct 31) AND the compute-hour estimate the proposal
requires. Do not start Phase A until the proposal is submitted and
Sameer confirms it.** Full spec, figure catalog, and status are in
`docs/`.

## Setup

```bash
docker build -t bmq:latest .

docker run --gpus all --rm -it \
  -v $(pwd):/workspace \
  -v /your/kitti:/data/kitti:ro \
  -v /your/nuscenes:/data/nuscenes:ro \
  -v /sys/class/powercap:/sys/class/powercap:ro \
  --name bmq-dev bmq:latest bash
```

Never run anything on the host. If a dependency is missing, add it
to the Dockerfile and rebuild.

## Verify Before Doing Anything Else

```bash
docker run --gpus all --rm bmq:latest python -c \
  "import torch; print(torch.cuda.get_device_name()); print(hasattr(torch, 'float4_e2m1fn'))"
docker run --gpus all --rm bmq:latest python -c "import pcdet; print(pcdet.__version__)"
docker run --gpus all --rm bmq:latest python -c "import nuscenes; print(nuscenes.__version__)"
docker run --gpus all --rm bmq:latest which perf ncu
```

Use **OpenPCDet** for PointPillars/CenterPoint/DSVT — don't implement
detectors from scratch. If `float4_e2m1fn` is `False`: not a blocker
for Phase 0 (INT8 only). Document any gap in `docs/STATUS.md`.

## Phase 0 — Proposal Pilot (do this first)

Goal: one real measured result, one compute-hour estimate for the
proposal's required resource statement, and one synthesis table.
Full spec in `docs/METHODOLOGY.md` → "Phase 0". Scope: PointPillars/
KITTI only, FP16 vs. INT8 only, ~50-100 frames, latency only — the
narrow pilot, not a preview of the full 3-config study. Use its
measured per-frame time to extrapolate total GPU-hours for the full
tiered sweep (4 configs × 6 precision tiers × sweep frames) — this
number goes directly into the proposal's computing-resources section.

**Gate: do not proceed to Phase A until the proposal is submitted.**

## Architecture (not inferable from empty repo)

```
src/pipeline/       OpenPCDet wrapper, stage isolation/ablation harness, per-config
src/pipeline/replay_harness.py   async producer/consumer for real-time replay (Phase C, IROS-facing)
src/autotuner/       rule-based decision table + tabular Q-learning (both committed)
src/metrics/          detection (dataset-native: KITTI IoU-AP, nuScenes center-distance mAP/NDS) + hardware
src/profiling/         perf stat / taskset wrappers (CPU stages), Nsight Compute wrappers (GPU backbone)
src/data/              KITTI loader + nuScenes loader (nuscenes-devkit)
experiments/phase_0_pilot/   pilot-only, PointPillars/KITTI, FP16 vs INT8
proposal/proposal.tex        1-2 pages — Problem/Goals, Methodology, Experimental Setup, Compute Resources
report/report.tex            final report, ≤10 pages + refs, ACM conference template
docs/METHODOLOGY.md   full spec — configs, spectrum, Observations E1-E4, autotuner (incl. robustness), HPC tooling
docs/FIGURES.md        the only committed figures/tables
docs/STATUS.md         phase checklist + findings — update every session
```

**Committed configurations (one GPU throughout — RTX 5080 only):**
```
Tier 1 (deep-dive):        PointPillars + KITTI  — full sweep, full autotuner dev
Tier 2 (pipeline ctrl):    CenterPoint + KITTI    — same dataset, sparse CNN backbone
Tier 2 (dataset ctrl):     PointPillars + nuScenes — same pipeline, 32-beam/different density
Tier 2 (arch-class ctrl):  DSVT + KITTI            — transformer backbone, not CNN at all —
                                                     strongest generalization test
Stretch:                   CenterPoint + nuScenes  — joint pipeline+dataset cell
Stretch (optional):        DSVT + nuScenes         — joint arch-class+dataset cell
```
The claim is backbone-architecture-agnostic, not CNN-specific — DSVT
tests this directly, not just as an extra data point.
KITTI uses IoU-based 3D AP; nuScenes uses center-distance mAP + NDS
(different protocols — use each dataset's native evaluation, don't
force one metric definition onto the other). Hardware metrics
(latency/energy/time-share) ARE directly comparable across configs
and are the primary cross-config comparison axis.

## Scope Discipline — Read Before Proposing or Accepting Any Addition

This project has been rescoped multiple times already: RL policy
with a trained history encoder → ILP baseline + two extensions →
pure characterization study → multi-network → multi-config → DSVT →
real-time replay. Every one of those changes happened because a
literature check revealed the originally-proposed piece either
already existed (RL-based mixed-precision search is HAQ; ILP-based
mixed-precision assignment is HAWQ-V3; learned quantization-aware
adaptive routing is QuantPipe/QPART) or added complexity
disproportionate to what it contributed. Before adding any new
component, technique, config, or evaluation axis:

1. State the addition as one precise, falsifiable sentence — not a
   vague enhancement ("make the autotuner smarter") but a specific,
   testable claim ("does X hold when Y changes").
2. Check whether it already exists in the literature. If it does,
   cite it and either don't build it, or build only the narrow,
   precise extension that's actually new (see: the corrections
   toolkit, TQL's kernel-weighting upgrade — both are established
   techniques, applied/paired in a new way, never presented as
   invented from scratch).
3. If genuinely new, confirm it's real work — a measurement, a
   finding, a narrow extension — not decorative complexity added to
   make the project look more sophisticated.
4. Default to NOT adding it. Every addition currently in this
   project (TQL, corrections, DSVT, real-time replay) passed this
   check explicitly and is documented in `docs/STATUS.md`'s
   Decisions Log with its rationale. New ones should be held to the
   same bar, not waved through because the project has grown before.

Adding layers of scope without this check is the single biggest risk
to this project's timeline and credibility — it is always easier to
add "one more thing" than to say no, and this project has already
had to walk something back for exactly this reason more than once.

## Hard Rules

- Don't start Phase A until the proposal is submitted.
- Backbone precision is **exogenous** — swept by the study, never
  chosen by the autotuner. If a task starts making the autotuner
  also pick precision, stop.
- **Tabular Q-learning (TQL) autotuner is COMMITTED, not stretch —
  this is reinforcement learning.** Q-learning is an RL algorithm;
  "tabular" describes how Q-values are represented/estimated, not
  whether RL is happening. It's kernel-weighted/instance-based
  (store real observations, estimate Q via distance-weighted k-NN at
  decision time), not a plain hash-table EMA — this generalizes to
  nearby unseen states instead of defaulting to zero. Still no
  neural network: no weights, no gradient descent, no backprop, just
  kernel-weighted lookup over stored experience (bounded/FIFO-capped
  memory, KD-tree query, sub-millisecond). "Robust" is a 7-point
  checklist, not a vibe: multi-seed (mean±std, not one run), held-out
  train/eval split, hyperparameter sensitivity (sigma/k/epsilon
  grid), safety-violation count during online exploration (report the
  actual number, target ~0), oracle-gap comparison, cross-tier
  zero-shot transfer test (train on Tier 1, evaluate on all three
  Tier 2 configs without retraining — including the CNN-to-
  transformer transfer to DSVT, the hardest case), and
  convergence/estimate-stability speed (how many new observations
  until Q-estimates stabilize).
  Never build deep RL or a trained neural policy for this — stays
  instance-based/non-parametric.
- Measurement: `cudaEvent_t`, warmup 10, measure 100, median+p95.
  Energy: NVML (N=200, idle-subtracted) + AMD RAPL. Add `perf stat`
  (pinned via `taskset`) for CPU-side stages, and Nsight Compute
  (`ncu`) for the GPU backbone kernel at each precision tier — this
  is what explains *why* E1's Amdahl gap exists (compute-bound vs.
  memory-bound), not just that it exists.
- Sweep set: fixed 200–500 frames per config for the precision ×
  stage-ablation grid. Full val split only for final reported
  accuracy numbers, per dataset's native protocol.
- Produce exactly the items in `docs/FIGURES.md`.
- **Real-time replay is a Phase C addition, time-boxed to ~1 week.**
  Never trust or report frame-drop numbers before the drop-detection
  logic passes its synthetic-slow-config sanity check — treat this
  with the same seriousness as an Observation threshold. Batch-mode
  results (Phase B) remain correct for Observations E1-E4 and are
  never replaced by replay results. If the async harness proves
  buggy within budget, fall back to batch-mode-only and note replay
  as future work rather than letting it displace committed scope.

## Definition of Done (per phase task)

- [ ] Result saved to `results/csvs/` (or `experiments/phase_0_pilot/`
      for Phase 0) as a `ResultRow`, tagged with pipeline+dataset
- [ ] Corresponding figure/table generated (`.pdf` + `.png`), caption
      added to `results/figures/captions.yaml`
- [ ] `docs/STATUS.md` updated: phase checklist, findings, timestamp
- [ ] `git add -A && git commit -m "<type>(<scope>): <desc>" && git push`
      — never push raw datasets or weights >100MB.

## Stop and Ask Before

- Phase 0 pilot result comes in (stage-share shift + compute-hour estimate)
- Moving from Phase 0 to Phase A (confirm proposal is submitted)
- Any Observation E1–E4 result comes in, for any config
- FP4 native kernel support is unavailable for a backbone
- Q-learning safety-violation count is nonzero (investigate before continuing)
- Starting the CenterPoint+nuScenes stretch config
- Real-time replay's drop-detection sanity check fails, or the async
  harness isn't converging within the ~1 week budget
- Any experiment running >4 hours
- Proposal or report submission
