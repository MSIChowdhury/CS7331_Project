# BMQ — Bottleneck Migration Under Backbone Quantization

**Bottleneck Migration Under Backbone Quantization in LiDAR 3D Object Detection
Pipelines on Blackwell GPUs**

An individual CS7331 (High-Performance Computing) project by **MD Sameer Iqbal
Chowdhury**, instructed by **Dr. Apan Qasem**.

Does a faster quantized backbone make the complete LiDAR perception pipeline
faster—and can a controller recover time left in downstream processing?

[Current proposal (PDF)](proposal/proposal.pdf) ·
[LaTeX source](proposal/proposal.tex) · [Project status](STATUS.md) ·
[Pilot results](experiments/phase_0_pilot/run/REVIEW.md)

## Current state

**Proposal submitted; Phase A setup started.** Sameer confirmed submission on
September 29, 2026 and requested gradual, phase-by-phase progress. The existing
container, CUDA NMS, profiling counters, NVML and RAPL access checks pass.
The official nuScenes PointPillar checkpoint strictly loads. Pretrained SECOND/KITTI now passes real-frame GPU inference and replaces
CenterPoint/KITTI as the sparse-CNN control. DSVT weights, nuScenes data, and
remaining precision checks are unresolved.
See [Phase A evidence and reproduction](experiments/phase_a_setup/README.md).
Phase B awaits completed setup and a Phase A review.

- Completed: official KITTI pilot subset/checkpoint setup, Docker environment,
  PointPillars wrapper, TensorRT FP16/INT8 backbone execution, timing and stage
  ablations, saved measurements, and proposal figure.
- Planned, not implemented/evaluated: the BMQ Q-learning/rule-based controllers,
  their baselines and ablations, the full precision/configuration sweep,
  detection accuracy, energy/profiling studies, and replay validation.
- Current planning budget: **approximately 85 local GPU-reservation hours**,
  not hours already consumed. See the [itemized evaluation budget](proposal/EVALUATION_BUDGET.md).

## Latest measured results

Measured September 21, 2026: PointPillars/KITTI on an RTX 5080, batch one.
The pilot uses **50 validation frames** and **50 disjoint training frames for
calibration**, with 10 warmups and 100 measurements per frame/condition.

| Measurement | FP16 backbone | INT8 backbone |
|---|---:|---:|
| End-to-end median | 6.813 ms | 6.556 ms |
| End-to-end p95 | 8.868 ms | 8.564 ms |
| Backbone marginal contribution | 0.935 ms | 0.682 ms |
| Preprocessing + transfer share | 56.22% | 58.56% |

**Interpretation:** the backbone contribution fell **27.0%**, while total median
latency fell **3.76%**. Preprocessing/transfer remained dominant: the pilot
does **not** show a change in bottleneck identity or establish the full study's
Amdahl-gap hypothesis. It is consistent with a small overall benefit when
the backbone occupies only about 14% of baseline time.

![PointPillars/KITTI pilot stage shares and latency comparisons](results/figures/pilot_stage_share.png)

Only backbone precision changes; both tiers use TensorRT, while PFN and the
head remain FP32. Native INT8 covers 16 of 19 convolution layers, with
floating-point fallbacks. Wall timing includes preprocessing/transfers but
excludes disk reads. Stage contributions are paired full-minus-ablated
per-frame median differences; they are not an exact additive decomposition.

**Detection accuracy is untested.** Single-calibration-frame relative feature
L2 differences versus native FP32 were approximately 0.090 (FP16) and 0.816
(INT8). These are not AP losses and do not establish quality preservation.
This is one pilot run with unlocked GPU clocks; repetitions do not turn
50 scenes into thousands of independent scenes.

Results and provenance:
[review](experiments/phase_0_pilot/run/REVIEW.md),
[summary](experiments/phase_0_pilot/run/summary.json),
[600 result rows](experiments/phase_0_pilot/run/results.csv),
[60,000 wall/CUDA measurement pairs](experiments/phase_0_pilot/run/samples.csv),
[frame manifest](experiments/phase_0_pilot/data_manifest.json), and
[environment/run metadata](experiments/phase_0_pilot/run/metadata.json).

## Proposed study

### Part I — Characterization

Measure precision-dependent stage costs, compare total speedup against an
Amdahl prediction, and use CPU/GPU profiling to investigate the causes.

| Configuration | Role | Measured so far |
|---|---|---|
| PointPillars + KITTI | Deep dive | FP16/INT8 latency pilot only |
| SECOND + KITTI | Sparse-CNN pipeline control (authorized substitution) | FP32 setup smoke passed |
| PointPillars + nuScenes | Dataset control | Not yet |
| DSVT + KITTI | Transformer control | Not yet |

Planned backbone tiers: FP16, BF16, FP8, INT8, FP4, INT4, with native coverage,
fallbacks, and unsupported tiers disclosed. Use fixed 200–500-frame sweep sets;
full validation splits provide KITTI 3D AP or nuScenes mAP/NDS. Hardware metrics
are the cross-configuration comparison axis; native accuracy protocols differ.

### Part II — Control

Propose a bottleneck-aware Q-learning controller with **kernel-weighted,
similarity-based value estimates**, using bootstrapped TD targets and bounded
experience memory. No neural policy is trained, and precision remains exogenous.

The five actions set CPU/GPU NMS placement or score threshold 0.3/0.5/0.7;
each changes one knob and preserves the other. State uses completed-frame
timings, bottleneck identity, workload density, precision, and current settings.
A training-only quality lookup supports decisions; held-out AP is evaluation
only. Switching costs, useful future credit, safety, and transfer remain to be
measured—not results of the pilot.

**Baselines:** conventional discrete-table Q-learning, rule-based control,
fixed/no-tuning configurations, OpenPCDet/TensorRT defaults, and a matched
hindsight sequence reference.

**Matched ablations:** discrete versus kernel value representation, uniform
versus distance-weighted neighbors, removal of bottleneck features, and
gamma=0 versus discounted learning. Use disjoint train/validation/test data,
five paired seeds, overhead-inclusive latency, violation counts, and frozen
zero-shot transfer to the three controls.

The contribution sought is a characterization study supporting this control
formulation, not invention of Q-learning or kernel RL. See the
[learning review](proposal/LEARNING_REVIEW.md) and
[full methodology](METHODOLOGY.md). Replay remains a later, time-boxed validation
task; frame-drop results require synthetic drop-accounting checks first.

## Compute resources and budget

Local RTX 5080 (**16 GB, compute capability 12.0 / sm_120**) and AMD Ryzen 7
9800X3D, running in Docker. No ACCESS/NRP allocation is requested.

| Planned work | Estimated hours |
|---|---:|
| Characterization | 12.03 |
| Calibration/reference profiling | 14.44 |
| Learning development and ablations | 2.87 |
| Held-out comparisons | 1.09 |
| Paced replay reservation | 2.08 |
| Subtotal | 32.53 |
| With 2.5× contingency | 81.31 |
| Rounded reservation budget | **85** |

This extrapolates from the measured pilot; heavier pipelines and precision
implementations may cost more. Replay includes paced wall time, not continuous
GPU activity. Downloads, builds, and checkpoint training are excluded.
[Assumptions and formulas](proposal/EVALUATION_BUDGET.md) are explicit.
The saved pilot's **30.09-hour** estimate is historical and has not been
overwritten; it is superseded for current proposal planning.

## Reproduce and navigate

All Python, installations, and experiments run in Docker; do not install
project dependencies on the host. The [pilot instructions](experiments/phase_0_pilot/README.md)
document image builds, official data/checkpoint setup, environment checks,
smoke tests, and timing commands. Raw datasets, weights, and engines are not
distributed through Git.

Build the current proposal from the repository root using the TeX Live image:

~~~bash
docker run --rm -v "$PWD":/workspace -w /workspace/proposal texlive/texlive:latest \
  sh -c 'pdflatex -interaction=nonstopmode -halt-on-error proposal.tex && pdflatex -interaction=nonstopmode -halt-on-error proposal.tex'
~~~

The proposal figure is the tracked asset in results/figures; no separate
Figures directory is required. Build output is proposal/proposal.pdf.

| Location | Purpose |
|---|---|
| [proposal/](proposal/) | Current proposal, literature/design notes, itemized budget |
| [experiments/phase_0_pilot/](experiments/phase_0_pilot/) | Pilot protocol, manifests, measured results |
| [src/pipeline/](src/pipeline/) | OpenPCDet wrapper, TensorRT adapter, pilot result schema |
| [scripts/](scripts/) | Data preparation, environment verification, pilot run/summary |
| [tests/test_phase0.py](tests/test_phase0.py) | Pilot protocol and accounting checks |
| [results/figures/](results/figures/) | Pilot PDF/PNG and captions |
| [METHODOLOGY.md](METHODOLOGY.md) | Detailed design and measurement protocol |
| [FIGURES.md](FIGURES.md) | Five committed full-study figures and six tables |
| [STATUS.md](STATUS.md) | Phase checklist, findings, decisions |
| [AGENTS.md](AGENTS.md) | Operating rules and phase/submission gates |

Specification documents live at the root; legacy docs/ references in AGENTS.md
refer to these files. Its old sm_100 label is superseded by measured sm_120.

The repository contains only the implemented BMQ pilot and its supporting
proposal, specifications, tests, and measured evidence. Superseded project code,
configurations, tests, and paper scaffolding have been deleted, not archived.
The non-neural learning controller, comparison baselines, full-study metrics,
profiling wrappers, and replay harness remain planned work; no placeholder
implementations are included. The retained test suite contains nine pilot tests.

**Next:** review and submit the current proposal, confirm submission, then begin
Phase A with baseline/quantized accuracy and environment/configuration validation.
