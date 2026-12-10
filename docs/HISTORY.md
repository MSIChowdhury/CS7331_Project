> **Archived README (last updated 2026-11-26).** Kept for the record; it describes earlier project phases and an earlier
> draft of the report. The current overview is the
> [main README](../README.md).

# BMQ — Bottleneck Migration Under Backbone Quantization

**Bottleneck Migration Under Backbone Quantization in LiDAR 3D Object Detection
Pipelines on Blackwell GPUs**

An individual CS7331 (High-Performance Computing) project by **MD Sameer Iqbal
Chowdhury**, instructed by **Dr. Apan Qasem**.

Does a faster quantized backbone make the complete LiDAR perception pipeline
faster—and can a controller recover time left in downstream processing?

[Working proposal revision (PDF)](../proposal/proposal.pdf) ·
[LaTeX source](../proposal/proposal.tex) · [Project status](../STATUS.md) ·
[Pilot results](../experiments/phase_0_pilot/run/REVIEW.md)

## Current state

**2026-11-26:** the best-baselines campaign is complete and `report/report.tex` is rewritten as "Data Movement, Not
Bit Width" (10 pages, not submitted). Packed FP4 beats production FP16 (1.7-16.2%) and the best FP16 build
(0.8-2.5%) on all four configurations, but fine-tuned TensorRT INT8 is faster and more accurate than FP4 everywhere.
See `STATUS.md` (Decisions Log, 2026-11-26) and `ARTIFACT.md`. The history below is kept for the record.

**Five native tiers approved on 2026-10-07:** FP16, BF16, FP8 E4M3, signed INT8 and FP4 E2M1 across the same four configurations (20 cells). Tested native INT4 routes widened to physical INT8; their evidence is retained outside the active sweep. Emulated INT4 is not part of the approved scope.

Sameer confirmed proposal submission on 2026-09-29. Phase A setup continues: the active inventory has 12/20 execution registrations and 0/20 reviewed measurement contracts, with eight missing backend paths. The new PointPillars FP16/BF16/FP8 families have full native accuracy and exact 114-operator/tier proofs; dispatcher integration and formal policy acceptance remain pending. Phase B requires every active contract and explicit A5 review.

- [Active scope, inventory and commands](../experiments/phase_a_setup/2026-10-07-five-native-scope/README.md).
- [Matched PointPillars accuracy and operator evidence](../experiments/phase_a_setup/2026-10-07-visible-family-review/README.md).
- [Current status](../STATUS.md) and [measurement contract](../PRECISION_CONTRACT.md).
- Planning envelope: **70 study reservation hours**, plus the unchanged **27.92-hour DSVT training allowance**, rounded to **100 combined hours**. This is an estimate, not measured use or a remaining balance.
- Pre-revision proposal source/PDF/budget are [archived](../proposal/archive/six-tier-before-2026-10-07/). The five-tier revision has been submitted (confirmed 2026-10-30).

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

![PointPillars/KITTI pilot stage shares and latency comparisons](../results/figures/pilot_stage_share.png)

Only backbone precision changes; both tiers use TensorRT, while PFN and the
head remain FP32. Native INT8 covers 16 of 19 convolution layers, with
floating-point fallbacks. Wall timing includes preprocessing/transfers but
excludes disk reads. Stage contributions are paired full-minus-ablated
per-frame median differences; they are not an exact additive decomposition.

**Detection accuracy was untested in this pilot.** Single-calibration-frame relative feature
L2 differences versus native FP32 were approximately 0.090 (FP16) and 0.816
(INT8). These are not AP losses and do not establish quality preservation.
This is one pilot run with unlocked GPU clocks; repetitions do not turn
50 scenes into thousands of independent scenes.

Results and provenance:
[review](../experiments/phase_0_pilot/run/REVIEW.md),
[summary](../experiments/phase_0_pilot/run/summary.json),
[600 result rows](../experiments/phase_0_pilot/run/results.csv),
[60,000 wall/CUDA measurement pairs](../experiments/phase_0_pilot/run/samples.csv),
[frame manifest](../experiments/phase_0_pilot/data_manifest.json), and
[environment/run metadata](../experiments/phase_0_pilot/run/metadata.json).

## Proposed study

### Part I — Characterization

Measure precision-dependent stage costs, compare total speedup against an
Amdahl prediction, and use CPU/GPU profiling to investigate the causes.

| Configuration | Role | Measured so far |
|---|---|---|
| PointPillars + KITTI | Deep dive | Pilot plus matched floating-family accuracy/operator checks |
| SECOND + KITTI | Sparse-CNN pipeline control (authorized substitution) | Matched FP16/INT8 family validated; other native tiers pending |
| PointPillars + nuScenes | Dataset control | Matched floating-family accuracy/operator checks |
| DSVT + KITTI | Transformer control | Phase A setup evidence; remaining native backends pending |

Approved backbone tiers: FP16, BF16, FP8, INT8, FP4, with native coverage,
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
[learning review](../proposal/LEARNING_REVIEW.md) and
[full methodology](../METHODOLOGY.md). Replay remains a later, time-boxed validation
task; frame-drop results require synthetic drop-accounting checks first.

## Compute resources and budget

Local RTX 5080 (**16 GB, compute capability 12.0 / sm_120**) and AMD Ryzen 7
9800X3D, running in Docker. No ACCESS/NRP allocation is requested.

| Planned work | Estimated reservation hours |
|---|---:|
| Characterization | 10.03 |
| Calibration/reference profiling | 12.03 |
| Learning development and ablations | 2.39 |
| Held-out comparisons | 0.91 |
| Paced replay reservation | 1.74 |
| Explicit study subtotal | 27.10 |
| Study with 2.5× contingency | 67.76 |
| Rounded study reservation | **70** |
| Unchanged DSVT training allowance | 27.92 |
| Rounded combined planning envelope | **100** |

This extrapolates from the measured pilot; heavier pipelines and precision
implementations may cost more. Replay includes paced wall time, not continuous
GPU activity. Downloads and builds are excluded; checkpoint training is the separately itemized allowance.
[Assumptions and formulas](../proposal/EVALUATION_BUDGET.md) are explicit.
The saved pilot's **30.09-hour** estimate is historical and has not been
overwritten; it is superseded for current proposal planning.

## Reproduce and navigate

All Python, installations, and experiments run in Docker; do not install
project dependencies on the host. The [pilot instructions](../experiments/phase_0_pilot/README.md)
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
| [proposal/](../proposal/) | Current proposal, literature/design notes, itemized budget |
| [experiments/phase_0_pilot/](../experiments/phase_0_pilot/) | Pilot protocol, manifests, measured results |
| [src/pipeline/](../src/pipeline/) | OpenPCDet wrapper, TensorRT adapter, pilot result schema |
| [scripts/](../scripts/) | Data preparation, environment verification, pilot run/summary |
| [tests/test_phase0.py](../tests/test_phase0.py) | Pilot protocol and accounting checks |
| [results/figures/](../results/figures/) | Pilot PDF/PNG and captions |
| [METHODOLOGY.md](../METHODOLOGY.md) | Detailed design and measurement protocol |
| [FIGURES.md](../FIGURES.md) | Five committed full-study figures and six tables |
| [STATUS.md](../STATUS.md) | Phase checklist, findings, decisions |
| AGENTS.md (not public) | Operating rules and phase/submission gates |

Specification documents live at the root; legacy docs/ references in AGENTS.md
refer to these files. Its old sm_100 label is superseded by measured sm_120.

The repository contains the measured pilot, Phase A setup and backend evidence, guarded batch measurement/profiling/synthesis tooling, proposal/specifications and regressions. Controllers and replay remain planned work. Use the active five-tier commands above; historical six-tier source hashes and evidence are retained for reproducibility.

**Next:** integrate the matched PointPillars families, complete the eight missing active native paths, review all 20 measurement contracts and obtain explicit A5 acceptance before Phase B.
