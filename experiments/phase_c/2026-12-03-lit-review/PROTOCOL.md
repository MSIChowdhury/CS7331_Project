# Systematic literature review: learned runtime control of 3D detection pipelines

Fixed 2026-12-03, before any search was run.

## Question

What published work adapts a perception DNN pipeline **per input at run time** to trade latency or energy against
accuracy, and does any of it already do what BMQ would do next?

- **Q1:** a learned (RL or bandit) controller of a **LiDAR** 3D detection pipeline.
- **Q2:** a per-frame **point or input budget** whose choice uses **temporal state** (previous-frame detections) on
  sequential driving data.
- **Q3:** an **instance-based / kernel / tabular** Q-learner (no neural network) as that controller.
- **Q4:** a controller at a **fixed, externally chosen quantized backbone precision** on a GPU, i.e. control that reacts
  to the precision rather than choosing it.

## Sources and search

- **Sources:** OpenAlex (title and abstract search) and the arXiv API.
  - Semantic Scholar's API returned HTTP 429 without a key, so it is used only to verify included records, where
    reachable.
- **Dates:** 2016 to 2026-12-03.
- **Language:** English.
- **Query cap:** each query keeps the top 50 OpenAlex hits by relevance and the top 50 arXiv hits.

Search strings (S1 to S12):

| ID | Query |
|---|---|
| S1 | anytime lidar object detection deadline |
| S2 | adaptive lidar 3d object detection latency accuracy trade-off runtime |
| S3 | reinforcement learning runtime configuration object detection latency |
| S4 | adaptive video object detection approximation runtime configuration |
| S5 | point cloud downsampling adaptive inference latency 3d detection |
| S6 | dynamic inference autonomous driving perception deadline scheduling |
| S7 | contextual bandit configuration adaptation video analytics |
| S8 | real-time perception learning to choose configuration streaming accuracy |
| S9 | temporal redundancy lidar detection skip computation previous frame |
| S10 | quantization runtime adaptation 3d object detection gpu |
| S11 | kernel-based Q-learning instance-based controller system configuration |
| S12 | energy-efficient adaptive 3d object detection autonomous vehicles |

## Eligibility

**Include** a record if all three hold:

- **(E1)** It proposes or evaluates per-input or per-frame run-time adaptation of a perception DNN pipeline: input
  resolution or points, model or branch choice, early exit, stage skipping, or configuration switching.
- **(E2)** The adaptation aims at a latency, energy or deadline versus accuracy trade-off.
- **(E3)** It is peer-reviewed or an arXiv preprint.

**Exclude** a record for any of these reasons, applied in this order:

- **(X1)** Not perception, or not a DNN.
- **(X2)** Offline only: search, NAS, quantization or pruning chosen once before deployment, with no run-time switching
  (for example HAQ, HAWQ).
- **(X3)** Training-time method only.
- **(X4)** Systems scheduling across many models or tasks with no per-input change to a detector.
- **(X5)** Duplicate, or a later version of an included record.

Screening is title and abstract first, then full text or abstract plus figures for the includes.

**Limits:**
- **One screener.** BMQ is a solo project and this review is AI-assisted, so the "two people screen independently"
  part of a systematic review is not met. Every exclusion code is logged so it can be audited.
- **No meta-analysis.** The included studies report latency and accuracy on different hardware, models and datasets,
  so there is no common effect size to pool. Synthesis is narrative, structured by Q1 to Q4.

## Coding of each include

Each include is coded for six things:

- **Knob:** what it changes.
- **Controller:** rule, supervised predictor, bandit, RL with a neural network, or tabular RL.
- **Modality:** LiDAR or camera.
- **State:** whether it uses temporal or previous-frame state.
- **Precision:** whether precision is fixed or chosen.
- **Static baseline:** whether it is compared with the best static setting.

## Novelty decision rule (fixed in advance)

A candidate extension counts as novel only if no include matches it on all of Q2, Q3 and Q4 together.

- If an include matches it on Q1 and Q2, the claim is narrowed to what remains, and that include is cited.
- If no narrow claim survives, the review recommends **not** building it (AGENTS.md scope rule 4).
