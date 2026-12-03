# Systematic review: learned runtime control of 3D detection pipelines (2026-12-03)

- **Protocol:** `PROTOCOL.md`, fixed before searching.
- **Scripts:** `search.py`, `prefilter.py`, `chase.py`, `verify.py`.
- **Records:** `records.json`, `screen1.json`, `supplementary.json`, `verified.json`.
- **Read scope:** titles and abstracts for every record. No full texts were read, so the controller details coded
  below come from abstracts only.
- **AI assistance:** this review was AI-assisted, with a single screener (see the protocol's limits).

## Deviations from the protocol

All deviations are logged here.

1. **arXiv queries were too strict.** Every term was joined with AND, so the arXiv API returned 0 to 3 hits per
   query (9 in total). OpenAlex indexes arXiv, and 31 of the included or screened records are arXiv preprints, so
   coverage holds. Still, this is a deviation.
2. **Rule-based first screen.** Before reading, I added a keyword first screen (`prefilter.py`):
   - X1 if a record has no perception term;
   - E1-fail if it has no run-time adaptation term.
   The rule is logged, and every code is in `screen1.json`.
3. **Supplementary search, after the main search:**
   - forward citations of six seed includes (Agile3D, VALO, Anytime-Lidar, Chanakya, LiteReconfig, ApproxDet);
   - five targeted queries (T1 to T5).
   This is standard citation chasing. It was not in the fixed protocol.
4. **One guessed DOI was wrong, and nothing was cited from it.** It was for the AAAI 2025 adaptive-scanning paper,
   and `verify.py` showed it resolves to an unrelated paper. That paper is cited by its arXiv ID (2508.01562) only.

## Flow (PRISMA 2020 counts)

| Stage | Records |
|---|---|
| Identified: main search, OpenAlex (12 × 50) | 600 |
| Identified: main search, arXiv | 9 |
| Unique after title de-duplication | 566 |
| Excluded at keyword screen: X1 | 129 |
| Excluded at keyword screen: E1 | 153 |
| Title-screened | 284 |
| Kept for abstract screening (main) | 53 |
| Identified: supplementary (forward citations 174, targeted 150), unique | 280 |
| Kept for abstract screening (supplementary) | 16 |
| **Included** (both streams, de-duplicated) | **26** |

- **Excluded at abstract**, with reasons:
  - X2, offline quantization or pruning: LiDAR-PTQ, LSAQ, UPAQ.
  - X4, multi-model or system scheduling: LACO, Ripple, VISTA, TAPAS.
  - Not a per-input change: E3 / SOSP, early exits for serving.
  - Others: no abstract (3), or not perception.
- **Not assessed:** records with no abstract (Adaptive Cropping LNCS 2026, Per-object IoU Forecasting LNCS 2026,
  Context-Aware Streaming Perception ECCV 2022).

## Included studies and coding (Q1 to Q4 from the protocol)

| Study (verified) | Modality | Knob | Controller | Temporal state | Precision | Strong static baseline |
|---|---|---|---|---|---|---|
| Anytime-Lidar, RTCSA 2022 | LiDAR | skip RPN and heads | deadline scheduler (rule) | yes, projects previous detections | fixed, not studied | yes |
| VALO, IEEE TCAD 2024 | LiDAR | input regions processed | deadline scheduler | yes, forecasts past detections | fixed, not studied | yes |
| MURAL (arXiv 2607.08391, 2026) | LiDAR | input resolution | latency predictor + deadline scheduler | not stated | fixed | yes |
| **Agile3D, MobiSys 2025** | LiDAR | 5 knobs incl. spatial resolution, encoder, head | **learned:** supervised then DPO-finetuned (neural) | content- and contention-aware | not stated | Pareto vs. Chanakya, LiteReconfig, AdaScale |
| Adapt3D, COMSNETS 2025 | LiDAR | 40+ branches | multi-branch scheduler | not stated | not stated | Pareto |
| Ada3D, ICCV 2023 | LiDAR | drop redundant voxels / BEV cells | learned importance predictor | no | fixed | yes |
| A3PRL, CVPR 2026 (no DOI) | LiDAR | voxel resolution, sensitivity, gating | RL policy (neural, privileged training) | yes, track statistics | fixed | non-RL counterpart |
| Adaptive LiDAR Scanning (arXiv 2508.01562, AAAI 2025) | LiDAR + camera | scan regions | learned predictor | yes, history | n/a | yes |
| Adaptive LiDAR Scheduling (thesis, NVA 2026) | LiDAR | skip frame, reuse previous BEV | LightGBM classifier | yes, previous frame | fixed | fixed 10 Hz |
| Validity scheduling, maritime (Zenodo 2026) | LiDAR | when to run perception | rule | yes | fixed | **fixed rate wins at equal work** |
| EMOS / EMC2, TPAMI 2025 / ICCV 2025 | LiDAR + camera | MoE experts | scenario-aware switch | not stated | TensorRT (fixed) | yes |
| Chanakya, NeurIPS 2023 | camera | input resolution, proposals, tracker stride | **learned (RL-style rewards, neural)** | intrinsic + extrinsic context | fixed | yes (static and dynamic) |
| ApproxDet, SenSys 2020; ApproxNet, TOSN 2021 | camera | resolution, proposals, tracker | content- and contention-aware predictors | yes, video | fixed | yes |
| LiteReconfig, EuroSys 2022 | camera | branches | cost-aware feature selection + scheduler | yes | fixed | yes |
| SmartAdapt, CVPR 2022 | camera | branches | content-aware scheduler, with an oracle | yes | fixed | yes, with an oracle |
| AdaScale, arXiv 2019 (MLSys) | camera | input scale | learned regressor | yes, previous frame | fixed | yes |
| ROMA, WACV 2023; TOD, ICFEC 2021 | camera | detector choice | accuracy-variation model | yes | fixed | yes |
| Multi-resolution E2E, ICCPS 2026 | camera | input resolution | latency-budget selection | no | fixed | yes |
| AnytimeYOLO, arXiv 2025 | camera | early exit | anytime | no | fixed | n/a |
| Home-robot scheduling (Research Square 2026) | camera | when, where, model size | learned + rules | yes | fixed | **cheapest every-frame detector wins** |
| Stateful runtime controller (Research Square 2026) | vision kernels | placement | evolutionary | yes | fixed | **static policy wins or ties** |
| Switchable-precision nets, arXiv 2020; FlexiQ, EuroSys 2026 | image | **precision itself** | demand-driven | no | **chosen at run time** | yes |

## Synthesis by question

- **Q1: learned controller for LiDAR 3D detection. Taken.**
  - Agile3D (MobiSys 2025) learns branch selection for LiDAR detection on embedded GPUs, including spatial
    resolution, and compares itself with Chanakya, LiteReconfig and AdaScale.
  - A3PRL (CVPR 2026) uses an RL policy to tune voxel resolution.
- **Q2: per-frame input or point budget with temporal or previous-detection state on sequences. Taken.**
  - Anytime-Lidar and VALO (nuScenes) use previous detections to cover the frame regions they skip.
  - MURAL scales input resolution per frame.
  - The Adaptive LiDAR Scheduling thesis reuses previous-frame features under a learned classifier.
  - A learned point budget with previous-detection state would be an incremental mix of these.
- **Q3: instance-based or kernel tabular Q-learner as the controller. Not found.**
  - Every learned controller found is neural (Agile3D, Chanakya, A3PRL), a gradient-boosted classifier, or a
    regressor.
  - But kernel-based RL itself is established (Ormoneit and Sen 2002), so on its own this is only a change of learner,
    not a contribution. Our own traces show it does not beat the best fixed setting.
- **Q4: control at a fixed, externally chosen quantized precision, studying how precision changes control. Not
  found.**
  - All included controllers run one model precision, chosen once.
  - The precision papers (switchable-precision nets, FlexiQ) make precision the knob, which BMQ's hard rule forbids.
  - No included study asks whether backbone quantization changes the best run-time configuration or the headroom
    available to any controller.
- **Cross-cutting: positive systems papers, recent negative tests.**
  - The positive systems papers compare against static or prior adaptive baselines.
  - Three recent pre-registered or audited studies all find that a strong static policy matches or beats the
    adaptive controller at equal work: maritime 2026, home robot 2026, Jetson stateful 2026. These are preprints or
    repositories, so their evidence is weaker.
  - BMQ's hindsight-oracle bounds are consistent with this trend. Only SmartAdapt, among the includes, reports an
    oracle scheduler.

## Novelty decision (rule fixed in PROTOCOL.md)

- **N2: learned point budget with previous-detection state on nuScenes, kernel TQL, fixed precision.** It passes the
  letter of the rule: no include matches Q2, Q3 and Q4 together. But its Q1/Q2 core is Agile3D + VALO + MURAL, and its
  only new parts are the learner (Q3), which is established elsewhere, and the fixed precision, where it adds nothing
  unless precision is varied. **Not recommended as the main novelty.** If it is run, it should be framed as a test
  against those systems, and its likely outcome is a negative.
- **N1: precision-conditioned control headroom.** "Does backbone quantization change the best per-frame configuration,
  or the headroom available to any controller?" This survives the rule:
  - no include studies Q4;
  - it follows directly from Part I, where the bottleneck does not migrate;
  - the per-precision traces already exist (NMS: 5 precisions, 4 configurations; point budget: 3 precisions).
  **Recommended.** It needs no new GPU run: a pre-registered analysis of the existing traces, plus at most a small
  extension.
