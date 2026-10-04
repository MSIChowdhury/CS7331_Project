# Phase B implementation and current prerequisites

Latest prerequisite finding: native FP4 Conv2d is unavailable in the selected TensorRT path; FP4 Q/DQ builds fall back to FP16 weighted computation. Phase B is stopped at the explicit AGENTS.md review gate. See 2026-10-04-fp4-feasibility-review/README.md for inspector evidence, source support and the concrete continuation choices. No study timing or observation was generated.

Latest completion check: full nuScenes download, native preparation and all 6,019-frame FP16 accuracy validation completed successfully on October 4. All four FP16 baselines are now complete; T1 is updated. See ../phase_a_setup/2026-10-04-nuscenes-fp16-evaluated/completion_review.json and ../phase_a_setup/2026-10-04-nuscenes-validated-inventory/ for current evidence. Earlier download notes below describe the implementation-time snapshot. The full Phase B sweep remains blocked by precision prerequisites.

The measurement workflow is implemented for the verified paths; the complete
four-configuration/six-tier study is **not complete and is not running yet**.
Sameer authorized the next phase on October 4. This authorization persists;
study execution still requires the remaining Phase A checks to pass.

Completed this session:

- Full native SECOND/KITTI FP16 accuracy on all 3,769 official validation frames:
  Car moderate strict 3D AP_R11 78.6033%, against published 78.62% (-0.0167 pp).
  AP_R40 moderate Car/Pedestrian/Cyclist: 81.5882 / 51.1506 / 66.7391%.
  T1 is now 3/4 measured baselines.
- Real-data stage checks: PointPillars FP16/BF16, SECOND FP16, DSVT FP16/BF16.
  Each checks two frozen sweep frames, all four cached ablations and isolated NMS.
  These are setup checks, with no reported study latency/energy or E1-E4 result.
- DSVT BF16: three separate training/calibration frames and 54 weighted module
  inputs/parameters inspected on CUDA; feature encoder/head remain FP32.
- Synthetic hardware checks: NVML N=200 idle/active windows plus package AMD
  RAPL; scoped perf counters and NVTX-filtered Nsight Compute metrics.
- Tests cover missing/duplicate shards, wrong precision, data corruption,
  ground-truth isolation, native-repeat jitter, counter wrap and unavailable counters.

Evidence: [latest prerequisites](../phase_a_setup/2026-10-04-phase-b-prerequisites/README.md),
[FP16/BF16 ablation check](2026-10-04-ablation-smoke-final/run.json),
[DSVT BF16 ablations](2026-10-04-dsvt-bf16-ablation-smoke/run.json),
[hardware check](2026-10-04-instrument-verified/instrument_check.json),
and [conditional authorization](2026-10-04-implementation/authorization.json).

Known limitations:

- SECOND BF16 fails in the installed spconv backend with KeyError: torch.bfloat16.
  This is a failure in this backend, not a claim that every implementation lacks BF16.
- Generic LLC-load-misses is unsupported on this CPU. Four primary CPU counters
  work; missing values remain unavailable instead of being encoded as zero.
- FP4/INT4 and other unverified paths remain blocked. No fake-quantization path
  is relabeled native. FP4 unavailability still invokes the project stop/review rule.
- PP FP8/INT8 engines need a dedicated build using the new frozen 100-frame
  training calibration role. Historical pilot engines do not satisfy this role.
- The E3 phrase “share rises materially” has no numerical cutoff in the existing
  methodology. Synthesis reports the share change and the predeclared <10%
  NMS-latency variation test separately; it leaves overall E3 confirmation unset.
- The nuScenes adapter/evaluation is implemented but has not run on complete
  data yet. It must pass native validation before being accepted.

## Active nuScenes work

The user requested the download. The official
[AWS open-data registry](https://registry.opendata.aws/motional-nuscenes/)
provides anonymous access. Registration is not a blocker for this route.
The Docker downloader obtains all ten trainval LiDAR archives (including
non-keyframe sweeps) plus metadata, about 135.4 GB compressed. Cameras/radar
are not required by the pinned LiDAR-only model. Mini is never substituted.

Published S3 archive length and multipart ETag are checked, then SHA-256 is
recorded. Extraction rejects unsafe paths/links. Interrupted transfers resume.
Raw archives, point clouds, tables, info pickles and live progress stay in
ignored data/nuscenes/.

- Download container: bmq-nuscenes-download
- Queued preparation/native validation: bmq-nuscenes-setup
- Live download state: data/nuscenes/download_manifest.json
- Queued setup state: data/nuscenes/setup_progress.json
- Preparation preserves native OpenPCDet ten-sweep infos in its required
  versioned layout, freezes scene-disjoint train/validation roles and hashes
  exact LiDAR dependencies. Native test shuffling/sweep primitives use a
  deterministic token-derived seed, reused across precisions and ablations.
- Full nuScenes mAP/NDS validation runs after download completion. Failures
  preserve evidence. Each evaluation subprocess is capped below four hours.
  This worker does not launch Phase B measurements or publish Observation results.

## Reproduce the prepared workflow

Every command below runs inside the existing Docker environment. Standard
inference uses docker-compose.yml. Hardware counters/AMD RAPL use the existing
docker-compose.profiling.yml overlay. No host dependency installation is needed.

Plan all 24 cells; unknown paths remain explicit:

    python -m scripts.run_phase_b \
      --inventory experiments/phase_a_setup/2026-10-04-phase-b-prerequisites/inventory.json \
      --output <new-plan-directory>

Check supported paths without benchmarking:

    python -m scripts.run_phase_b \
      --inventory experiments/phase_a_setup/2026-10-04-phase-b-prerequisites/inventory.json \
      --config dsvt_kitti --precision bf16 --smoke --output <new-smoke-directory>

Once the Phase A inventory is fully ready, measure one configuration/tier in
bounded shards of the fixed 200–500-frame sweep. There is no bypass flag:

    python -m scripts.run_phase_b --inventory <completed-inventory.json> \
      --config pointpillars_kitti --precision fp16 \
      --start-frame 0 --frames 25 --run --output <new-shard-directory>

Protocol: one permitted CPU core; TF32 disabled; preloaded raw data; warmup 10;
100 synchronized wall/CUDA-event repeats, median/p95; randomized condition
order; four signed full-minus-ablated contributions plus isolated NMS.
Validation finite-check synchronizations are removed from timed execution.
Separate N=200 energy windows preserve raw samples, signed idle subtraction,
GPU cumulative energy, AMD package energy and counter wrap.
Raw samples, ResultRows, implementation/artifact hashes and incomplete-run
status are saved. Disk reads and profiler overhead are outside latency.

Separate counter passes:

    python -m scripts.profile_phase_b --inventory <completed-inventory.json> \
      --config pointpillars_kitti --precision fp16 --mode cpu \
      --stage preprocess --output <new-profile-directory>

    python -m scripts.profile_phase_b --inventory <completed-inventory.json> \
      --config pointpillars_kitti --precision fp16 --mode gpu \
      --stage backbone --output <new-profile-directory>

perf starts disabled, enables only around warmed-up work, and waits for
acknowledgment. Nsight filters only the backbone NVTX range. Timeouts stop
the profiler-owned process group. Counter results are separate from latency.

Synthesis rejects partial/duplicate/mixed-config or mixed-protocol shards:

    python -m scripts.summarize_phase_b --runs <all-config-shard-directories> \
      --manifest <that-dataset-frozen-manifest.json> --output <new-summary-directory>

A real E1-E3 result requires review before continuing. E4 needs all four
configurations. Generate only committed F1/F2/T2 after all four complete
summaries exist:

    python -m scripts.render_phase_b --summaries \
      <pointpillars-kitti-summary.json> <second-kitti-summary.json> \
      <pointpillars-nuscenes-summary.json> <dsvt-kitti-summary.json>

No F1/F2/T2 measured artifacts were generated in this setup session.
