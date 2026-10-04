# Phase A setup

**In progress, not complete. Phase B has not started.**

Implemented a reproducible readiness audit, one-frame PointPillars/KITTI smoke,
official nuScenes checkpoint acquisition/strict-load validation, and an opt-in
profiling container. Docker has a narrow fix for pinned OpenPCDet's removed
np.int alias. No dependencies were installed on the host.

| Check | Ordinary container | Profiling container |
|---|---|---|
| CUDA + OpenPCDet NMS | Pass | Pass |
| CPU hardware counters | Permission denied | Pass with PERFMON |
| Nsight Compute counters | ERR_NVGPUCTRPERM | Pass with SYS_ADMIN |
| CPU RAPL read | Broken class symlink | Pass with real sysfs directory mounted read-only |
| NVML power / total energy | Pass | Pass |
| Pilot provenance | Pass | Pass |
| PointPillars/KITTI native FP32 | Pass, 17 detections | Pass |

These probes establish access only, not backbone performance or idle-subtracted
energy. No E1–E4 result, study figure or ResultRow is generated from setup probes.

[Ordinary evidence](2026-09-29/readiness.json) ·
[Profiling evidence](2026-09-29-profiling/readiness.json) ·
[Model/data sources and blockers](SOURCES.md)

## SECOND/KITTI replacement

The official pretrained model passes three real KITTI frame checks:
000126: 11 detections; 000236: 17; 000263: 5. All 163 model-state entries loaded
using upstream spconv layout conversion. Native FP32 setup only, no AP or timing
claim. See [recorded evidence](second_kitti_smoke.json).

~~~bash
docker compose run --rm dev python scripts/prepare_second_kitti.py \
  --output experiments/phase_a_setup/new-second-check.json
~~~

## Reproduce

Use new output paths for each check:

~~~bash
docker compose -f docker-compose.yml -f docker-compose.profiling.yml run --rm dev \
  python scripts/check_phase_a.py --output experiments/phase_a_setup/new-check

docker compose run --rm dev python scripts/prepare_phase_a_models.py \
  --output experiments/phase_a_setup/new-checkpoint-check.json

docker compose run --rm dev pytest -q
~~~

The profiling overlay grants PERFMON for CPU counters and SYS_ADMIN because the
NVIDIA driver restricts GPU counters to that capability. It is opt-in; no host
sysctl or driver settings change. The real powercap directory is mounted read-only
at /host-powercap. Use base Compose for ordinary inference.

Use --kitti and --nuscenes for non-default data paths. Existing outputs are refused
to preserve evidence. The audit intentionally keeps phase_b_ready=false until
all configuration/data/precision prerequisites have passed review.

## Remaining Phase A work

- Complete remaining native precision paths; the fixed DSVT checkpoint and FP16 accuracy are verified.
  SECOND/KITTI now has a verified checkpoint and GPU smoke evidence. Config candidates are not ready models.
- Obtain authenticated nuScenes access and complete remaining per-config inference/accuracy.
  Full KITTI validation and frozen study inputs are now verified.
- Verify each backbone's native precision coverage, including FP4.
- Review readiness before Phase B.

## DSVT/KITTI configuration review — 2026-10-03

The pinned LION DSVT-pillar configuration constructs in the installed OpenPCDet
on RTX 5080. Trained weights remain unresolved; no inference or accuracy result
is claimed. [Audit and budget prerequisites](SOURCES.md#dsvt-follow-up--2026-10-03)
and [source evidence](2026-10-03-dsvt-reviewed/source_audit.json) preserve the finding.

Reproduce in Docker:

    python scripts/audit_dsvt_sources.py --output <new-directory>

## Bounded DSVT training feasibility — 2026-10-03

[Saved probe evidence](2026-10-03-dsvt-training-ready-probe/summary.json) shows
real augmented KITTI training works with microbatch 2 and accumulation 2.
Batch 4 ran out of memory; the initial preparation error is also preserved.
All 110 successful optimizer steps had finite losses and gradient norms.

| Measurement | Value |
|---|---:|
| Training frames in probe | 50, official training only |
| Warmup / measured optimizer steps | 10 / 100 |
| Median / p95 step wall time | 541.724 / 565.638 ms |
| Peak allocated / reserved GPU memory | 6.505 / 7.574 GiB |
| Extrapolated 80-epoch training loop | 11.168 hours |
| Proposed extra reservation with 2.5x contingency | 27.921 hours |

The bounded probe did not launch full training. These are feasibility measurements, not
convergence or accuracy results. The subset GT database/workload and
batch-normalization differences limit extrapolation. Full training inputs,
a full augmentation database, final training runner and the >4-hour review
remain prerequisites. [Budget proposal](2026-10-03-dsvt-training-ready-probe/budget_review.json)
keeps the submitted proposal unchanged.

Reproduce the bounded probe in Docker (new output directory required):

    docker run --gpus all --rm --shm-size=8g --entrypoint python       -v "$PWD":/workspace -w /workspace bmq:latest       scripts/probe_dsvt_training.py --output experiments/phase_a_setup/new-dsvt-probe

The script reuses the verified pilot training inputs and obtains official
road planes if the local archive is absent. Derived datasets/databases stay
under ignored data/dsvt_feasibility; no detector checkpoint is published.

## Approved complete DSVT training — 2026-10-03

Sameer approved the 80-epoch run and its additional ~28-hour allowance.
The [run directory](2026-10-03-dsvt-full-training/README.md) documents data
verification, the fixed recipe, live progress, checkpoint location and resume
commands. Phase A remains open until the final checkpoint and native accuracy
are verified; this approval does not open Phase B.

## KITTI study preparation, precision checks and accuracy — 2026-10-03

The [final inventory](2026-10-03-inventory-final/README.md) verifies the four
committed model configurations against current hashes and saved execution
evidence. Phase A remains incomplete and Phase B remains gated.

[Full KITTI manifest](2026-10-03-kitti-full/data_manifest.json) records 4,019
frames / 16,076 files verified against official ZIP CRCs and SHA-256, covering
the 3,769-frame official validation split and frozen controller/calibration/
sweep roles. It does not contain the complete DSVT training split.

| Backbone check | Native weighted layers | Disclosed fallback |
|---|---:|---|
| PointPillars BF16 | 16/19 | 3 FP16 transposed convolutions |
| PointPillars FP8 | 16/19 | 3 FP16 transposed convolutions |
| SECOND FP16 | sparse 3D + dense 2D CUDA outputs | VFE/head FP32 |

[BF16](2026-10-03-bf16-final/precision.json),
[FP8](2026-10-03-fp8-strong/precision.json), and
[SECOND](2026-10-03-second-fp16.json) are setup execution checks; BF16/FP8
accuracy and native FP4/INT4 remain unmeasured. Earlier failed attempts are
retained and superseded by these final evidence paths. No floating fallback
is silently labeled native execution.

Full PointPillars/KITTI evaluation uses unchanged OpenPCDet native KITTI code
and fixed default NMS, with backbone-only precision and PFN/head FP32:

| Strict 3D AP, moderate (%) | FP16 | Pilot INT8 |
|---|---:|---:|
| Car AP_R11 (published reference 77.28) | 77.2946 | 58.6521 |
| Car AP_R40 | 78.4146 | 58.0371 |
| Pedestrian AP_R40 | 51.3530 | 2.9061 |
| Cyclist AP_R40 | 63.0185 | 8.7123 |

[FP16 evidence](2026-10-03-pp-kitti-fp16-evaluated/accuracy.json) and
[INT8 evidence](2026-10-03-pp-kitti-int8-evaluated/accuracy.json) contain native
metrics and cache provenance. INT8 fails a quality-preserving interpretation:
Car AP_R40 loses 20.3775 percentage points; the other classes lose more.
The original latency pilot is not an accepted accuracy/speed tradeoff.
No study Observation or repair experiment is claimed.

T1 is generated in results/tables/fp16_baseline_reproduction.tex, with PDF/PNG
and caption in results/figures/. It is explicitly partial (1/4 configurations).
Both accuracy ResultRow CSVs are copied to results/csvs/. Accuracy-only rows
leave timing/energy absent and distinguish R11/R40, class and difficulty.

Reproduce with fresh output directories in Docker (the mounted workspace
is /workspace, using bmq:latest):

    python -m scripts.prepare_kitti_study --help
    python -m scripts.check_backbone_precision --precision bf16 --output <new-directory>
    python -m scripts.check_backbone_precision --precision fp8 --output <new-directory>
    python -m scripts.prepare_second_kitti --backbone-precision fp16 --output <new-file.json>
    python -m scripts.evaluate_kitti_baseline --manifest <verified-manifest.json> --backbone-precision fp16 --output <new-directory>
    python -m scripts.evaluate_kitti_baseline --manifest <verified-manifest.json> --backbone-precision int8 --output <new-directory>
    python -m scripts.inventory_phase_a --help
    python -m pytest -q

Docker pins Numba/llvmlite/CUDA Python and opts into the
[official NVIDIA bindings](https://github.com/numba/numba/blob/main/docs/source/cuda/bindings.rst).
This avoids the observed legacy ctypes context-query crash. The unchanged
native GPU IoU implementation is checked against known overlap geometry
before reporting AP. [Environment verification](2026-10-03-environment/readiness.json).

## DSVT native validation complete — October 4, 2026

The fixed self-trained epoch-80 detector passed complete native KITTI validation
on all 3,769 official validation frames, with labels excluded from inference.

| Strict 3D AP_R40, moderate (%) | FP32 | FP16 backbone |
|---|---:|---:|
| Car | 79.6257 | 79.5789 |
| Pedestrian | 56.9959 | 56.9536 |
| Cyclist | 68.2024 | 68.3737 |

FP16 covers both transformer 3D and dense 2D backbones; the feature encoder,
head and geometric position construction remain FP32. Learned positional
embedding inputs are explicitly cast to their module dtype. No inference
timing, energy or Observation E1-E4 is claimed. The original batch-4 training
recipe used microbatch 2/accumulation 2 locally. The October 4 source review
found the LION authors' DSVT-Pillar reproduction in appendix Table 8 (NeurIPS
2024): Car moderate AP_R11 77.4%, versus local FP16 77.2162% (-0.1838 pp).
This qualified comparator uses the same split and metric; batch/BatchNorm,
seed and exact-revision differences prevent a claim of exact reproduction.
T1 now contains two measured baselines and remains partial. The reference
review supersedes the earlier statement that no published comparator existed.

[FP32 accuracy](2026-10-04-dsvt-kitti-fp32-evaluated/accuracy.json),
[FP16 accuracy](2026-10-04-dsvt-kitti-fp16-evaluated/accuracy.json), and
[updated inventory](2026-10-04-dsvt-validated-inventory/README.md) preserve the
results and remaining blockers. The initial metadata-conversion failure is
retained separately; both final full evaluations passed.

Reproduce in Docker, with a new output directory:

    python -m scripts.evaluate_dsvt_kitti --backbone-precision fp32 --output <new-directory>
    python -m scripts.evaluate_dsvt_kitti --backbone-precision fp16 --output <new-directory>

Evaluation refuses an existing output and verifies the completed fixed
checkpoint/config, validation split and all input file hashes. The native
evaluator produces both strict AP_R11 and AP_R40, with per-class/difficulty
ResultRows. Cached predictions/ground truth remain ignored; metadata hashes
are committed. Phase B still requires review after remaining setup work.

## Phase B implementation and SECOND baseline — October 4

SECOND/KITTI now completes native FP16 validation on every official val frame:
Car moderate strict AP_R11 78.6033%, -0.0167 pp versus published 78.62%.
[Evidence](2026-10-04-second-kitti-fp16-evaluated/README.md). T1 is 3/4 measured.

DSVT BF16 native execution passes three training-frame probes and two
stage-ablation frame checks. SECOND BF16 fails in installed spconv's dtype
dispatch and remains blocked. [Latest prerequisites](2026-10-04-phase-b-prerequisites/README.md).

The user authorized Phase B implementation and nuScenes downloading. Official
anonymous AWS access works; complete LiDAR trainval download is ongoing,
with preparation/full native mAP/NDS validation queued. Study measurements
remain blocked until data/baseline/precision prerequisites pass.
[Phase B workflow and exact limitations](../phase_b_setup/README.md).
