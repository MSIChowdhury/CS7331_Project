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

- Resolve compatible trained DSVT/KITTI artifacts or review training costs.
  SECOND/KITTI now has a verified checkpoint and GPU smoke evidence. Config candidates are not ready models.
- Obtain authenticated nuScenes access; prepare full KITTI validation/sweep data;
  perform actual inference for remaining configurations.
- Verify each backbone's native precision coverage, including FP4.
- Review readiness before Phase B.

## DSVT/KITTI configuration review — 2026-10-03

The pinned LION DSVT-pillar configuration constructs in the installed OpenPCDet
on RTX 5080. Trained weights remain unresolved; no inference or accuracy result
is claimed. [Audit and budget prerequisites](SOURCES.md#dsvt-follow-up--2026-10-03)
and [source evidence](2026-10-03-dsvt-reviewed/source_audit.json) preserve the finding.

Reproduce in Docker:

    python scripts/audit_dsvt_sources.py --output <new-directory>
