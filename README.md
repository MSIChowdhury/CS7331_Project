# BMQ — Bottleneck Migration Under Backbone Quantization

A CS7331 characterization study of LiDAR 3D detection on one RTX 5080.
Measure whether backbone quantization accelerates the full pipeline, where
the bottleneck moves, and whether downstream reconfiguration recovers latency.

## Current phase

Phase 0 pilot measured: PointPillars/KITTI, FP16 versus INT8, 50 validation
frames plus 50 separate calibration frames. End-to-end median latency:
6.81 → 6.56 ms; preprocessing/transfer remains the bottleneck. Planning
estimate: approximately 30 GPU-hours. Accuracy is not evaluated in this pilot.
See [measured summary](experiments/phase_0_pilot/run/summary.json) and
[pilot figure](results/figures/pilot_stage_share.pdf).
Awaiting required pilot review. No Phase A work or full-study claims until
the proposal is submitted and Sameer confirms it.

See [pilot instructions](experiments/phase_0_pilot/README.md) for Docker build,
official subset/checkpoint download, environment checks, and measurement commands.
All Python, dependency installation, and experiments run in Docker.

## Study specification

- [Operating rules and phase gates](AGENTS.md)
- [Methodology](METHODOLOGY.md)
- [Committed figures and tables](FIGURES.md)
- [Current status and decisions](STATUS.md)

These authoritative documents currently live at the repository root; older
references to `docs/` refer to these files.

Four committed configurations: PointPillars/KITTI, CenterPoint/KITTI,
PointPillars/nuScenes, and DSVT/KITTI. Full-study backbone tiers are FP16,
BF16, FP8, INT8, FP4, and INT4. The rule-based and kernel-weighted TQL
autotuners change downstream settings, never backbone precision.

## Phase 0 code

- `scripts/prepare_pilot_data.py`: deterministic official KITTI subset and checkpoint.
- `scripts/check_phase0_environment.py`: dependency and real CUDA/NMS checks.
- `scripts/run_phase0.py`: TensorRT backbone export/calibration, timing, ablations.
- `src/pipeline/`: OpenPCDet wrapper, native TensorRT adapter, pilot ResultRow.
- `tests/test_phase0.py`: split separation, missing metrics, compute accounting.
- `experiments/phase_0_pilot/`: manifests, measurements, and pilot documentation.

The older `src/apollo/`, `src/networks/`, study scripts/configs, and `paper/`
remain as historical APOLLO scaffolding. They are not the BMQ execution path.

## Hardware and measurement

The installed RTX 5080 reports compute capability **12.0 (sm_120)**, confirmed
inside Docker. Earlier specification text saying sm_100 is stale. The Dockerfile
builds for sm_120. Both pilot tiers use TensorRT; only the backbone precision
changes, with original OpenPCDet preprocessing/PFN/head/NMS held fixed.

Real results must come from the downloaded data and trained checkpoint.
Smoke checks and synthetic tests are never proposal measurements.
Dataset files, checkpoints, and generated engines are excluded from Git.
