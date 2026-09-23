# Phase 0 — PointPillars/KITTI proposal pilot

This directory contains pilot inputs/manifests and measured results only.
Phase A is gated on proposal submission and Sameer's confirmation.

## Saved result (2026-09-21)

The completed pilot measured 50 validation frames: median latency 6.813 ms
(FP16) versus 6.556 ms (INT8), a 3.76% reduction. Backbone marginal cost fell
27.0%; preprocessing/transfer remained dominant. Accuracy was not evaluated.
See [the result review](run/REVIEW.md) and [summary](run/summary.json).
The current [proposal](../../proposal/proposal.pdf) uses these measurements;
no additional experiments were run during subsequent proposal revisions.

## Reproduction

All commands execute inside Docker. From the repository root:

```bash
docker build --target data-tools -t bmq-data:latest .
docker run --rm -v "$PWD":/workspace bmq-data:latest python scripts/prepare_pilot_data.py
docker build -t bmq:latest .
docker run --gpus all --rm -v "$PWD":/workspace bmq:latest python scripts/check_phase0_environment.py
docker run --gpus all --rm -v "$PWD":/workspace bmq:latest taskset -c 0-7 python scripts/run_phase0.py --smoke --output experiments/phase_0_pilot/smoke
docker run --gpus all --rm -v "$PWD":/workspace bmq:latest taskset -c 0-7 python scripts/run_phase0.py --output experiments/phase_0_pilot/run
docker run --rm -v "$PWD":/workspace bmq:latest python scripts/summarize_phase0.py experiments/phase_0_pilot/run
```

The downloader selects 50 validation frames and 50 disjoint training frames
for INT8 calibration with seed 7331 from pinned OpenPCDet splits. It reads
individual ZIP members by HTTP range from KITTI's official S3 archives,
validates CRCs, and records SHA-256 hashes. Raw data and the published model
checkpoint remain ignored by Git. These frames support latency measurements,
not a claim of full validation-set detection accuracy.

Both precision conditions use TensorRT 10.9 with FP32 boundary tensors.
Only `backbone_2d` changes precision. PFN, scatter, and detection head remain
FP32; postprocessing uses the pinned OpenPCDet GPU NMS defaults. INT8 uses
real calibration activations and permits floating-point fallbacks; the full
layer inspector report records coverage. A build without any INT8 convolution
is rejected. Export agreement is checked with a diagnostic FP32 TensorRT
engine against the original FP32 backbone on calibration input (relative L2
below 0.001). FP16 and INT8 activation drift are recorded separately; they
are not accuracy validation. The FP32 diagnostic is not a pilot sweep tier.
TensorRT runs on a dedicated non-default CUDA stream with explicit event
dependencies to/from the OpenPCDet default stream. Upstream NMS launches on
the default stream; moving the entire detector to another stream is unsafe.

Stage boundaries:

- Pillarize: FOV filtering, OpenPCDet preprocessing/voxelization, collation,
  and host-to-device transfer; input file reads are excluded.
- PFN: pillar feature network and BEV scatter.
- Backbone: TensorRT feature extraction, including boundary/output copies.
- Head + NMS: original OpenPCDet head, decoding and postprocessing.

Ten warmups and 100 repeated measurements per frame/condition; median and
p95 saved with every row, and individual wall/CUDA timings in `samples.csv`.
Synchronized wall time captures CPU work; CUDA-event intervals also include
host launch gaps and must not be called GPU busy time. Fixed-seed randomized
precision/ablation ordering reduces ordering bias. Stage contributions are
paired full-minus-ablated wall-time differences using the same frame/tier's
cached outputs. They need not add to full latency and must not be clamped
or normalized to hide that discrepancy. Head+NMS is not NMS alone.

The **historical pilot compute estimate** uses full-pipeline time, 4 configurations, 6 tiers,
500 frames, 110 warmup/measurement runs, full plus 4 ablations, and 2.5x
padding. This explicitly counts costs omitted by the original rough formula.
It remains a PointPillars-based planning extrapolation, not measurements of
the other three configurations. Setup, downloads and model training are not
included. Its 30.09-hour padded estimate is preserved in run/compute_estimate.json.
The current proposal instead budgets approximately **85 GPU-reservation hours**
after explicitly accounting for baselines/ablations and replay; see
[evaluation budget](../../proposal/EVALUATION_BUDGET.md). Neither number is
measured full-study consumption. Pilot execution stops before four hours;
longer runs need review.

The measured pilot has been discussed and incorporated into the proposal.
Submission has not been confirmed. Do not automatically start Phase A.
