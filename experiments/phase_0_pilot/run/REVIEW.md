# Phase 0 measured result

The results below are the unchanged September 21 pilot measurements, now
incorporated into the current [proposal](../../../proposal/proposal.pdf).
Proposal submission has not been confirmed; Phase A remains gated.

Measured 2026-09-21, PointPillars/KITTI, RTX 5080, batch one. Fixed 50
validation frames; 50 disjoint training frames for INT8 calibration.
Ten warmups and 100 measurements per frame/precision/condition.

| Measurement | FP16 | INT8 |
|---|---:|---:|
| Pooled end-to-end median (ms) | 6.8125 | 6.5562 |
| Pooled end-to-end p95 (ms) | 8.8678 | 8.5639 |
| Mean of per-frame full-pipeline medians (ms) | 6.7125 | 6.4163 |
| Backbone marginal contribution (ms) | 0.9347 | 0.6824 |
| Preprocessing + transfer share (%) | 56.22 | 58.56 |
| Preprocessing + isolated postprocessing share (%) | 65.79 | 67.96 |

The backbone's marginal cost falls approximately 27%, but pooled full-pipeline
median improves only 3.76% (mean of frame medians improves 4.41%). Preprocessing
and transfer already dominate at FP16 and remain dominant at INT8. The pilot
shows limited end-to-end benefit and a modest share shift, not a change in
bottleneck identity. This does not adjudicate the full-study FP4 hypotheses.

Stage estimates are paired full-minus-ablated per-frame median differences,
averaged over frames. They are not exactly additive: residuals are -0.1061 ms
(FP16) and -0.0836 ms (INT8). The figure displays these signed residuals.
Isolated postprocessing includes score filtering and NMS; it is not pure
NMS-kernel latency. Data loading is excluded; FOV filtering, voxelization,
collation, host-to-device transfer, and framework/stream handoffs are included.

## Historical pilot compute projection

The current itemized proposal plan is approximately **85 GPU-reservation
hours**; see [evaluation budget](../../../proposal/EVALUATION_BUDGET.md).
The original calculation below and its JSON artifact are retained for provenance.

Mean full-frame time across both conditions is 0.0065644 seconds.
The projected sweep is 12.03 GPU-hours, or **30.09 GPU-hours with 2.5x padding**:

`0.0065644 × 500 frames × 4 configs × 6 tiers × 110 runs × 5 full/ablation conditions / 3600 × 2.5`

This is a planning extrapolation from PointPillars/KITTI, not a measurement of
the other backbones. Padding estimates accuracy/autotuner/profiler passes.
Setup, downloads, and checkpoint training are excluded; other configurations
could cost substantially more. No ACCESS/NRP allocation is requested.

## Limitations that must accompany the proposal result

- This is latency-only. Accuracy was not evaluated. TensorRT INT8 uses
  calibrated native INT8 convolutions with floating-point fallbacks; the
  inspector records coverage (16 of 19 convolution layers in the pilot).
- On one calibration frame, relative backbone activation L2 errors versus
  PyTorch FP32 were 0.0902 (TensorRT FP16) and 0.8162 (TensorRT INT8). These are
  **not AP losses**. They warrant quality checks before deployment claims;
  changed predictions can also change NMS workload.
- A diagnostic FP32 TensorRT engine matches the original backbone at relative
  L2 1.44e-5, supporting export correctness. Native PyTorch FP16 had 0.0390
  relative L2 error in the separate diagnostic. The reduced-precision errors
  were preserved rather than hidden by an export-validation threshold.
- The wrapper and every cached ablation passed prediction-equivalence checks.
  OpenPCDet stays on the default CUDA stream because upstream NMS assumes it;
  TensorRT uses explicit event handoffs to its dedicated stream.
- This is one pilot run on a workstation also driving a display; no GPU clock
  locking was imposed. GPU state and CPU affinity are recorded in metadata.
- The CPU is AMD Ryzen **7** 9800X3D (the old spec's Ryzen 9 label is stale).
  GPU compute capability is **12.0 / sm_120**, not sm_100.
- `metadata.json` retains the run's inventory as recorded; duplicate system
  Python distributions can overwrite installer-tool entries in that dictionary.
  `pip_freeze.txt` records the resolved environment inventory for reference.

## Review gate

No further experiments or Phase A implementation proceed automatically.
The stage-share finding and INT8 quality limitation have been discussed with
Sameer and included in the two-page proposal. Phase A requires proposal
submission and Sameer's confirmation; no submission is recorded.
