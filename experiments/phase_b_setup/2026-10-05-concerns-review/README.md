Historical setup attempt; superseded by the frozen operator/precision audit and 2026-10-05-concerns-review-final. It must not be used to establish current support or measurement readiness.

# Phase B concerns: sequential implementation review

**Phase B is not complete.** All 24 cells remain required; 11 have validated execution paths, 13 remain unimplemented/unverified, and no complete reviewed measurement contract exists yet.

| Recommendation | Work verified now | Remaining work |
|---|---|---|
| 1. Precision definitions | Contract records W/A/accumulator/scales, functional operations and fallbacks; measurement/profiler gates require a reviewed full-grid contract | Associate complete native instruction/accumulator evidence and review comparison policy |
| 2. Backend feasibility/integration | Four actual operator inventories on three training frames each; compiler/calibration/native sparse proof rechecked | Finish the 13 missing complete implementations; single-layer and partial sparse proofs are insufficient |
| 3. Accuracy integrity | Existing 11 complete native accuracy evaluations associated; two failed calibration alternatives retained | Evaluate every newly completed path; no held-out tuning or automatic QAT/retraining |
| 4. Deployment correctness | 22 supported-path native/staged/ablation/NMS smoke checks pass; DSVT encoder cause isolated and diagnostic hook cleanup verified | Verify every new implementation and matched FP16 backend; retain real conversion/packing costs |
| 5. Timing/energy | N=200 NVML + package RAPL sanity passes; raw median/p95 checks, energy hashes, GPU competition checks, order seed and clock/temperature logs added | Collect controlled complete sweeps after gates pass; repeat paired runs for uncertainty |
| 6. Mechanistic profiling | Separate perf/ncu instrument checks pass with an explicit LLC-load-misses gap | Collect actual per-tier steady-state backbone/CPU counters and interpret T5 |
| 7. Observations/artifacts | Full-grid/native evidence guards and source/data/sample checks implemented | E1–E4 and F1/F2/T2/T5 need the complete measured study; no substitute figures generated |

## Verified evidence

- 97 tests passed in Docker with GPU access.
- 12 real training-frame operator audits, covering all four configurations.
- 22 ablation smoke checks: two frozen frames in each of the 11 supported cells.
- NMS score-filter/top-k workload is recorded outside the timed path.
- Exact nuScenes shard LiDAR/sweep dependencies and scene tables are hashed; unrelated inputs are not repeatedly rehashed per tier.
- GPU/RAPL energy and primary CPU/GPU counters work; LLC-load-misses remains unavailable.

## DSVT correction

An independent-forward score mismatch exposed sampling-dependent tolerance in the previous check. The isolation experiment found nonzero FP32 encoder variation, while identical encoder features produced exactly matching native and staged predictions. The corrected check keeps the original native stability ceilings, uses strict prediction tolerances on identical recorded encoder outputs, checks prepared points/voxel coordinates exactly, and removes the temporary hook in finally. Production inference and timing run the original encoder.

## Native support still missing

- pointpillars_kitti / fp4
- pointpillars_kitti / int4
- second_kitti / bf16
- second_kitti / fp8
- second_kitti / int8
- second_kitti / fp4
- second_kitti / int4
- pointpillars_nuscenes / fp4
- pointpillars_nuscenes / int4
- dsvt_kitti / fp8
- dsvt_kitti / int8
- dsvt_kitti / fp4
- dsvt_kitti / int4

## Decision required

The original six-tier target is preserved. Continuing complete FP4/INT4 CNN/sparse/transformer backend engineering is substantial work with uncertain feasibility. Alternatively, explicitly revise the study to supported native paths, retain all four controls, disclose missing cells, and mark unsupported FP4 E1/E2 tests untestable. That alternative narrows the original claims and requires a scope decision; this implementation has not chosen it.

AGENTS.md requires review when native FP4 support is unavailable for a backbone. No detector training, full performance sweep, Phase C work, new figures, or observation claims were started.

## Reproduce

Use bmq:sparse-int8 with GPU access, repository mounted at /workspace, and that working directory. Run python -m scripts.audit_backbone_operators --output NEW_OPERATOR_DIR and python -m scripts.audit_precision_contract --output NEW_CONTRACT_DIR. Run python -m scripts.run_phase_b --inventory experiments/phase_a_setup/2026-10-04-native-validated-inventory/inventory.json --smoke --frames 2 --output NEW_SMOKE_DIR. The instrument sanity requires SYS_ADMIN/PERFMON capabilities, seccomp=unconfined, and /sys/devices/virtual/powercap mounted read-only at /host-powercap. Run python -m scripts.verify_phase_b_instruments --output NEW_INSTRUMENT_DIR. Run python -m pytest -q and python -m scripts.review_phase_b_concerns --output NEW_REVIEW_DIR. Review defaults reference the frozen evidence paths listed in review.json.
