# W4 — SECOND BF16 / FP8 / FP4 lowered family (2026-10-30)

Plan: `../2026-10-29-remaining-prerequisites/PLAN.md` (W4). Decision D1: per-family matched FP16 baseline.

One lowered {FP16, BF16, FP8, FP4} family built by `src/pipeline/lowered_family.py` (unchanged
since W3) on the W2 lowering: 12 sparse 3D convolutions via gather-im2col GEMM
(`src/pipeline/sparse_lowering.py`, spconv Native index pairs) plus 14 dense 2D operators = 26
weighted operators per tier, identical geometry. VFE/head/NMS FP32; sparse 3D BatchNorm FP32;
inference BatchNorm folded into 2D block convolutions; deblock BatchNorm FP32. FP8/FP4 activation
scales: absmax over the 100 frozen training identities (verified raw inputs) with the FP32 upstream path.

| Evidence | Path |
|---|---|
| Setup (calibration, per-operator reference, stage checks) | `../2026-10-30-second-lowered-family/setup.json` |
| Instruction proofs | `../2026-10-30-second-lowered-instructions/kitti-{fp16,bf16,fp8,fp4}/proof.json` |
| Full-validation accuracy | `../2026-10-30-second-lowered-accuracy/` |
| Review gate | `../2026-10-30-second-lowered-family-review/review.json` |
| Registration (17/20) | `../2026-10-30-second-registration/inventory.json` |
| Dispatch smoke (15 cells × 2 frames) | `../2026-10-30-second-dispatch-smoke/run.json` |

| Check | Result |
|---|---|
| Coverage | 26/26 per tier (12 sparse + 14 dense), no weighted fallbacks |
| Per-operator reference (3 frozen frames; threshold 3e-3) | max 9.9e-5 / 1.4e-4 / 7.1e-5 / 7.9e-5 (FP16/BF16/FP8/FP4) |
| Same, vs FP32-output reference (disclosed) | ≤4.3e-4 (FP16), ≤3.3e-3 (BF16 output rounding) |
| Stage checks (2 frames/tier) | forward, all ablations, isolated NMS equivalent; hooks removed |
| Executed opcode, 26/26 operators | `HMMA.16816.F32` / `HMMA.16816.F32.BF16` / `QMMA.16832.F32.E4M3.E4M3` / `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` |

KITTI moderate strict 3D AP_R11 (%), all 3,769 validation frames:

| Tier | Car | Pedestrian | Cyclist |
|---|---:|---:|---:|
| FP16 (matched, lowered) | 78.6193 | 52.9746 | 67.1265 |
| BF16 | 78.6385 | 52.9195 | 67.1798 |
| FP8 | 78.5444 | 53.0245 | 64.9826 |
| FP4 | 72.8509 | 47.8139 | 54.3235 |

Lowered FP16 matches the earlier spconv FP16 family (Car 78.6112) within 0.01 pp. FP4 vs matched
FP16: Car −5.77, Pedestrian −5.16, Cyclist −12.80 pp. Reported, not tuned. ResultRows:
`results/csvs/phase_a_second_lowered_family_accuracy.csv` (72 rows).

Disclosures:
- SECOND now has two FP16 families: spconv (FP16/INT8 cells) and lowered (BF16/FP8/FP4 cells'
  matched baseline). The five-point curve spans families (D1).
- Dispatch: `lowered_backends.py` is pinned by the W3 registrations, so the new
  `src/pipeline/lowered_kitti_backends.py` handles SECOND (and already holds DSVT's W5 rule) and
  delegates every other cell. `run_active_study.py` and `check_active_dispatch.py` bind it.
- **DSVT finding (pre-existing, blocks W5 stage checks):** including DSVT in the smoke check
  failed "Native DSVT repeat jitter exceeds the setup stability ceiling" for the registered DSVT
  FP16 cell, in both bmq:latest and bmq:sparse-int8. `scripts/diagnose_dsvt_detection_order.py`
  (frame 000095) shows two detections with scores 0.96484/0.96481 swapping output order between
  identical runs; order-free their boxes differ by 0.35 mm (ceiling 5 mm). The frozen
  `stage_harness.py` compares detections in output order. Not fixed; no ceiling changed. The W4
  smoke covers PointPillars and SECOND only, as W1's did.
- Latency not benchmarked; shape/tactic generalization beyond the captured frame not established.

## Commands (Docker; Nsight needs `--cap-add SYS_ADMIN --security-opt seccomp=unconfined`)

    python -m scripts.prepare_lowered_kitti --configuration second_kitti --output ../2026-10-30-second-lowered-family
    ncu --profile-from-start off --nvtx --nvtx-include 'regex:bmq_lowered_.*/' --section InstructionStats \
      --target-processes all -o ROOT/cache/native_TIER \
      python -m scripts.capture_lowered_family --setup SETUP --precision TIER --output ROOT/capture
    python -m scripts.summarize_lowered_instructions --root ROOT --setup SETUP
    python -m scripts.evaluate_lowered_kitti --setup SETUP --output ../2026-10-30-second-lowered-accuracy
    python -m scripts.review_lowered_kitti --configuration second_kitti --setup SETUP --proofs ../2026-10-30-second-lowered-instructions \
      --accuracy ../2026-10-30-second-lowered-accuracy/accuracy.json --tests full-tests.txt --output ../2026-10-30-second-lowered-family-review/review.json
    python -m scripts.register_lowered_kitti --configuration second_kitti --inventory ../2026-10-30-pp-fp4-registration/inventory.json \
      --accuracy ... --proofs ... --review ... --output ../2026-10-30-second-registration
    LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so python -m scripts.check_active_dispatch \
      --inventory ../2026-10-30-second-registration/inventory.json --output ../2026-10-30-second-dispatch-smoke   # bmq:sparse-int8

Regressions (bmq:sparse-int8): `full-tests.txt` 328 passed before registration (review input);
`full-tests-registration.txt` 345 passed, 26 warnings after.
