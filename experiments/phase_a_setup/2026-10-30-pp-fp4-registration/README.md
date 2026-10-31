# PointPillars FP4 registration (2026-10-30)

Registers the W3 lowered FP4 cells (`../2026-10-30-pp-lowered-fp4-w3/`) in the active inventory.
Execution registration: **14/20** (was 12). Reviewed measurement contracts: 0/20. Phase B: not ready.

| Cell | Backend | Matched FP16 |
|---|---|---|
| PointPillars/KITTI FP4 | lowered-GEMM/matched-FP16-FP4 | same family's lowered FP16 (D1) |
| PointPillars/nuScenes FP4 | lowered-GEMM/matched-FP16-FP4 | same family's lowered FP16 (D1) |

All other cells are carried over unchanged from `../2026-10-29-pointpillars-family-registration/inventory.json`.
Missing native paths (6): SECOND BF16/FP8/FP4, DSVT FP8/INT8/FP4.

- Review gate: `../2026-10-30-pp-lowered-family-review/review.json` (re-verifies setup, reference
  checks, stage checks, 19/19 executed-opcode proofs and full-validation accuracy per dataset).
- Dispatch: new `src/pipeline/lowered_backends.py` verifies lowered families and delegates every
  other cell to the unchanged `src/pipeline/active_backends.py`. `run_active_study.py` and
  `check_active_dispatch.py` bind it.
- Smoke: `../2026-10-30-active-dispatch-smoke/run.json`. 12 cells (all registered PointPillars
  plus SECOND FP16/INT8 controls) × 2 frozen training frames: forward, all stage ablations and
  isolated NMS equivalent, diagnostics removed. Not a measurement.
- Regressions: `full-tests.txt` (bmq:sparse-int8), 328 passed, 26 warnings.

Process note: a first attempt edited `active_backends.py`, which the W1 family records pin by
hash; the smoke check rejected it. That edit and its registration were discarded, and the
frozen-module pattern used in W1 was applied instead.

## Commands (Docker)

    python -m scripts.review_lowered_pointpillars --tests ../2026-10-30-pp-lowered-fp4-w3/full-tests.txt \
      --output ../2026-10-30-pp-lowered-family-review/review.json
    python -m scripts.register_lowered_pointpillars --output ../2026-10-30-pp-fp4-registration
    LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so python -m scripts.check_active_dispatch \
      --inventory ../2026-10-30-pp-fp4-registration/inventory.json --output ../2026-10-30-active-dispatch-smoke   # bmq:sparse-int8
