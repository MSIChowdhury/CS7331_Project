# Order-free detection equivalence (2026-10-30, option 1 approved by Sameer)

Problem: the frozen `src/pipeline/stage_harness.py` compares detections in output order. On DSVT
frame 000095 two detections (scores 0.96484/0.96481) swap order between identical runs, so the
registered DSVT FP16 cell failed "Native DSVT repeat jitter exceeds the setup stability ceiling"
although its order-free box difference is 0.35 mm (`scripts/diagnose_dsvt_detection_order.py`).

Change: new `src/pipeline/order_free_harness.py`. `OrderFreeStageHarness` pairs detections per label
by minimum-cost assignment on box centres, then applies the unchanged tolerances (equivalence
rtol 1e-5 / atol 1e-6; DSVT native stability ceilings 5 mm boxes, 0.002 scores). Label multisets and
detection counts stay exact. `study_harness_from_spec` wraps the earlier dispatch chain and is now
bound by `run_active_study.py` and `check_active_dispatch.py` (default configs now include DSVT).
`stage_harness.py` and every earlier dispatcher are unchanged; earlier evidence remains valid.

Results:
- DSVT FP16 (registered cell): both frozen frames now pass all stage checks.
- PointPillars + SECOND, 15 cells × 2 frames: passed (`run.json`).
- **DSVT BF16 (registered cell) still fails, and this is real repeat variation, not ordering:**
  `dsvt-jitter.txt` (`scripts/diagnose_dsvt_repeat_jitter.py`, 20 untouched native repeats,
  order-free) shows a max score change of 0.00355 on frame 000095 (ceiling 0.002); boxes 2.7 mm
  (ceiling 5 mm). FP16 on the same frames: 0.00054 score, 0.47 mm. No ceiling changed; decision pending.
- Regressions (bmq:sparse-int8): `full-tests.txt` 351 passed, 26 warnings.
