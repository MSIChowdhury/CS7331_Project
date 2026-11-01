# A5 Phase A review: passed (2026-11-01)

Sameer, on the W7 package (`../2026-11-01-a5-package/README.md`): **"Accept all four as recommended, keep both
untracked"**.

| Decision | Recorded as |
|---|---|
| 1. The 20 measurement contracts | Accepted as audited (`../2026-10-31-w6-contract-audit/contract.json`). |
| 2. Shape/tactic accumulator policy | Accepted as bounded. Accumulators are stated only at the captured shape (one frozen training frame after ten warmups), never extrapolated, with no new capture work. |
| 3. Lowered-cell latency | Option (a). The 8 lowered cells feed E1–E4 latency, compared only against their matched FP16 (D1). Every result also shows the production FP16 time and the lowered-FP16/production ratio. Each lowered cell carries this as `comparison_policy.latency_reporting`. Option 3 is not taken. |
| 4. Housekeeping | `experiments/phase_a_setup/2026-10-03-dsvt/` and `project_description.pdf` stay untracked. |

`scripts/record_a5_review.py` copies the inventory and the audit and changes only their review fields. Cells,
evidence and backends are unchanged. It writes three records:
- **`review.json`:** Sameer's words, the four decisions, and the identities of the package, audit and inventory.
- **`inventory.json`:** the **current active inventory**. `phase_a_review` is passed, `phase_b_ready` is true, it has
  no blockers, and 20 contracts are marked reviewed. `prior_inventory` points to
  `../2026-10-31-native-dsvt-registration/inventory.json`.
- **`contract.json`:** the reviewed contract. All 20 cells are `study_ready`, with no blockers and the accumulator
  policy review passed. `contract_review` is passed, and the record is tied to this folder's `inventory.json`.

Checks:
- Both Phase B gates pass on these records: `require_active_study_gate` and `require_active_precision_contract`.
- They still refuse the pre-review inventory, and they refuse altered contracts (a blocker added, the policy set back
  to pending, or the review set back to pending). See `tests/test_a5_review.py`.
- The planner accepts the reviewed inventory. `plan/run.json` lists 26 jobs, has status `planned`, and contains
  no measurement.
- Regressions: `full-tests.txt` (403 passed, 26 warnings).

**No Phase B run has started.** Measurement, profiling, replay and Observations E1–E4 wait for Sameer's go-ahead.

    python -m scripts.record_a5_review --package experiments/phase_a_setup/2026-11-01-a5-package/package.json \
        --output experiments/phase_a_setup/2026-11-01-a5-review
    python -m scripts.run_active_study --inventory experiments/phase_a_setup/2026-11-01-a5-review/inventory.json \
        --output experiments/phase_a_setup/2026-11-01-a5-review/plan
    # Phase B (not started): add --run --precision-contract experiments/phase_a_setup/2026-11-01-a5-review/contract.json
