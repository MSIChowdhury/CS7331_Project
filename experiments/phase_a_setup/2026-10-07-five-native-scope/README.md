# Approved five-native-tier scope — 2026-10-07

Sameer explicitly authorized Option A: “Okay go with 5 native tiers.” The active study is four configurations × FP16/BF16/FP8/INT8/FP4 = **20 cells**. Native FP4 remains committed. INT4 emulation is not approved.

Approval is SHA256-pinned in approval.json. The four excluded INT4 records, prior inventory and negative feasibility evidence are retained; frozen six-tier sources and evidence have not been edited. The pre-revision proposal source/PDF/budget are preserved byte-for-byte in proposal/archive/six-tier-before-2026-10-07/. The current proposal is a working revision; no resubmission has occurred.

## Active commands

Run all commands inside Docker (see root README). The current inventory is experiments/phase_a_setup/2026-10-07-five-native-scope/inventory.json.

~~~bash
python -m scripts.run_active_study --inventory experiments/phase_a_setup/2026-10-07-five-native-scope/inventory.json --output NEW_PLAN
python -m scripts.audit_active_precision_contract --output NEW_AUDIT
# After all prerequisites and A5 pass:
python -m scripts.run_active_study --inventory INVENTORY --precision-contract CONTRACT --config CONFIG --precision TIER --run --output NEW_SHARD
python -m scripts.profile_active_study --inventory INVENTORY --precision-contract CONTRACT --config CONFIG --precision TIER --mode gpu --stage backbone --output NEW_PROFILE
python -m scripts.summarize_active_study --runs SHARD_DIRS --manifest MANIFEST --output NEW_SUMMARY
python -m scripts.render_active_study --summaries FOUR_SUMMARY_FILES
~~~

The active runner reuses the frozen measurement worker with an explicitly scoped five-tier planner and gate, restores module bindings after execution and stamps its own source hashes. The active profiling, synthesis and renderer use the same approved scope. Frozen run_phase_b/profile_phase_b/audit_precision_contract/summarize_phase_b/render_phase_b and configurations.PRECISIONS retain six-tier behavior for historical reproducibility; they are not the active entry points.

## Remaining prerequisites

Existing execution registration is **12/20**, with **0/20 reviewed measurement contracts**. That execution count includes historical PointPillars weighted fallbacks; new matched native families still require dispatcher integration. The gate continues to demand native arithmetic, complete operator/accumulator maps, full native accuracy, reviewed normalization/fallback and comparison/tactic policies, production boundaries, pinned provenance and explicit A5.

| Configuration | Missing active backends |
|---|---|
| pointpillars_kitti | FP4 |
| second_kitti | BF16, FP8, FP4 |
| pointpillars_nuscenes | FP4 |
| dsvt_kitti | FP8, INT8, FP4 |

All eight remain blocked in planning. No missing cell is skipped by a readiness flag. No Phase B measurement/profiling, replay or Observation E1–E4 was started.

## Resource recomputation

Explicit five-tier work packages total **27.104722 hours**; the existing 2.5× contingency gives **67.761805 hours**, rounded to **70 study reservation hours**. The separately approved DSVT training allowance stays **27.921133 hours**, giving **97.921133 hours**, rounded to a **100-hour combined planning envelope**.

These are pilot-based planning estimates, not actual consumption, remaining-hours balances or upper bounds. Full-validation/profiling/reset uncertainties stay within the declared contingency. Past setup/training work and the historical 115-hour reservation authorization are preserved. See compute_estimate.json/.csv and proposal/EVALUATION_BUDGET.md.
