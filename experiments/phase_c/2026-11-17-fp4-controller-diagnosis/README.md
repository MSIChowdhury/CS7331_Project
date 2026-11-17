# FP4 controller diagnosis (PP KITTI), 2026-11-17

Why kernel Q and table Q lose to the fixed CPU@0.5 policy on the FP4 tier. FP4 only: the other four tiers'
controller traces were not collected yet. Not a reported result; it explains one before the full evaluation runs.

Inputs: `experiments/phase_c/2026-11-16-controller-traces/fp4-controller_{train,validation,test}` (FP4 test re-run
2026-11-17 after a host hard stop; the partial run is kept as `fp4-controller_test.interrupted-2026-11-16`) and
`experiments/phase_c/2026-11-15-calibration/fp4`.

## Files

- `fp4-eval/`: `scripts/run_controllers.py` then `scripts/score_policy_accuracy.py`, with `TIERS` patched to `("fp4",)`
  from outside (no committed code changed), 5 seeds, 3 grid seeds. Validation chose kernel sigma 0.5, k 10,
  epsilon 0.1 and table epsilon 0.02. Its JSON outputs (run.json, policy_settings.json, convergence.json) stay local
  because the repo ignores `*.json`; `diagnose_estimates.py` reads the chosen values from that run.json.
- `diagnose_loss.py` / `.txt`: static per-setting latency, per-frame oracle headroom, predictability of the per-frame
  best setting, and the loss split into exploration vs greedy choice (fresh learners per seed).
- `diagnose_estimates.py` / `.txt`: Q-estimate noise in three environments: A measured traces; B per-frame setting
  noise removed (setting effect = constant train-mean offset); C fully constant per-setting latency.

Run from the repo root inside `bmq:sparse-int8` with `PYTHONPATH=/workspace`:
`python <script> experiments/phase_c/2026-11-17-fp4-controller-diagnosis/fp4-eval` (CPU only).
Kept exactly as run. Two harmless leftovers: `m.TIERS_ = None` in `diagnose_loss.py` is unused, and the
`at CPU@0.5 0` field in `diagnose_estimates.txt` is a dead print (always 0); the `picks` field is the real share.

## Findings

1. **0.23 of the 0.31 ms kernel-Q loss is controller overhead** (decision 0.102 + update 0.128 ms per frame), which
   `summarize()` correctly counts as latency. Frame time alone: kernel 12.165, table 12.158, fixed 12.083 ms.
2. **Headroom is below what overhead allows.** CPU@0.5 is the best eligible static setting on all three roles
   (threshold 0.7 is ineligible: -15.2 pp). A per-frame hindsight oracle gains 0.096 ms (0.8%). Per-frame advantages
   (sd ~0.35 ms around a ~0.1 ms mean) are not predictable from the state: |corr| <= 0.06 with points, 0.13-0.28 with
   previous latency. Exploration is not the cause: greedy/explore x frozen/learning all sit +0.07 to +0.08 ms.
3. **The estimator cannot resolve a ~1 Q-unit gap.** The two hold actions at CPU@0.5 should have equal Q; their gap
   has sd 3.9 (kernel) / 5.2 (table) on measured traces, against a true hold-vs-switch gap of 0.96. Removing per-frame
   setting noise (env B) barely changes this. With fully constant latencies (env C) kernel Q still holds CPU@0.5 on
   only 52% of frames (+0.051 ms); table Q reaches 85% (+0.016 ms). Likely causes, not isolated: data budget
   (250 frames x 10 epochs, alpha 0.1), append-only kernel memory averaging unconverged early estimates, and the
   grid-edge choice sigma 0.5 / k 10. No code bug found.
4. **Correction.** An earlier unpaired average suggested Q systematically favours switching placement. Paired on the
   same states, switching CPU->GPU at CPU@0.5 is ranked worse on average (-1.90 vs true -0.96) but wrongly in 23% of
   states. The earlier pattern was an artifact of averaging over different state sets.

Safety: 0 lookup violations; 0 accuracy violations in 35 labeled groups (largest drop vs fixed 0.03 pp).
Not done: learner tuning to resolve 0.1 ms gaps (new scope; cannot beat 0.23 ms overhead at FP4).
