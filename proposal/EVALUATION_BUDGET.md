# Evaluation and computing-resource plan

Updated 2026-10-07 after Sameer explicitly approved five native tiers. Existing baseline/ablation settings and the separately approved DSVT training allowance are unchanged. This is a planning envelope, not measured whole-study usage or a remaining-hours balance. Proposal submission was confirmed on 2026-09-29; all 20 active contracts and explicit A5 remain required before Phase B. The pre-revision source/PDF/budget are preserved in archive/six-tier-before-2026-10-07/.

## Baselines and matched ablations

Final comparison budgets ten methods/variants:

1. Proposed kernel-generalized Q-learning.
2. Conventional discrete-table Q-learning (legacy `ema_tabular` output label).
3. Rule-based controller.
4. Fixed/no-tuning configuration.
5. OpenPCDet defaults.
6. TensorRT defaults, where supported.
7. Kernel learner with gamma=0.
8. Discrete-table learner with gamma=0.
9. Kernel learner with uniform neighbor weights.
10. Kernel learner without stage-timing and dominant-bottleneck features.

The hindsight sequence reference is computed separately from calibrated
transition costs. Uniform-precision-only comparisons reuse fixed-configuration
rows across tiers rather than needlessly duplicating identical inference.
Unimplementable or identical defaults are disclosed; unused budget is not
reassigned to extra scope without review.

Falsifiable ablation questions:

- Does continuous-state kernel generalization improve on the matched discrete
  table? This changes representation/generalization, not only weighting.
- Does distance weighting improve on uniform weighting of the same neighbors?
- Do stage timing and bottleneck identity improve on the remaining state alone?
- Does gamma=0.9 improve on gamma=0 under the same persistent action semantics?

Uniform weighting and feature removal are standard experimental controls, not
new algorithms. They narrowly test the already-proposed kernel-weighted and
bottleneck-aware contributions. The underlying established-method literature
is recorded in LEARNING_REVIEW.md. No new action, detector, dataset, neural
component, or figure is introduced; existing T3/T4 and F4/F5 hold the results.

Match data, TD targets (except the explicit gamma diagnostic), reward, action
constraints, eligibility masks, alpha, gamma, exploration budget, and initial
conditions. Uniform weighting preserves k, neighbor identities, and support
criteria. Feature removal retrains only that variant with the remaining inputs;
shared-feature scaling and other hyperparameters stay fixed. It cannot borrow
the removed timing features through its value estimator. The common safety
lookup remains unchanged so safety-policy changes do not confound this test.

Use five paired seeds and disjoint training, validation, and final test sets;
preserve real sequence order where available. Choose hyperparameters on validation
data only. Matched ablations use the selected parent settings without their own
larger search. Report mean/std and paired differences, not a favorable seed.
Freeze memory, scaling, lookup, and hyperparameters for zero-shot transfer;
disable updates and exploration. Count actual latency and accuracy violations
with their respective frame/group denominators. Include decision, update,
switching, and fallback costs. Do not infer native accuracy from a proxy reward.

## Development envelope

PointPillars/KITTI only; five committed native precision tiers, five seeds:

- Kernel search: 27 sigma/k/epsilon combinations, plus two non-default alpha
  settings and one gamma=0 setting = 30 configurations. Default alpha=0.1,
  gamma=0.9; other alpha values 0.05 and 0.2. The existing sigma/k/epsilon grid
  is {0.5,1,2} x {10,25,50} x {0.02,0.05,0.1}.
- Discrete-table search: three alpha x three epsilon values plus gamma=0 at
  otherwise default settings = 10 configurations.
- Uniform-weight and feature-removal variants: one matched setting each = 2.
- Total: 42 settings/variants. Four passes over 250 training frames, followed
  by 250 disjoint validation frames = 1,250 frame decisions per seed/setting/tier.
  This is a bounded budget, not a promise of convergence. Validation passes
  are frozen; final held-out data is not used to select settings.

Final comparison: ten methods/variants x five seeds x four configurations x
five tiers x 500 held-out frames. Controller evaluations process one decision per
frame, not 100 artificial learning updates from timing repeats. Five-seed
repetition budgets deterministic baselines conservatively as well.

Calibration/reference profiling: up to six joint configurations x five actions
= 30 configuration-action transitions, on 100 training/calibration frames per
configuration/tier. These frames are drawn from training, never final test data.
Each transition uses 10 warmups and 100 measured repeats. Reset to the source
configuration before each transition; additional reset costs are part of the
allowance below. Some transitions duplicate holds; this is an upper envelope
of condition count, not an upper bound on runtime. Reference-model mismatch
remains a limitation. Held-out inference cannot be replaced by calibration data.

## Calculation

Measured time t=0.006564384465004878 s is the mean of the two pilot tiers'
mean per-frame full-pipeline medians. Source:
`experiments/phase_0_pilot/run/compute_estimate.json`.
Only t is measured; every workload multiplier below is a planning assumption.

| Work | Formula (hours) | Hours |
|---|---|---:|
| Characterization | t x 500 x 4 x 5 x 110 x 5 / 3600 | 10.028921 |
| Calibration/reference profiling | t x 30 x 100 x 4 x 5 x 110 / 3600 | 12.034705 |
| Learning development | t x 42 x 5 x 5 x (4 x 250 + 250) / 3600 | 2.393265 |
| Final held-out comparison | t x 10 x 5 x 4 x 5 x 500 / 3600 | 0.911720 |
| Paced replay reservation | 5 x 5 x 5 x 500 x 0.1 / 3600 | 1.736111 |
| Explicit subtotal | Sum of the above | 27.104722 |
| With contingency | Subtotal x 2.5 | 67.761805 |
| Rounded study reservation | Local workstation only | **70** |
| Unchanged DSVT training allowance | Separate approved component | 27.921133 |
| Combined reservation | 70 + training allowance | 97.921133 |
| Rounded combined planning envelope | Round up to 5 hours | **100** |

Machine-readable recomputation: ../experiments/phase_a_setup/2026-10-07-five-native-scope/compute_estimate.json. Every explicit study component is recomputed with five tiers. Training is held fixed; unknown full-validation, profiling and reset costs remain in the existing contingency. The historical 115-hour reservation authorization is preserved; the lower projection does not refund past use.

Replay modes are no tuning, rules, discrete Q, kernel Q, and hindsight reference
schedule; primary configuration only. The 10 Hz rate is configured, not a claim
about the native rate of every dataset. This counts reserved wall time while
the GPU may be idle; it is not 1.74 hours of continuous GPU execution.

The 2.5x contingency is applied to the explicit subtotal once. It allows for
full-validation native accuracy runs, profiler overhead, controller computations,
transition resets, reruns, and heavier pipelines. It does not separately charge
these tasks again. Their actual costs are unknown; 70 study hours is not an upper bound.
Other configurations/tiers can be materially slower than this pilot. Re-estimate
after setup, report actual hours, and seek review for any experiment >4 hours.
Downloads, environment builds, and checkpoint training are excluded.

Reusing verified cached observations could lower costs, but the estimate assumes
live frame-equivalent evaluation; it does not promise savings from unvalidated
cache reuse. The original pilot's 30.09-hour extrapolation is retained unchanged
as a historical artifact and superseded only for current proposal planning.

## DSVT training feasibility — 2026-10-03 (separate approved allowance)

The historical six-tier proposal and 85-hour study plan are preserved in archive/six-tier-before-2026-10-07/. The current working scope uses a 70-hour study reservation; this separately approved training component is unchanged. A user-authorized bounded
DSVT/KITTI probe completed 10 warmup and 100 measured optimizer steps, using
50 verified training scenes, native FP32 and the pinned augmentation recipe
with a subset GT database. Physical batch 4 ran out of memory; physical batch
2 with accumulation 2 passed. Gradient accumulation preserves effective batch
4 but changes batch-normalization statistics.

Measured mean optimizer-step wall time is 0.5415737076610094 seconds.
For 3,712 training frames and 80 epochs, 74,240 steps project to **11.168 hours**
for the training loop. This excludes measured validation/checkpoint overhead
and may change on the full-data distribution. It is not a convergence or
accuracy result and is not a guaranteed upper bound.

Applying the existing 2.5x contingency to this new training component gives
**27.921 additional reservation hours**. The original addition to the 85-hour study reservation gave **112.921 hours**, rounded to **115 hours**. Under the approved five-tier revision, 70 + 27.921 = **97.921 hours**, rounded to a **100-hour combined planning envelope**. Sameer subsequently approved the full
80-epoch run and the additional training allowance (instruction: "Approved do it and show me").
This satisfies the AGENTS.md review for an experiment exceeding four hours.
Downloads/preparation remain outside the measured training loop. This internal
planning revision does not alter or resubmit the already submitted proposal.
See [approval record](../experiments/phase_a_setup/2026-10-03-dsvt-full-training/approval.json).

Evidence: [probe summary](../experiments/phase_a_setup/2026-10-03-dsvt-training-ready-probe/summary.json)
and [budget review](../experiments/phase_a_setup/2026-10-03-dsvt-training-ready-probe/budget_review.json).
