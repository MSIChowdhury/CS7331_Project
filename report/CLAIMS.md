# Claims Ledger

Every number in `report.tex` maps to a committed artifact. Rows for the existing draft are added section by section
during W3 (the draft already carries a source comment beside each number). W1 rows below, 2026-11-17.

| Claim | Value | Source |
|---|---|---|
| Fixed CPU@0.5 mean latency, controller_test, FP16/BF16/FP8/INT8/FP4 | 6.866 / 6.999 / 6.694 / 6.490 / 12.083 ms | `results/tables/autotuner_effectiveness_table.tex` (from `experiments/phase_c/2026-11-17-controller-evaluation/results.csv`) |
| Hindsight per-frame headroom vs fixed | 0.006-0.089 ms (T3 reference row) | same |
| Rule-based vs fixed | +0.002 ms, never moves | same |
| Plain-table TQL vs fixed, with overhead | +0.097 +- 0.004 ms; overhead 0.042 ms/frame | `results/tables/qlearning_robustness_table.tex`, T3 |
| Kernel TQL vs fixed, with overhead | +0.361 +- 0.034 ms; overhead 0.296 ms/frame | same |
| Frame time alone vs fixed (table / kernel) | +0.055 / +0.064 ms | T4 |
| Learner mAP change vs fixed (table / kernel) | +1.10 to +2.11 / +1.26 to +4.25 points | T3 (`accuracy.csv`) |
| OpenPCDet default (GPU@0.1) vs fixed | +0.280 to +0.390 ms; mAP +3.03 to +26.19 points (INT8 is +26.19) | T3 (`openpcdet-default/accuracy.csv`) |
| Safety / accuracy / deadline violations | 0 / 0 of 25 per learner / 0 | T4 |
| Kernel validation latency spread over sigma x k x epsilon | 0.075 ms over 27 settings | T4 (`sensitivity.csv`) |
| Updates until Q estimates stabilize (tol 0.5) | kernel 3,190 +- 1,696; table 11,745 +- 135 (5/5 seeds each) | T4 (`convergence_seeds.csv`) |
| FP4 vs matched FP16* GPU energy per frame | x1.30 (PP nuScenes) to x1.57 (SECOND) | `experiments/phase_b/2026-11-17-energy/summary.csv` |
| FP4 vs matched FP16* GPU+CPU energy per frame | x1.25 to x1.50, 95% CIs within +-0.02 | same |
| FP4 vs matched FP16* latency | x1.09 to x1.24 | same |
| GPU mean power, FP16* -> FP4 | PP KITTI 37.8 -> 49.2 W; SECOND 43.3 -> 54.8; PP nuScenes 27.5 -> 33.0; DSVT 54.9 -> 70.9 | same |
| FP4 vs production FP16 GPU+CPU energy | x1.53 (PP nuScenes) to x3.97 (SECOND) | same |
