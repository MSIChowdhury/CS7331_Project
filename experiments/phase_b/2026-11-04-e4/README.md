# Observation E4 — cross-configuration consistency (2026-11-04)

`scripts/synthesize_e4.py` over the four reviewed Phase B summaries (sha256 of each recorded in `e4.json`). No
measurement. E4 has no predeclared numeric threshold ("report per-config, don't assume consistency"), so it compares
the predeclared per-config verdicts only, across the three named contrasts. Every value is given against the matched
FP16 (D1) and production FP16 (A5 latency rule).

| Configuration | Backbone share at production FP16 | E1 gap at FP4 vs matched FP16 (production) | E1 | Bottleneck: matched FP16 → FP4 (production FP16) | E2 | NMS range/mean | E3 latency <10% | NMS share change FP4−FP16, pp (production) | FP4 speedup vs matched FP16 (production) | Matched/production FP16 |
|---|---|---|---|---|---|---|---|---|---|---|
| PP KITTI | 22.8% | 0.37% (−0.01%) | no | backbone → backbone (preprocess) | no | 22.2% | no | −1.0 (−4.6) | 0.85x (0.59x) | 1.43 |
| SECOND KITTI | 54.6% | −0.07% (−0.04%) | no | backbone → backbone (backbone) | no | 9.4% | yes | −1.2 (−3.6) | 0.81x (0.50x) | 1.60 |
| PP nuScenes | 3.9% | 0.93% (0.67%) | no | head_nms → head_nms (head_nms) | no | 80.6% | no | +0.1 (−0.8) | 0.92x (0.84x) | 1.10 |
| DSVT KITTI | 67.8% | −0.04% (−1.02%) | no | backbone → backbone (backbone) | no | 4.0% | yes | −0.4 (−2.2) | 0.84x (0.44x) | 1.93 |

| Contrast | Pair | E1 same | E2 same | E3 latency-flat same |
|---|---|---|---|---|
| CNN density | PP KITTI vs SECOND KITTI | yes (not confirmed) | yes (not confirmed) | no (fails vs holds) |
| Dataset | PP KITTI vs PP nuScenes | yes (not confirmed) | yes (not confirmed) | yes (fails in both) |
| Architecture class | PP KITTI vs DSVT KITTI | yes (not confirmed) | yes (not confirmed) | no (fails vs holds) |

All four: E1 and E2 consistent (not confirmed in any configuration); E3's latency component is not consistent.

Context, not a verdict: the E3 latency differences follow the INT8 cells. On both PointPillars configurations INT8
leaves far fewer detections (PP KITTI 5.8 vs 16.6, PP nuScenes 11.0 vs 97.0 per frame; A5 accuracy collapse), which
makes NMS cheaper; the two configurations where NMS stays within 10% (SECOND, DSVT) have no such collapse in NMS
workload. E3's "share rises materially" has no cutoff and is reported as measured; it fell or stayed flat in every
configuration under both views. Agreement of non-confirmed verdicts is consistency of a negative result.
