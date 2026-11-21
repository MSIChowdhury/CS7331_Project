# Phase B F3 rerun (P1-P3, pre-declared in STATUS 2026-11-20, commit 3f4052c)

FP4 cell and its matched FP16* baseline per configuration, both on the F3 glue (`scripts/run_f3_study.py` via
`scripts/run_f3_phase_b.sh`), 200 sweep frames, 8 interleaved shards of 25 per cell, energy included. Summaries:
`<config>/summary/summary.{json,txt}` (`scripts/summarize_f3_study.py`; November pinned-glue values in brackets).

| Config | backbone FP16* → FP4 | frame FP16* → FP4 [pinned glue] | bottleneck FP16* → FP4 | Amdahl gap |
|---|---|---|---|---|
| PP KITTI | 3.12 → 2.71 ms (1.15×) | 8.66 → 8.32 [10.32 → 12.16] | preprocess → preprocess | 0.84% |
| SECOND | 7.60 → 6.43 (1.18×) | 11.81 → 10.63 [14.72 → 18.25] | backbone → backbone | −0.09% |
| PP nuScenes | 2.75 → 2.53 (1.09×) | 34.41 → 34.48 [35.40 → 38.47] | head_nms → head_nms | 0.85% |
| DSVT | 29.14 → 23.89 (1.22×) | 36.12 → 30.90 [43.60 → 51.91] | backbone → backbone | 0.12% |

P1 holds (FP4 backbone faster than F3 FP16* on PP KITTI, SECOND, DSVT; PP nuScenes also > 1.0, not predicted).
P2 holds (E2 not confirmed anywhere; PP KITTI's dominant stage is preprocess for both). P3 holds (gap < 15% in all four).
With equal glue FP4 now lowers whole-frame latency on PP KITTI, SECOND and DSVT (it raised it with the pinned glue);
on PP nuScenes the frame is NMS/preprocess-bound and FP4's backbone gain does not reach the frame (+0.07 ms).
