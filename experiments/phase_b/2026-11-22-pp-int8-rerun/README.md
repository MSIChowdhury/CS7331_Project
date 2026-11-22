# R6 — tuned PP INT8 re-measured (STATUS 2026-11-22)

INT8 = the re-registered W3b-ext engines (`../../phase_a_setup/2026-11-22-pp-int8-tuned-registration/`), interleaved
with its matched FP16* on the same day, 200 sweep frames, Phase B worker unchanged. `summarize.py` → `<config>/summary.json`.

| | KITTI FP16* / INT8 [Nov INT8] | nuScenes FP16* / INT8 [Nov INT8] |
|---|---|---|
| Frame median (ms) | 7.10 / 6.99 [6.91] | 30.46 / 30.30 [29.92] |
| Backbone marginal (ms) | 1.60 / 1.50 [1.52] (1.07x; Nov 1.07x) | 1.16 / 0.90 [0.96] (1.28x; Nov 1.31x) |
| NMS isolated (ms) | 0.85 [0.69] | 3.47 [1.15] |
| E1 Amdahl gap | -0.09% | +0.31% |
| E2 dominant stage FP16* -> INT8 | preprocess -> preprocess [Nov preprocess] | head_nms -> head_nms [Nov preprocess] |

Pre-registered claims:
- **R6a (backbone within 5% of Nov): KITTI holds (-1.0%); nuScenes falsified as stated (-6.6%).** The matched FP16*
  backbone was 8.7% faster the same day (1.156 vs 1.266 ms in November), so the speedup over FP16* is ~unchanged.
- **R6b (E1/E2 unchanged): E1 holds (gap < 15% on both). E2 falsified on nuScenes:** November's INT8 bottleneck was
  preprocess (head_nms at FP16*); the tuned INT8 keeps head_nms, i.e. the November "migration" came from the collapsed
  detections giving NMS less work. KITTI E2 unchanged.
- **R6c (INT8 NMS rises vs Nov on both): holds** (0.69 -> 0.85 ms, 1.15 -> 3.47 ms).
