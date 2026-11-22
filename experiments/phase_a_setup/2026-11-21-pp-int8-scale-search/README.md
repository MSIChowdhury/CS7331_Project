# W3b / W3b-ext — PointPillars INT8 activation-scale search (STATUS 2026-11-21/22)

`scripts/tune_pp_int8_scales.py` (bmq:latest). Per TensorRT INT8 engine of the frozen PointPillars family (blocks 0-2,
nuScenes downsample), every activation scale of the October-reconstructed entropy cache is multiplied by one alpha and
the engine is rebuilt from that cache (weights unchanged). Positive control: alpha = 1 rebuilds every native engine bit
for bit (`*/search.json` positive_control). Selection uses only training-split frames (controller_train minus the 100
calibration frames, 150 per dataset, with labels); full validation runs once per chosen set
(`scripts/diagnose_pp_int8_blocks.py --tuned`). Raw engines are not committed (rebuildable from the caches + alphas).

| | KITTI Car mod. AP_R11 | KITTI 3-class mAP R40 | nuScenes mAP / NDS |
|---|---|---|---|
| FP16 (matched) | 77.33 | 64.27 | 44.67 / 58.27 |
| INT8 (study, entropy) | 45.27 | 26.04 | 3.03 / 14.37 |
| W3b, alpha in {0.25..2.0} | 68.99 | 50.50 | 27.45 / 46.71 |
| W3b-ext, alpha in {2.0..8.0} | **76.24** | **59.87** | **40.89 / 55.95** |
| Bar (declared) | >= 74.33 | | >= 39.67 |

Chosen alphas: W3b KITTI block0 1.4, block1 2.0, block2 1.4; nuScenes all 2.0. W3b-ext KITTI block0 2.0, block1 5.6,
block2 2.0; nuScenes block0 2.0, block1 5.6, block2 4.0, downsample 5.6.
W3b falsified (both datasets short of the bar); W3b-ext holds on both. Shrinking scales (alpha < 1) destroys detection
on every engine; the entropy calibrator's ranges were too tight, and block 1's input range has to grow ~5.6x. The
earlier rounding-to-zero reading (STATUS 2026-10-07) pointed the wrong way.
