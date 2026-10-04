# PointPillars / nuScenes FP16 baseline
Complete official trainval LiDAR data and native ten-sweep inputs. Evaluated all 6,019 official validation frames with the fixed published checkpoint: 44.6967% mAP and 58.2837% NDS, versus the recorded 44.63% / 58.23% reference (+0.0667 / +0.0537 percentage points).

Dense 2D backbone FP16; VFE and multihead FP32. No training, tuning, timing, energy or Observation E1–E4. All 60,534 required LiDAR/metadata inputs passed integrity checks. Result CSV, manifest, cached predictions and native metrics hashes were verified in completion_review.json. Caches and raw data remain ignored. Unsupported per-class nuScenes error metrics are native protocol NaNs; aggregate mAP/NDS are finite.

All four FP16 baselines are now measured. Other precision prerequisites still block the Phase B sweep.
