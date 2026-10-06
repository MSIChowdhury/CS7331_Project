# PointPillars native INT8 training diagnosis

The next diagnostic is complete on the same 32 previously frozen, non-calibration training frames per dataset. Original FP32 features, matched FP16, native INT8 and fixed FP32 substitution controls use identical encoded inputs. Convolution-block drift is the main contributor to final feature error; nuScenes also has substantial local error in its downsampling branch. GEMM upsampling alone does not explain the severe regression.

Feature relative L2 versus original FP32, mean ± population standard deviation over 32 training frames (lower is closer):

| Debugging path | KITTI | nuScenes |
|---|---:|---:|
| Matched FP16 | 0.078183 ± 0.007315 | 0.046824 ± 0.007566 |
| Native INT8 | 0.626185 ± 0.030705 | 0.861232 ± 0.083449 |
| INT8 with first block replaced by FP32 | 0.203890 ± 0.023099 | 0.645456 ± 0.029334 |
| INT8 with all blocks replaced by FP32 | 0.018632 ± 0.001170 | 0.230955 ± 0.017559 |
| INT8 with all branches replaced by FP32 | 0.626352 ± 0.030792 | 0.849592 ± 0.091496 |
| Historical mixed INT8/FP16 (context) | 0.608879 ± 0.038059 | 0.809560 ± 0.121486 |

The first-block substitution reduces final feature error by 67.44% / 25.05% (KITTI / nuScenes). Replacing all blocks reduces it by 97.02% / 73.18%. Replacing all branches reduces it by -0.03% / 1.35%.

Same-input INT8 block errors (0/1/2): KITTI 0.319/0.269/0.261; nuScenes 0.309/0.580/0.476. Local post-BN/ReLU GEMM branch errors are 0.072/0.013/0.010 for KITTI and 0.029/0.027 for nuScenes. nuScenes branch zero is a separately compiled Conv2d, with local error 0.314. Every single-block/branch control, pre-BN/BN comparison and per-frame metric is retained in the linked diagnoses. The full FP32 control is exact; original OpenPCDet dictionary forward independently matches the diagnostic reference on two training frames per dataset. Candidate manual traces exactly match production forward on the first frozen diagnostic frame per dataset/tier.

GEMM inputs show effectively zero clipping on these frames, while 2.75–6.75% of nonzero inputs round to zero depending on branch. This does not measure internal TensorRT activation quantizers and does not establish that any calibration recipe will recover detection accuracy. Fixed downstream scales remain unchanged during substitutions, so controls include interactions and distribution changes.

Next accuracy investigation: inspect the first convolution block's internal activation quantizers and per-layer errors using the existing frozen training roles, then nuScenes' downsampling branch and later blocks. Compare any proposed calibration correction on training features before freezing a new candidate. Prior min/max and absmax trials did not improve the earlier family; do not repeat them blindly or select a remedy from held-out AP. Preserve the existing native INT8 candidate as a valid implementation with poor accuracy. FP32 controls are never installed as production fallbacks.

All 184 regressions pass. Existing PointPillars setup/instruction/full-validation SHA links and registered SECOND source hashes are unchanged. Registered execution availability remains 12/24, reviewed contracts 0/24; Phase A/A5 and Phase B remain gated. BF16/FP8 weighted gaps, twelve unavailable precision cells, matched-family integration and formal review remain.

Artifacts: [review](review.json), [KITTI diagnosis](../2026-10-06-pp-kitti-int8-drift/diagnosis.json), [nuScenes diagnosis](../2026-10-06-pp-nuscenes-int8-drift/diagnosis.json), [combined diagnostic CSV](../../../results/csvs/phase_a_pointpillars_training_feature_drift.csv), [tests](full-tests.txt). This is prerequisite debugging evidence, so feature error is not placed in ResultRow detection-accuracy fields and no publication figure is added outside FIGURES.md.

Reproduce in bmq:sparse-int8 with the repository at /workspace, using fresh output directories:

    python -m scripts.diagnose_pointpillars_gemm_drift --dataset kitti --output NEW_KITTI_DIAGNOSIS
    python -m scripts.diagnose_pointpillars_gemm_drift --dataset nuscenes --output NEW_NUSCENES_DIAGNOSIS
    LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so python -m pytest -q tests

The review uses the canonical snapshots above and refuses to replace its review or combined CSV. No dataset, weights, engines or calibration arrays are committed.
