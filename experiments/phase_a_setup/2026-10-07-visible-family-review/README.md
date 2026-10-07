# Matched PointPillars operator review — 2026-10-07

TensorRT operator identity is resolved for the new frozen FP16/BF16/FP8 families. Phase B remains gated.

| Dataset | Tier | Full frames | Native accuracy | Operators individually proved |
|---|---|---:|---|---:|
| pointpillars_kitti | fp16 | 3,769 | Car moderate strict 3D AP_R11 77.2678% | 19 |
| pointpillars_kitti | bf16 | 3,769 | Car moderate strict 3D AP_R11 77.2865% | 19 |
| pointpillars_kitti | fp8 | 3,769 | Car moderate strict 3D AP_R11 77.0347% | 19 |
| pointpillars_nuscenes | fp16 | 6,019 | mAP 44.6699%, NDS 58.2732% | 19 |
| pointpillars_nuscenes | bf16 | 6,019 | mAP 44.6866%, NDS 58.2705% | 19 |
| pointpillars_nuscenes | fp8 | 6,019 | mAP 43.2571%, NDS 57.4769% | 19 |

All 114 operator/tier pairs have executed PC-correlated instruction counters after ten real production warmups. Dense logical identities match individual TensorRT layer names, or exact Myelin operator NVTX names inside fused groups, against SHA256-pinned inspectors. No identities are assigned by launch order. The nuScenes singleton downsampling fallback is allowed only when the SHA256-pinned ONNX graph contains exactly one static-weight convolution and no other weighted/control-flow operators; ambiguous or multi-operator groups fail closed.

Both datasets have a fresh matched FP16 baseline: all tiers use builder level 1 and identical GEMM geometry/padding. The original checkpoint, frozen training-only FP8 graphs/scales and FP32 encoder/head and explicit deblock normalization remain fixed. All deployment packing, casts, layouts, scaling and bias remain inside forward. Actual detector and stage/ablation checks passed on two training frames per tier. These setup checks and full native accuracy are not latency/energy or Observations E1–E4.

FP16 uses FP16 matrix accumulation in 33 dense operators and FP32 in five deconvolution GEMMs across the two datasets. All 76 BF16/FP8 operators use FP32 matrix accumulation. This evidence covers one frozen training frame per dataset/tier; shape/tactic generalization and formal policy review remain pending.

The bounded INT4 matrix compiled 16 routes and executed ten on SM120. All ten execute S8/S8, including both legal PTX shapes, sm_120/sm_120a, O0/O2/O3 and portable compute_80 driver JIT. Static older-target controls are not executions on those GPUs. This rejects the tested routes as native INT4, without claiming every future toolchain is unsupported.

The concrete scope options are in [DECISION.md](../2026-10-07-int4-target-matrix/DECISION.md). Neither has been applied. The current 24-cell gate, original inventory and historical source hashes are preserved. Twelve missing paths, PointPillars dispatcher integration, all measurement contracts and explicit A5 acceptance remain required.

Regression verification: 246 passed; 26 warnings. Saved 60 native accuracy ResultRows to results/csvs/phase_a_pointpillars_visible_family_accuracy.csv. No new study figure is added for this prerequisite review.
