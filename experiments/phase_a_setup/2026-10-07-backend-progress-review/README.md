# Phase A backend progress — 2026-10-07

Executed the next prerequisite work; Phase B remains gated.

Training-only KITTI calibration corrections (32 fixed diagnostic frames, disjoint from 100 calibration identities and held-out):

| Recipe | Mean final feature relative L2 | Decision |
|---|---:|---|
| Original entropy INT8 | 0.626185 | Existing frozen comparison |
| Histogram MSE range | 0.788987 | Reject before held-out AP |
| Activation-only output reconstruction | 0.636901 | Reject before held-out AP |

The second correction is a narrow activation-only variant inspired by EasyQuant, using normalized squared output error; it is not a reproduction of its alternating weight/activation scale optimization or cosine objective. The histogram correction applies NVIDIA's established MSE range selection. Original weights, W8A8 semantics, frozen training identities and native coverage are retained. Neither proposal passed its predeclared training criterion; no held-out accuracy selected either recipe.

Complete PointPillars BF16/FP8 candidates retain the original detector topology and checkpoint, FP32 encoder/head and explicit deblock BN. Three TRT blocks plus native floating GEMM deblocks are used; nuScenes' downsampling convolution is separate. All required conversions, layout changes, scaling, padding, GEMM and concatenation stay inside forward. Actual OpenPCDet forward, cached-stage ablations and isolated NMS pass on two frozen training frames per candidate.

| Configuration | Precision | Full validation frames | Native accuracy |
|---|---|---:|---|
| pointpillars_kitti | bf16 | 3769 | Car moderate 3D AP_R11 77.2815% |
| pointpillars_kitti | fp8 | 3769 | Car moderate 3D AP_R11 77.0347% |
| pointpillars_nuscenes | bf16 | 6019 | mAP 44.6808%, NDS 58.2652% |
| pointpillars_nuscenes | fp8 | 6019 | mAP 43.2571%, NDS 57.4769% |

The matched KITTI FP16 baseline was 77.3253% Car moderate AP_R11. These are setup accuracy results, not speedup or Observation E1–E4. No held-out labels/AP chose a checkpoint, calibration or fallback policy.

Nsight proves 19 requested-precision weighted kernels at the expected block/deblock boundaries in each of four candidate captures, after ten warmups. TensorRT foreign nodes hide individual internal convolution names: only the three KITTI or two nuScenes deconvolutions have individually verified identities. The strict per-operator reader rejects these captures as full contracts. Block-level evidence is explicitly retained at its actual level; no identities are invented from kernel launch order.

The operator prerequisite separately proves all 15 BF16/FP8/FP4 combinations of five original transposed convolutions, with FP32 accumulation and 45 numerical frame comparisons. Numerical relative L2 versus restored-operand FP32 is 0.001604–0.001714. FP4 remains an operator prerequisite, not a complete PointPillars FP4 backbone.

Both legal signed-INT4 PTX forms (m8n8k32 and m16n8k64) compute the known positive/negative patterns correctly on SM120. Executed physical instructions are IMMA with S8/S8 operands, not S4/S4. This rules out these two implementations as native INT4 evidence; it does not prove that all possible compiler/toolchain/hardware paths lack native INT4. The four INT4 cells remain unsupported under the current contract.

All 227 Docker/GPU regressions pass (26 retained warnings). Registry remains 12/24; reviewed contracts remain 0/24. Preserve the strict native-tier requirements while resolving INT4 and fused-operator identity, completing the remaining paths and family integration, then reviewing all contracts and A5. No Phase B or replay run was started.

Artifacts: [review](review.json), [native accuracy ResultRows](../../../results/csvs/phase_a_pointpillars_native_float_accuracy.csv), [calibration feature comparisons](../../../results/csvs/phase_a_pointpillars_calibration_candidates.csv), [INT4 instruction audit](../2026-10-07-native-int4-probe/review.json), [deconvolution instruction proof](../2026-10-07-pp-native-float-deconv-proof/proof.json). Raw arrays, datasets, weights, engines and profiler binaries remain local/ignored.
