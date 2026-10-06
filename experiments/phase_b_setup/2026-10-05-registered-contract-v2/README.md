# Phase B precision contract audit

All 24 cells are retained. This is a provenance/semantics audit, not an E1–E4 result.

| Configuration | Tier | Execution evidence | Requested-format operators | Fallback operators |
|---|---|---|---:|---:|
| pointpillars_kitti | fp16 | requested_formats_on_all_inspected_weighted_operators | 19/19 | 0 |
| pointpillars_kitti | bf16 | mixed_precision_backbone | 16/19 | 3 |
| pointpillars_kitti | fp8 | mixed_precision_backbone | 16/19 | 3 |
| pointpillars_kitti | int8 | mixed_precision_backbone | 16/19 | 3 |
| pointpillars_kitti | fp4 | unverified | unknown | unknown |
| pointpillars_kitti | int4 | unverified | unknown | unknown |
| second_kitti | fp16 | native_backbone_all_weighted | 26/26 | 0 |
| second_kitti | bf16 | unverified | unknown | unknown |
| second_kitti | fp8 | unverified | unknown | unknown |
| second_kitti | int8 | native_backbone_all_weighted | 26/26 | 0 |
| second_kitti | fp4 | unverified | unknown | unknown |
| second_kitti | int4 | unverified | unknown | unknown |
| pointpillars_nuscenes | fp16 | requested_formats_on_all_inspected_weighted_operators | 19/19 | 0 |
| pointpillars_nuscenes | bf16 | mixed_precision_backbone | 17/19 | 2 |
| pointpillars_nuscenes | fp8 | mixed_precision_backbone | 17/19 | 2 |
| pointpillars_nuscenes | int8 | mixed_precision_backbone | 17/19 | 2 |
| pointpillars_nuscenes | fp4 | unverified | unknown | unknown |
| pointpillars_nuscenes | int4 | unverified | unknown | unknown |
| dsvt_kitti | fp16 | typed_cuda_execution | unknown | unknown |
| dsvt_kitti | bf16 | typed_cuda_execution | unknown | unknown |
| dsvt_kitti | fp8 | unverified | unknown | unknown |
| dsvt_kitti | int8 | unverified | unknown | unknown |
| dsvt_kitti | fp4 | unverified | unknown | unknown |
| dsvt_kitti | int4 | unverified | unknown | unknown |

Execution-validated cells: 12/24. Reviewed measurement-contract cells: 0/24.

Execution registration is separate from formal measurement readiness; mixed/tactic-dependent accumulation is retained.
Operand formats do not establish weight storage, accumulator precision or executed instruction coverage.
Three KITTI and two nuScenes transposed convolutions use FP16 in each non-FP16 PointPillars path.
No unsupported/fake-quant/weight-only path is relabeled native.

See PRECISION_CONTRACT.md for the comparison and acceptance rules.
