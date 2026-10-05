Historical setup attempt; superseded by the frozen operator/precision audit and 2026-10-05-concerns-review-final. It must not be used to establish current support or measurement readiness.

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
| second_kitti | fp16 | typed_cuda_execution | unknown | unknown |
| second_kitti | bf16 | unverified | unknown | unknown |
| second_kitti | fp8 | unverified | unknown | unknown |
| second_kitti | int8 | unverified | unknown | unknown |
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

Execution-validated cells: 11/24. Reviewed measurement-contract cells: 0/24.

The latter is an additional evidence gate, not a claim that the 11 implementations stopped working.
Operand formats do not establish weight storage, accumulator precision or executed instruction coverage.
Three KITTI and two nuScenes transposed convolutions use FP16 in each non-FP16 PointPillars path.
No unsupported/fake-quant/weight-only path is relabeled native.

See PRECISION_CONTRACT.md for the comparison and acceptance rules.
