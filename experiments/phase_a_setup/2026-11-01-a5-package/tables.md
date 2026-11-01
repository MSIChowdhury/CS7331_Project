### Contracts (20 cells)

| Configuration | Tier | Backend | Ops | Fallbacks | Accumulator | Units | Opcodes | Image |
|---|---|---|---:|---:|---|---|---|---|
| pointpillars_kitti | fp16 | TRT-level1-blocks/matched-float-GEMM-deblocks | 19 | 0 | per_operator | TC 19 | `HMMA.16816.F16`, `HMMA.16816.F32` | bmq:latest |
| pointpillars_kitti | bf16 | TRT-level1-blocks/matched-float-GEMM-deblocks | 19 | 0 | FP32 | TC 19 | `HMMA.16816.F32.BF16` | bmq:latest |
| pointpillars_kitti | fp8 | TRT-level1-blocks/matched-float-GEMM-deblocks | 19 | 0 | FP32 | TC 19 | `QMMA.16832.F32.E4M3.E4M3` | bmq:latest |
| pointpillars_kitti | int8 | TRT-blocks/GEMM-deblocks | 19 | 0 | INT32 | TC+SIMT 13, TC 5, SIMT 1 | `IDP.4A.S8.S8`, `IMMA.16816.S8.S8.SAT`, `IMMA.16832.S8.S8` | bmq:latest |
| pointpillars_kitti | fp4 | lowered-GEMM/matched-FP16-FP4 | 19 | 0 | FP32 | TC 19 | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | bmq:latest |
| second_kitti | fp16 | spconv/TRT-blocks/GEMM-deblocks | 26 | 0 | per_operator | TC 26 | `HMMA.16816.F16`, `HMMA.16816.F32`, `HMMA.1688.F16`, `HMMA.1688.F32` | bmq:sparse-int8 |
| second_kitti | bf16 | lowered-GEMM/matched-FP16-BF16-FP8-FP4 | 26 | 0 | FP32 | TC 26 | `HMMA.16816.F32.BF16` | bmq:latest |
| second_kitti | fp8 | lowered-GEMM/matched-FP16-BF16-FP8-FP4 | 26 | 0 | FP32 | TC 26 | `QMMA.16832.F32.E4M3.E4M3` | bmq:latest |
| second_kitti | int8 | spconv/TRT-blocks/GEMM-deblocks | 26 | 0 | INT32 | TC 26 | `IMMA.16816.S8.S8`, `IMMA.16816.S8.S8.SAT`, `IMMA.16832.S8.S8` | bmq:sparse-int8 |
| second_kitti | fp4 | lowered-GEMM/matched-FP16-BF16-FP8-FP4 | 26 | 0 | FP32 | TC 26 | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | bmq:latest |
| pointpillars_nuscenes | fp16 | TRT-level1-blocks/matched-float-GEMM-deblocks | 19 | 0 | per_operator | TC 19 | `HMMA.16816.F16`, `HMMA.16816.F32` | bmq:latest |
| pointpillars_nuscenes | bf16 | TRT-level1-blocks/matched-float-GEMM-deblocks | 19 | 0 | FP32 | TC 19 | `HMMA.16816.F32.BF16` | bmq:latest |
| pointpillars_nuscenes | fp8 | TRT-level1-blocks/matched-float-GEMM-deblocks | 19 | 0 | FP32 | TC 19 | `QMMA.16832.F32.E4M3.E4M3` | bmq:latest |
| pointpillars_nuscenes | int8 | TRT-blocks/GEMM-deblocks | 19 | 0 | INT32 | TC+SIMT 13, TC 6 | `IDP.4A.S8.S8`, `IMMA.16816.S8.S8.SAT`, `IMMA.16832.S8.S8` | bmq:latest |
| pointpillars_nuscenes | fp4 | lowered-GEMM/matched-FP16-FP4 | 19 | 0 | FP32 | TC 19 | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | bmq:latest |
| dsvt_kitti | fp16 | pytorch | 78 | 0 | FP32 | TC 78 | `HMMA.16816.F32` | bmq:latest |
| dsvt_kitti | bf16 | pytorch | 78 | 0 | FP32 | TC 78 | `HMMA.16816.F32.BF16` | bmq:latest |
| dsvt_kitti | fp8 | lowered-GEMM/matched-FP16-FP8-INT8-FP4 | 78 | 0 | FP32 | TC 78 | `QMMA.16832.F32.E4M3.E4M3` | bmq:latest |
| dsvt_kitti | int8 | lowered-GEMM/matched-FP16-FP8-INT8-FP4 | 78 | 0 | INT32 | TC 78 | `IMMA.16832.S8.S8.SAT` | bmq:latest |
| dsvt_kitti | fp4 | lowered-GEMM/matched-FP16-FP8-INT8-FP4 | 78 | 0 | FP32 | TC 78 | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | bmq:latest |

### Accuracy, kitti: Car / Ped / Cyc (KITTI strict 3D AP_R11 moderate)

| Configuration | Tier | Frames | Cell | Matched FP16 | Δ vs matched FP16 (pp) | Family offset vs own FP16 cell (pp) |
|---|---|---:|---|---|---|---|
| pointpillars_kitti | fp16 | 3769 | 77.27 / 52.30 / 62.71 | 77.27 / 52.30 / 62.71 | +0.00 / +0.00 / +0.00 | +0.00 / +0.00 / +0.00 |
| pointpillars_kitti | bf16 | 3769 | 77.29 / 52.27 / 62.73 | 77.27 / 52.30 / 62.71 | +0.02 / -0.03 / +0.02 | +0.00 / +0.00 / +0.00 |
| pointpillars_kitti | fp8 | 3769 | 77.03 / 52.27 / 62.33 | 77.27 / 52.30 / 62.71 | -0.23 / -0.03 / -0.37 | +0.00 / +0.00 / +0.00 |
| pointpillars_kitti | int8 | 3769 | 45.27 / 27.80 / 16.14 | 77.33 / 52.23 / 62.72 | -32.05 / -24.43 / -46.58 | +0.06 / -0.07 / +0.01 |
| pointpillars_kitti | fp4 | 3769 | 76.38 / 49.63 / 61.95 | 77.23 / 52.28 / 62.73 | -0.85 / -2.65 / -0.77 | -0.04 / -0.02 / +0.02 |
| second_kitti | fp16 | 3769 | 78.61 / 52.97 / 67.06 | 78.61 / 52.97 / 67.06 | +0.00 / +0.00 / +0.00 | +0.00 / +0.00 / +0.00 |
| second_kitti | bf16 | 3769 | 78.64 / 52.92 / 67.18 | 78.62 / 52.97 / 67.13 | +0.02 / -0.06 / +0.05 | +0.01 / +0.00 / +0.06 |
| second_kitti | fp8 | 3769 | 78.54 / 53.02 / 64.98 | 78.62 / 52.97 / 67.13 | -0.07 / +0.05 / -2.14 | +0.01 / +0.00 / +0.06 |
| second_kitti | int8 | 3769 | 68.33 / 12.51 / 37.14 | 78.61 / 52.97 / 67.06 | -10.28 / -40.46 / -29.93 | +0.00 / +0.00 / +0.00 |
| second_kitti | fp4 | 3769 | 72.85 / 47.81 / 54.32 | 78.62 / 52.97 / 67.13 | -5.77 / -5.16 / -12.80 | +0.01 / +0.00 / +0.06 |
| dsvt_kitti | fp16 | 3769 | 77.22 / 57.69 / 67.69 | 77.22 / 57.69 / 67.69 | +0.00 / +0.00 / +0.00 | +0.00 / +0.00 / +0.00 |
| dsvt_kitti | bf16 | 3769 | 77.24 / 57.52 / 67.88 | 77.22 / 57.69 / 67.69 | +0.02 / -0.17 / +0.19 | +0.00 / +0.00 / +0.00 |
| dsvt_kitti | fp8 | 3769 | 76.75 / 57.19 / 67.67 | 77.26 / 57.68 / 67.73 | -0.50 / -0.49 / -0.05 | +0.04 / -0.00 / +0.03 |
| dsvt_kitti | int8 | 3769 | 71.45 / 55.67 / 66.31 | 77.26 / 57.68 / 67.73 | -5.81 / -2.02 / -1.41 | +0.04 / -0.00 / +0.03 |
| dsvt_kitti | fp4 | 3769 | 75.67 / 56.82 / 68.31 | 77.26 / 57.68 / 67.73 | -1.58 / -0.86 / +0.58 | +0.04 / -0.00 / +0.03 |

### Accuracy, nuscenes: mAP / NDS (nuScenes)

| Configuration | Tier | Frames | Cell | Matched FP16 | Δ vs matched FP16 (pp) | Family offset vs own FP16 cell (pp) |
|---|---|---:|---|---|---|---|
| pointpillars_nuscenes | fp16 | 6019 | 44.67 / 58.27 | 44.67 / 58.27 | +0.00 / +0.00 | +0.00 / +0.00 |
| pointpillars_nuscenes | bf16 | 6019 | 44.69 / 58.27 | 44.67 / 58.27 | +0.02 / -0.00 | +0.00 / +0.00 |
| pointpillars_nuscenes | fp8 | 6019 | 43.26 / 57.48 | 44.67 / 58.27 | -1.41 / -0.80 | +0.00 / +0.00 |
| pointpillars_nuscenes | int8 | 6019 | 3.03 / 14.37 | 44.67 / 58.27 | -41.64 / -43.91 | +0.00 / +0.00 |
| pointpillars_nuscenes | fp4 | 6019 | 39.24 / 54.75 | 44.70 / 58.28 | -5.46 / -3.53 | +0.03 / +0.01 |

### Diagnostic forward latency (one frozen training frame; not a study result)

| Configuration | Tier | Backend kind | Cell ms | Matched FP16 ms | Cell / matched | Matched / own FP16 cell |
|---|---|---|---:|---:|---:|---:|
| pointpillars_kitti | fp16 | tensorrt | 8.0 | 8.0 | 1.0 | 1.0 |
| pointpillars_kitti | bf16 | tensorrt | 7.3 | 8.0 | 0.91 | 1.0 |
| pointpillars_kitti | fp8 | tensorrt | 7.0 | 8.0 | 0.88 | 1.0 |
| pointpillars_kitti | int8 | tensorrt | 6.9 | 7.1 | 0.97 | 0.89 |
| pointpillars_kitti | fp4 | lowered | 12.0 | 10.1 | 1.19 | 1.26 |
| second_kitti | fp16 | spconv | 9.4 | 9.4 | 1.0 | 1.0 |
| second_kitti | bf16 | lowered | 14.8 | 15.3 | 0.97 | 1.63 |
| second_kitti | fp8 | lowered | 14.0 | 15.3 | 0.92 | 1.63 |
| second_kitti | int8 | spconv | 10.0 | 9.4 | 1.06 | 1.0 |
| second_kitti | fp4 | lowered | 19.0 | 15.3 | 1.24 | 1.63 |
| pointpillars_nuscenes | fp16 | tensorrt | 26.3 | 26.3 | 1.0 | 1.0 |
| pointpillars_nuscenes | bf16 | tensorrt | 26.0 | 26.3 | 0.99 | 1.0 |
| pointpillars_nuscenes | fp8 | tensorrt | 26.2 | 26.3 | 1.0 | 1.0 |
| pointpillars_nuscenes | int8 | tensorrt | 22.5 | 26.1 | 0.86 | 0.99 |
| pointpillars_nuscenes | fp4 | lowered | 33.3 | 30.2 | 1.1 | 1.15 |
| dsvt_kitti | fp16 | native | 24.4 | 24.4 | 1.0 | 1.0 |
| dsvt_kitti | bf16 | native | 24.6 | 24.4 | 1.01 | 1.0 |
| dsvt_kitti | fp8 | lowered | 48.8 | 47.4 | 1.03 | 1.94 |
| dsvt_kitti | int8 | lowered | 54.0 | 47.4 | 1.14 | 1.94 |
| dsvt_kitti | fp4 | lowered | 57.3 | 47.4 | 1.21 | 1.94 |
