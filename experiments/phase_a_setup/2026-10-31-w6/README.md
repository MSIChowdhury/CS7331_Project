# W6 — Measurement contracts for all 20 cells (2026-10-31)

Plan: `../2026-10-29-remaining-prerequisites/PLAN.md` (W6). Decisions by Sameer on 2026-10-31:
"Time-boxed optimization" of the lowered glue, and "Prove native path" for the native DSVT FP16/BF16 cells.
Result: **20/20 cells evidence-complete; 0/20 study-ready**. The shape/tactic accumulator policy and the
contract review stay pending until A5, so `require_active_precision_contract` still refuses Phase B.

## 1. Lowered glue (all 8 lowered cells and their matched FP16)

Diagnostic (`../2026-10-31-w6-latency-diagnostic/`): the W2 glue's FP32 im2col, transposes, pad/cast copies
and expanded-matrix quantization dominated every lowered forward, and each FP4 pack paid a ~0.7 ms
`cudaGetDeviceProperties` call. `src/pipeline/fast_lowering.py` (installed at run time; pinned modules
unchanged) quantizes/casts before im2col and sparse gathering and writes each operand once;
`native/nvfp4_packed_cached.cpp` is the pinned packer with a once-per-device check (same CUDA kernels).

| Check | Result |
|---|---|
| Bitwise equality, W2 vs operand-first glue (`*-glue/glue.json`) | every operator call and every detection, 4 frozen training frames × every tier of all 4 families |
| Stage checks on the new glue | forward, all ablations, isolated NMS; unchanged tolerances |
| Instruction proofs (`*-instructions/`) | 12/12 tiers, unchanged opcodes, all operators |
| Full validation (`*-accuracy/`) | AP identical to the W2-glue runs in all 12 tiers |

Forward median (ms), one frozen training frame, 10 warmups + 50 runs, cudaEvent — **diagnostic, not a study result**:

| Configuration | Production FP16 | Lowered FP16 (old → new) | Lowered tiers, new glue |
|---|---:|---:|---|
| PointPillars KITTI | 7.1 (TRT) | 17.8 → 10.2 | FP4 12.2 (old 33.3) |
| SECOND KITTI | 9.3 (spconv) | 32.2 → 14.9 | BF16 14.9, FP8 13.7, FP4 18.7 (old 32.1 / 40.9 / 51.5) |
| PointPillars nuScenes | 26.4 (TRT) | 40.6 → 31.0 | FP4 33.4 (old 55.5) |
| DSVT KITTI | 24.4 (native) | 100 → 47.4 | FP8 48.8, INT8 54.0, FP4 57.3 (old 128 / 148 / 160) |

Lowered FP16 is still 1.2–1.9× slower than production FP16; the remainder is explicit im2col (the gather
runs near memory bandwidth). Optimization stopped here inside the time box. Whether this counts as
"approaching production speed" (otherwise option 3: limit E1–E4 latency claims to production-backend cells)
is for Sameer at A5.

## 2. Native DSVT FP16/BF16 per-operator proofs

`src/pipeline/native_dsvt.py` replaces `nn.MultiheadAttention` with explicit typed Q/K/V/output projections
around the same SDPA and ranges all 78 weighted operators (`bmq_native_<tier>:`). Evidence in
`../2026-10-31-native-dsvt/`: stage checks + operator/dtype inventory (`setup/`), Nsight proofs 78/78
(FP16 `HMMA.16816.F32`, BF16 `HMMA.16816.F32.BF16`, FP32 accumulation everywhere), full validation.
Latency unchanged (≈24–26 ms). Detections differ from the fused module in the last bits (score ≤3e-3;
two heading flips on near-symmetric boxes), so accuracy was re-run:

| KITTI moderate R11 | Car | Pedestrian | Cyclist |
|---|---:|---:|---:|
| FP16 explicit (fused) | 77.2215 (77.2202) | 57.6865 (57.6585) | 67.6920 (67.7010) |
| BF16 explicit (fused) | 77.2369 (77.2666) | 57.5214 (57.6486) | 67.8832 (67.9263) |

## 3. Contract audit (`../2026-10-31-w6-contract-audit/contract.json`, `coverage.csv`)

| Configuration | Tier | Backend | Operators | Accumulator | Arithmetic units | Image |
|---|---|---|---:|---|---|---|
| pointpillars_kitti | fp16 | TRT-level1-blocks/matched-float-GEMM-deblocks | 19 | per_operator | tensor_core 19 | bmq:latest |
| pointpillars_kitti | bf16 | TRT-level1-blocks/matched-float-GEMM-deblocks | 19 | FP32 | tensor_core 19 | bmq:latest |
| pointpillars_kitti | fp8 | TRT-level1-blocks/matched-float-GEMM-deblocks | 19 | FP32 | tensor_core 19 | bmq:latest |
| pointpillars_kitti | int8 | TRT-blocks/GEMM-deblocks | 19 | INT32 | tensor_core+simt 13, tensor_core 5, simt 1 | bmq:latest |
| pointpillars_kitti | fp4 | lowered-GEMM/matched-FP16-FP4 | 19 | FP32 | tensor_core 19 | bmq:latest |
| second_kitti | fp16 | spconv/TRT-blocks/GEMM-deblocks | 26 | per_operator | tensor_core 26 | bmq:sparse-int8 |
| second_kitti | bf16 | lowered-GEMM/matched-FP16-BF16-FP8-FP4 | 26 | FP32 | tensor_core 26 | bmq:latest |
| second_kitti | fp8 | lowered-GEMM/matched-FP16-BF16-FP8-FP4 | 26 | FP32 | tensor_core 26 | bmq:latest |
| second_kitti | int8 | spconv/TRT-blocks/GEMM-deblocks | 26 | INT32 | tensor_core 26 | bmq:sparse-int8 |
| second_kitti | fp4 | lowered-GEMM/matched-FP16-BF16-FP8-FP4 | 26 | FP32 | tensor_core 26 | bmq:latest |
| pointpillars_nuscenes | fp16 | TRT-level1-blocks/matched-float-GEMM-deblocks | 19 | per_operator | tensor_core 19 | bmq:latest |
| pointpillars_nuscenes | bf16 | TRT-level1-blocks/matched-float-GEMM-deblocks | 19 | FP32 | tensor_core 19 | bmq:latest |
| pointpillars_nuscenes | fp8 | TRT-level1-blocks/matched-float-GEMM-deblocks | 19 | FP32 | tensor_core 19 | bmq:latest |
| pointpillars_nuscenes | int8 | TRT-blocks/GEMM-deblocks | 19 | INT32 | tensor_core+simt 13, tensor_core 6 | bmq:latest |
| pointpillars_nuscenes | fp4 | lowered-GEMM/matched-FP16-FP4 | 19 | FP32 | tensor_core 19 | bmq:latest |
| dsvt_kitti | fp16 | pytorch | 78 | FP32 | tensor_core 78 | bmq:latest |
| dsvt_kitti | bf16 | pytorch | 78 | FP32 | tensor_core 78 | bmq:latest |
| dsvt_kitti | fp8 | lowered-GEMM/matched-FP16-FP8-INT8-FP4 | 78 | FP32 | tensor_core 78 | bmq:latest |
| dsvt_kitti | int8 | lowered-GEMM/matched-FP16-FP8-INT8-FP4 | 78 | INT32 | tensor_core 78 | bmq:latest |
| dsvt_kitti | fp4 | lowered-GEMM/matched-FP16-FP8-INT8-FP4 | 78 | FP32 | tensor_core 78 | bmq:latest |

Every cell: complete per-operator accumulator map tied to its own proof (validated with
`validate_accumulator_contract`), no weighted fallbacks, normalization and production boundary recorded,
matched FP16 named (D1). `per_operator` cells mix accumulators: SECOND spconv FP16 uses FP16 at 23/26
operators and FP32 at 3; PointPillars TRT FP16 uses FP16/FP32 per operator. INT8: PointPillars executes
Tensor Core IMMA and SIMT IDP.4A (KITTI 13 both / 5 IMMA / 1 IDP only; nuScenes 13 / 6 / 0), all S8/S8
with INT32 accumulation; SECOND and DSVT INT8 are IMMA only.

## 4. Planner and dispatch

- `scripts/run_active_study.py`: 26 jobs = 20 cells + 6 matched FP16 baselines (PP KITTI/nuScenes: INT8 GEMM
  family and FP4 lowered family; SECOND lowered; DSVT lowered). `--matched-baseline TIER` runs one.
  Each job carries its image; SECOND spconv FP16/INT8 refuse to run without the NVRTC preload.
- `src/pipeline/active_dispatch.py` is the top-level dispatcher (native DSVT → operand-first glue →
  fixed-order encoder → order-free checks → registered families); each layer refuses unstamped evidence.
- Registrations: `../2026-10-31-fast-lowering-registration/` (8 lowered cells), then
  `../2026-10-31-native-dsvt-registration/inventory.json` (**current active inventory**, 20/20 execution).
- Dispatch smoke, 20 cells + 6 matched baselines × 2 frames = 52 checks passed
  (`../2026-10-31-w6-dispatch-smoke-baselines/`; cells-only run `../2026-10-31-w6-dispatch-smoke/`).

## Disclosures

- Earlier I said "10 lowered cells"; there are 8 (PP FP4 ×2, SECOND BF16/FP8/FP4, DSVT FP8/INT8/FP4).
- The first fast-glue evidence run was stopped and redone because `fast_lowering.py` was edited while it
  ran (stale hashes); a first native capture failed because NVTX hooks returned the stack depth; both
  were fixed before the evidence here was produced, and stale outputs were removed.
- The matched-baseline evidence first lacked `source`, which the DSVT fixed-order layer reads; the
  latency diagnostic exposed it, `baseline_evidence()` fixes it, and the smoke now covers baselines.
- PRECISION_CONTRACT.md was updated (fixed-order encoder in production; W6 decisions); the 2026-10-07
  audit records pinned the old text, which stays in git history.
- Accuracy/proof evidence is from bmq:latest except SECOND spconv INT8 (bmq:sparse-int8); the images differ
  only by the NVRTC preload, and all 26 jobs pass the smoke in bmq:sparse-int8.
- Lowered DSVT keeps LayerNorm FP32; native DSVT FP16/BF16 keep LayerNorm in the tier dtype (unchanged).

## Remaining for A5 (Sameer)

Review the bounded shape/tactic accumulator policy and the 20 contracts; decide whether lowered latency is
acceptable for E1–E4 or limited to accuracy/instruction analysis; then W7 builds the A5 package.

## Commands (Docker; Nsight needs `--cap-add SYS_ADMIN --security-opt seccomp=unconfined`)

    python -m scripts.check_fast_lowering --setup SETUP --output ../2026-10-31-fast-lowering/NAME-glue
    ncu ... python -m scripts.run_fast_lowering --stamp ROOT/capture/capture.json scripts.capture_lowered_family --setup SETUP --precision TIER --output ROOT/capture
    python -m scripts.run_fast_lowering --stamp ROOT/proof.json scripts.summarize_lowered_{,dsvt_}instructions --root ROOT --setup SETUP
    python -m scripts.run_fast_lowering --stamp OUT/accuracy.json scripts.evaluate_lowered_{pointpillars,kitti} --setup SETUP --output OUT
    python -m scripts.run_native_dsvt --stamp N/setup/setup.json scripts.check_native_dsvt --output N/setup
    ncu --nvtx-include 'regex:bmq_native_.*/' ... python -m scripts.run_native_dsvt --stamp R/capture/capture.json scripts.capture_native_dsvt --precision TIER --output R/capture
    python -m scripts.summarize_native_dsvt_instructions --root R
    python -m scripts.run_native_dsvt --stamp N/accuracy-TIER/accuracy.json scripts.evaluate_native_kitti --backbone-precision TIER --output N/accuracy-TIER
    python -m scripts.review_fast_lowering --tests ../2026-10-31-fast-lowering/full-tests.txt --output ../2026-10-31-fast-lowering/review/review.json
    python -m scripts.register_fast_lowering --inventory ../2026-10-31-dsvt-fixed-order-registration/inventory.json --review ... --output ../2026-10-31-fast-lowering-registration
    python -m scripts.register_native_dsvt --inventory ../2026-10-31-fast-lowering-registration/inventory.json --output ../2026-10-31-native-dsvt-registration
    LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so python -m scripts.check_active_dispatch --inventory ../2026-10-31-native-dsvt-registration/inventory.json --output ../2026-10-31-w6-dispatch-smoke-baselines   # bmq:sparse-int8
    python -m scripts.audit_w6_contract --inventory ../2026-10-31-native-dsvt-registration/inventory.json --output ../2026-10-31-w6-contract-audit
    python -m scripts.run_active_study --inventory ../2026-10-31-native-dsvt-registration/inventory.json --output ../2026-10-31-w6-plan
    python -m scripts.diagnose_cell_latency ../2026-10-31-native-dsvt-registration/inventory.json   # diagnostic only

Regressions (bmq:sparse-int8): `../2026-10-31-fast-lowering/full-tests.txt` 393 passed (review input);
`full-tests-registration.txt` 394 passed, 26 warnings after the planner fix.
