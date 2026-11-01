# Phase B precision and comparison contract

This contract records the five native tiers explicitly approved by Sameer on 2026-10-07: FP16, BF16, FP8 E4M3, signed INT8 and FP4 E2M1. The four-configuration study remains intact (20 active cells). Approval and active inventory: experiments/phase_a_setup/2026-10-07-five-native-scope/. Frozen six-tier modules and snapshots are historical evidence; active planning, measurement and profiling use scripts/run_active_study.py and scripts/profile_active_study.py.
It resolves the older fake-quantization allowance in METHODOLOGY.md: simulated quantization is an accuracy diagnostic, never native low-precision throughput evidence. Unsupported cells remain visible and untestable until implemented or an explicit scope revision is approved. The target GPU is the actual RTX 5080, CUDA capability 12.0 (sm_120), not sm_100.

## Tier semantics

| Tier | Weighted arithmetic operands | Scaling |
|---|---|---|
| FP16 | IEEE FP16 weights and activations | None |
| BF16 | BF16 weights and activations | None |
| FP8 | E4M3 weights and activations | Record per-tensor/channel/block granularity, scale source, clipping and rounding |
| INT8 | Signed INT8 weights and activations | Record symmetric scales, zero point, granularity, rounding and calibration |
| FP4 | E2M1 weights and activations | Name NVFP4/MXFP4; record block size, scale dtype, global scale and rounding |

Accumulator and output precision are separate fields. They must be identified from the selected implementation and captured instructions; output dtype does not establish accumulation dtype. Keep unknown values explicit. The existing DSVT FP4 projection uses E2M1, E4M3 scales in blocks of 16, global scale 1, FP32 accumulation, BF16 GEMM output and FP32 bias; that recipe is verified only for the projection prototype, not a completed detector.

TensorRT INT4 weight-only quantization has higher-precision activations/computation and does not establish native signed W4A4 arithmetic. Q/DQ nodes, compressed weights, input casts and API enums alone do not establish low-precision weighted arithmetic.

## Version 2: per-operator matrix accumulation

Uniform accumulators remain representable as an explicit scalar backed by a complete operator map; a scalar label alone is insufficient. Heterogeneous
backbones use accumulator_precision=per_operator plus a complete
operator_accumulators map. Each unique logical weighted operator links its
matrix accumulator types to SHA256-pinned, configuration/precision-matched
executed instruction evidence and the captured frame identity. Missing,
duplicate, stale, unexecuted and unknown evidence is rejected; FP32 output
tensors never establish FP32 accumulation.

An accumulator_policy records fixed versus backend-tactic selection, the
captured training frames, the absence of demonstrated shape generalization,
and review status. The complete measurement gate additionally requires that
this bounded policy be reviewed. A capture describes its actual shape/tactic;
it does not silently promise the same accumulator for every validation/sweep
shape. Uniform scalar claims must agree with every
recorded accumulator. Version-1 frozen snapshots remain historical evidence
and cannot satisfy the version-2 measurement gate.

The matched SECOND FP16 path on captured frame 000095 uses FP16 matrix
accumulation at 23 operators and FP32 at three (first sparse convolution and
both deconvolution GEMMs); INT8 uses INT32 at all 26. Sparse fp32_accum=None
permits backend selection. Preserve these actual settings and their matched
full-validation accuracy rather than forcing a new baseline to fit a scalar.
Both sparse paths use MaskImplicitGemm, with precision-dependent channels and
tactics; necessary padding/conversion overhead remains inside deployment.

## Scope and coverage

Only the registered backbone modules change precision. VFE/encoder and detection head remain FP32. Record all weighted operations, including sparse and transposed convolutions, positional projections, transformer Q/K/V/output projections, FFNs and functional operations that do not call a child module's forward hook.

For each executed weighted operator record weight/input/output shape and dtype, selected backend/kernel, scaling recipe, accumulator precision, numerical acceptance and native-instruction evidence. Count operators by a documented convention; do not treat module counts as FLOP or latency coverage. Fused normalization and functional attention require explicit policy, rather than being inferred from a module's input dtype.

The historical registered PointPillars BF16/FP8/INT8 implementations contain FP16 transposed-convolution fallbacks. Retain them as disclosed mixed-precision implementations. Freezing these fallbacks as the study's native-with-fallback comparison requires review; do not describe them as homogeneous low-precision backbones.

The 2026-10-07 PointPillars BF16/FP8 candidates replace weighted deconvolution fallbacks with native floating GEMM and retain FP32 explicit deblock normalization. Each complete candidate executes nineteen requested-precision weighted kernels at the expected block/deblock boundaries. TensorRT foreign nodes conceal individual internal convolution identities; a block-level count and requested opcode types cannot stand in for the complete per-operator map required above. Those historical strict per-operator audits remain rejected. The new level-1 matched FP16/BF16/FP8 families resolve individual identities using exact Myelin operator NVTX names matched to SHA256-pinned inspectors inside fused runtime groups, or ordinary individual TensorRT layer names. The reader rejects missing, ambiguous and unknown names; it never assigns identities by launch order. A singleton nuScenes downsampling group can instead be bound only to a SHA256-pinned graph with exactly one static-weight convolution and no other weighted/control-flow nodes. Each new candidate has nineteen individually proved weighted operators on one frozen real training frame after ten warmups. Fresh FP16 baselines use the same builder level, GEMM geometry/padding and normalization. FP16 dense matrix accumulation and FP32 deconvolution matrix accumulation are recorded separately; BF16/FP8 use FP32 matrix accumulation. Historical frozen sources/evidence are preserved. Candidate registration, formal comparison-policy acceptance and shape/tactic review remain pending; full accuracy and stage equivalence do not override those gates.

The current CUDA 12.8 SM120 probes for both signed-INT4 PTX MMA forms (m8n8k32 and m16n8k64) execute widened physical S8/S8 IMMA instructions despite correct known-sign numerical outputs. These implementations cannot establish the native INT4 tier. This is a limitation of the two verified paths, not an assertion that every compiler/toolchain/hardware implementation lacks native INT4. Sameer approved removing the four native INT4 cells from active acceptance on 2026-10-07. Preserve their unsupported history; neither INT4 emulation nor another tier is authorized. Evidence is in experiments/phase_a_setup/2026-10-07-native-int4-probe/review.json. The subsequent target matrix compiled sixteen routes and executed ten on SM120: both legal PTX shapes across sm_120/sm_120a, O0/O2/O3 and portable compute_80 driver JIT all execute S8/S8. Static older-target controls are compiled evidence, not executions on other GPUs. The bounded matrix and concrete five-native-tier versus explicitly-emulated sixth-regime scope options are in experiments/phase_a_setup/2026-10-07-int4-target-matrix/. Option A (five native tiers) is explicitly approved and applied through a versioned 20-cell inventory and gate. The prepared decision and original six-tier inventory remain historical snapshots.

This revision applies the explicitly approved five-native-tier scope. Fallback expansions, emulation, new configurations and bypassing A5 are not authorized.

## Comparison and execution boundary

Compare each tier against an FP16 baseline using the same checkpoint, model topology, backend family/version, frame identities, settings and precision scope. If a backend changes, regenerate its matched baseline and final native accuracy. Record higher-precision normalization and nonweighted math consistently; declare any tier-specific exception before measurement.

The timed path includes all deployment-required casts, packing, scale calculation, dequantization, bias, layout changes, padding, launches and synchronization. Offline fixed-weight preparation is excluded only if done once outside inference for every compared tier and recorded. Reference calculations, evidence hooks and profiler overhead are excluded from performance windows, not deployment costs.

DSVT's upstream FP32 encoder averaged points per voxel with float atomics and varied slightly between native repeats; quantized tiers amplified that past the stability ceilings. Sameer approved (2026-10-31) a fixed-order per-voxel mean (src/pipeline/fixed_order_dsvt.py) for every DSVT tier, so production and timed inference run that encoder and identical inputs give bitwise identical detections. Before checking ablations, ten untouched native repeat controls must still retain detection membership and remain within the unchanged 0.005 box / 0.002 score stability ceilings, compared order-free (per-label minimum-cost pairing on box centres; labels and counts exact). Compare native and staged/ablated downstream execution on one identical recorded FP32 encoder output, while requiring exact prepared-point and voxel-coordinate agreement. Keep the strict 1e-6 absolute / 1e-5 relative prediction tolerance. This encoder override is diagnostic-only and is removed in a finally block before production timing. Report both native variation and the validation boundary.

Calibration uses exactly the frozen 100 training identities. Training-only diagnostics may use separately frozen controller-training frames. Held-out labels/AP may not choose checkpoints, scales, fallback policy, operators or training recipes. Full official validation is used for final dataset-native accuracy; a poor accuracy result does not invalidate an implementation or justify validation tuning.

## W6 implementation decisions (Sameer, 2026-10-31)

- Lowered families (PointPillars FP4, SECOND BF16/FP8/FP4, DSVT FP8/INT8/FP4 and their matched FP16) run on the operand-first glue (src/pipeline/fast_lowering.py): casts and per-tensor quantization run before im2col/sparse gathering, and the operand is written once into its padded buffer; FP4 activations are packed by the same kernels with a once-per-device device check. Outputs are bitwise identical to the W2 glue on every operator of every tier (frozen training frames), so calibration and reference checks carry over; proofs and full accuracy were re-run on it. Lowered FP16 remains slower than the production FP16 backends, mostly explicit im2col; this is disclosed with every lowered latency.
- Native DSVT FP16/BF16 cells run with explicit Q/K/V/output projections (src/pipeline/native_dsvt.py) so all 78 weighted operators have per-operator instruction proofs; their backbone LayerNorm/BatchNorm stay in the tier dtype as before (the lowered DSVT family keeps LayerNorm FP32). Accuracy was re-run.
- INT8 claims state the arithmetic unit per operator: PointPillars INT8 executes Tensor Core IMMA and SIMT IDP.4A (both S8/S8, INT32 accumulation); SECOND and DSVT INT8 execute IMMA only.
- Phase B plans each family's matched FP16 baseline as its own job (scripts/run_active_study.py --matched-baseline TIER) and pins the image per job (SECOND spconv FP16/INT8: bmq:sparse-int8, the same image plus the NVRTC preload; all others bmq:latest).

## Evidence and acceptance

Execution validation, full-validation accuracy, weighted native arithmetic, complete coverage and measurement readiness are separate statuses. Existing evidence is retained at its actual level: stage dtypes, typed module calls, engine operand formats, or captured executed instructions. Never promote one level to another.

Before a cell is measurement-ready, associate its full operator coverage, scaling/normalization/fallback policy, captured arithmetic/accumulator evidence, frozen artifacts and input identities, complete numerical checks, matching final accuracy, and production timing boundary. Before the full study runs, all 20 active cells and the Phase A review must pass. Unsupported cells cannot be skipped by changing a ready flag.

All F1/F2/T2/T5 outputs retain unsupported active cells and qualify claims. Their precision axis contains exactly FP16, BF16, FP8, INT8 and FP4; historical INT4 evidence remains outside that axis. E1/E2 tests requiring unavailable FP4 are untestable, not false. No new study figure is added for this prerequisite audit.

Primary sources: [NVIDIA quantized types](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html), [spconv 2.3.8 INT8 guide](https://github.com/traveller59/spconv/blob/v2.3.8/docs/INT8_GUIDE.md), [CUTLASS 3.9.2 SM120 NVFP4 example](https://github.com/NVIDIA/cutlass/blob/v3.9.2/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu). These are established backend techniques, not new quantization algorithms.
