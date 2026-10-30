# Plan — remaining Phase A prerequisites (2026-10-29)

Goal: take the active five-native-tier scope from 12/20 registered execution
cells and 0/20 reviewed measurement contracts to a complete A5 review package.
A5 acceptance itself is Sameer's decision; this plan stops there. No Phase B
measurement, profiling, replay or Observation E1–E4 work is in scope.

No new configuration, tier, technique or evaluation axis is added. Every
workstream below closes an already-committed cell or gate.

## Ground rules carried forward

- All work runs in Docker (`bmq:latest`); never on the host.
- Calibration uses only the frozen 100 training identities; held-out labels
  never choose scales, operators, fallbacks or recipes (PRECISION_CONTRACT.md).
- A poor accuracy result is reported, not tuned away or treated as a failure.
- Frozen historical sources/evidence are never edited; new evidence goes in
  new dated directories.
- Each tier is compared against an FP16 baseline from the same backend family.
- Packing, padding, scaling and casts stay inside the production call boundary.
- Stop and ask: native FP4 impossible for a backbone, any job projected
  over 4 hours, unexpected contract-audit failures, and A5 itself.

## Workstreams (in execution order)

### W1 — Register the matched PointPillars families (8 cells)
- Add a `verified_pointpillars_family` verifier beside
  `verified_second_family` in `src/pipeline/study_backends.py` and route
  `study_harness_from_spec` through it for both PointPillars configs.
- Register the 2026-10-07 level-1 matched FP16/BF16/FP8 families and the
  matched native INT8 family (no weighted FP16 fallbacks) per dataset.
- Historical fallback paths stay on disk but leave the active inventory.
- Done when: the active inventory shows 8 PointPillars cells pointing at
  registered families with all weighted operators native, the
  "historical fallbacks" blocker is gone, and regressions pass.

### W2 — Shared native FP4 primitives (needed by all four FP4 cells)
- Dense: im2col (NHWC) + the pinned CUTLASS SM120 NVFP4 GEMM
  (`src/pipeline/native_fp4.py`), padding K to 32 and N to 8.
- Sparse: gather–GEMM–scatter using spconv's own indice pairs, with the
  NVFP4 GEMM per kernel offset.
- Setup-only checks: restored-operand FP32 reference agreement and an
  Nsight capture of executed E2M1 OMMA instructions per operator.
- If any backbone operator cannot be lowered to native FP4: stop and ask.

### W3 — PointPillars FP4 (KITTI, nuScenes)
- Replace the TensorRT block convolutions (plus the nuScenes downsampling
  convolution) with W2's dense FP4 path; deconvolutions already have
  native FP4 GEMM.
- Matched FP16 baseline per decision D1.
- Evidence: per-operator instruction map, stage/NMS equivalence,
  full-validation accuracy (3,769 KITTI / 6,019 nuScenes frames).

### W4 — SECOND BF16, FP8, FP4
- Installed spconv has no BF16/FP8 dtype; use W2's gather–GEMM–scatter
  with `torch.mm` (BF16), `torch._scaled_mm` (FP8 E4M3, frozen per-tensor
  scales, FP32 accumulate) and NVFP4 (FP4).
- Dense blocks: TensorRT BF16/FP8 engines as for PointPillars; FP4 via W2.
  Deblocks: existing `NativeFloatDeconv`.
- Matched FP16 baseline per D1.
- Evidence: as W3, 26 weighted operators per tier.

### W5 — DSVT FP8, INT8, FP4
- Replace every weighted projection (QKV in-projection, attention output,
  FFN linears) with explicit native GEMMs: `torch._scaled_mm` (FP8),
  `torch._int_mm` (INT8, INT32 accumulate, per-channel weight and
  per-tensor activation scales) and NVFP4. `nn.MultiheadAttention`'s fused
  path is unpacked into explicit projections; attention-score matmuls are
  unweighted and are disclosed, not counted.
- LayerNorm stays FP32 in all tiers. Record this as the resolution of the
  open "DSVT LayerNorm" issue with measured feature drift on frozen
  training diagnostics, not as an assumption.
- Dense 2D backbone convolutions: TensorRT FP8/INT8 engines; FP4 via W2.
- Matched FP16 baseline per D1.
- Evidence: per-operator instruction map, stage checks, full KITTI validation.

### W6 — Measurement contracts for all 20 cells
- For each cell: coverage, native arithmetic, accumulator map,
  normalization, fallback policy, accuracy, production boundary,
  comparison and shape/tactic policies.
- Regenerate the active inventory and run
  `scripts.audit_active_precision_contract` to a 20/20 audit.
- Save accuracy `ResultRow`s to `results/csvs/`, update T1 if its
  baselines change, update STATUS.md, commit per AGENTS.md.

### W7 — A5 review package (stop here)
- One README with the 20-cell table, accuracy deltas versus matched FP16,
  disclosed exceptions and exact commands. Ask Sameer for A5.

## Housekeeping
- `experiments/phase_a_setup/2026-10-03-dsvt/` is the superseded pre-review
  DSVT audit (`2026-10-03-dsvt-reviewed/` is the one referenced); leave it
  untracked unless Sameer wants it kept.
- `project_description.pdf`: course document; ask before committing.
- `experiments/phase_a_setup/` is root-owned (container writes); new
  directories are created through Docker.

## Decision D1 — matched baselines across backend families

FP4 everywhere and SECOND BF16/FP8 need a different backend family
(GEMM lowering) from the existing TensorRT/spconv paths. The contract
requires each tier to be compared to an FP16 baseline from the same family.
- (A) Per-family matched FP16 baselines: existing paths stay; each new
  family adds its own matched FP16 run.
- (B) One uniform GEMM-lowering family per config for all five tiers.

Decided 2026-10-29: Sameer chose (A), per-family matched FP16 baselines.
The 5-point curve spanning families is disclosed alongside every result.

## Compute

About 12 full-validation accuracy runs (8 new cells plus matched FP16
baselines), each historically under 4 hours, inside the 70-hour study
reservation. Anything projected above 4 hours stops for approval.
