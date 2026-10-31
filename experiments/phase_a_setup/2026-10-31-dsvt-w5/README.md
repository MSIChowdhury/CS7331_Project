# W5 — DSVT FP8 / INT8 / FP4 lowered family on the fixed-order encoder (2026-10-31)

Plan: `../2026-10-29-remaining-prerequisites/PLAN.md` (W5). Decision D1: per-family matched FP16 baseline.
Sameer approved option 1 on 2026-10-31 ("Yes go ahead"): make the DSVT encoder deterministic for every DSVT tier.

## Fixed-order encoder (all DSVT tiers)

Upstream `DynamicVoxelVFE` averages points per voxel with `torch_scatter.scatter_mean`, whose float
atomics sum in a different order each run (~1e-5 feature change). Quantized tiers amplified this past
the fixed stability limits (5 mm / 0.002); see `../2026-10-30-dsvt-lowered-family/` (blocked setup,
`dsvt-tier-jitter.txt`, `dsvt-determinism.txt`). `src/pipeline/fixed_order_dsvt.py` computes the same
mean with a fixed summation order (stable sort by voxel, `torch.segment_reduce`); `scatter_max` stays
upstream. Pinned modules stay unchanged: the swap is installed at run time by
`scripts/run_fixed_order_dsvt.py` / `scripts/prepare_lowered_dsvt.py`, every DSVT record made on it carries
`dsvt_encoder_mean`, and the top-level dispatcher (`fixed_order_dsvt.study_harness_from_spec`, bound by
`run_active_study.py` and `check_active_dispatch.py`) refuses unstamped DSVT evidence.
Cost (diagnostic): VFE median 0.98 → 1.12 ms, applied to every DSVT tier. No limit or tolerance changed.

## Lowered family

78 weighted operators per tier (64 3D attention / FFN / position-embedding projections + 14 dense 2D);
VFE/head FP32; LayerNorm FP32; attention core FP16 SDPA in every tier; inference BatchNorm folded into
lowered 2D block convolutions. Activation scales from the 100 frozen training identities only.

| Evidence | Path |
|---|---|
| Setup (calibration, per-operator reference, stage checks) | `../2026-10-31-dsvt-lowered-family/setup.json` |
| Instruction proofs | `../2026-10-31-dsvt-lowered-instructions/kitti-{fp16,fp8,int8,fp4}/proof.json` |
| Full-validation accuracy (lowered) | `../2026-10-31-dsvt-lowered-accuracy/` |
| LayerNorm drift (frozen training frames) | `../2026-10-31-dsvt-layernorm-drift/drift.json` |
| Native FP16 / BF16 re-run on the fixed encoder | `../2026-10-31-dsvt-native-{fp16,bf16}-fixed-order/` |
| Review gate | `../2026-10-31-dsvt-lowered-family-review/review.json` |
| Registration FP8/INT8/FP4 (20/20) | `../2026-10-31-dsvt-lowered-registration/inventory.json` |
| Native FP16/BF16 moved to fixed-order evidence (current active inventory) | `../2026-10-31-dsvt-fixed-order-registration/inventory.json` |
| Dispatch smoke (20 cells × 2 frames) | `../2026-10-31-dispatch-smoke/run.json` |

| Check | Result |
|---|---|
| Coverage | 78/78 per tier, no weighted fallbacks |
| Per-operator reference (3 frozen frames; limit 3e-3) | 1.5e-4 / 6.2e-5 / 4.7e-7 / 6.9e-5 (FP16/FP8/INT8/FP4) |
| Same, vs FP32-output reference (disclosed) | 3.6e-4 / 2.9e-3 / 4.7e-7 / 3.0e-3 |
| Stage checks (2 frames/tier, unchanged limits) | pass; native repeat change 0 boxes / 0 scores in every tier |
| Executed opcode, 78/78 operators | `HMMA.16816.F32` / `QMMA.16832.F32.E4M3.E4M3` / `IMMA.16832.S8.S8.SAT` / `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` |

KITTI moderate strict 3D AP_R11 (%), all 3,769 validation frames:

| Tier | Car | Pedestrian | Cyclist |
|---|---:|---:|---:|
| FP16 (matched, lowered) | 77.2565 | 57.6833 | 67.7262 |
| FP8 | 76.7526 (−0.50) | 57.1920 (−0.49) | 67.6738 (−0.05) |
| INT8 | 71.4488 (−5.81) | 55.6683 (−2.02) | 66.3127 (−1.41) |
| FP4 | 75.6743 (−1.58) | 56.8233 (−0.86) | 68.3085 (+0.58) |
| Native FP16, fixed encoder | 77.2202 | 57.6585 | 67.7010 |
| Native BF16, fixed encoder | 77.2666 | 57.6486 | 67.9263 |
| (old native FP16 / BF16, upstream encoder) | 77.2162 / 77.2547 | 57.6553 / 57.6473 | 67.8284 / 67.8622 |

INT8 (per-tensor activation scale) loses more than FP4 (16-element block scales). Reported, not tuned.
ResultRows: `results/csvs/phase_a_dsvt_lowered_family_accuracy.csv` (72 rows),
`results/csvs/phase_a_dsvt_native_fixed_order_accuracy.csv` (36 rows).

## LayerNorm (open issue resolved by measurement)

All 28 3D-backbone LayerNorms run FP32 (input, weight, output) in every tier. Relative L2 vs the
unlowered FP32 model on 10 frozen training frames (same fixed-order encoder):

| Tier | LayerNorm input, median / max | LayerNorm output, median / max | 3D backbone output, max |
|---|---:|---:|---:|
| FP16 | 4.4e-4 / 1.3e-3 | 4.0e-4 / 8.0e-4 | 7.2e-4 |
| FP8 | 0.039 / 0.101 | 0.036 / 0.064 | 0.035 |
| INT8 | 0.021 / 0.047 | 0.019 / 0.032 | 0.022 |
| FP4 | 0.136 / 0.326 | 0.123 / 0.209 | 0.119 |

No threshold applied; LayerNorm output drift stays below its input drift in every tier.

## Disclosures

- INT8 GEMMs execute the saturating `IMMA.16832.S8.S8.SAT` (S8 operands, INT32 accumulator that
  saturates). The pinned summarizer's INT8 pattern did not admit `.SAT`;
  `scripts/summarize_lowered_dsvt_instructions.py` adds only that suffix over the unchanged worker.
- PLAN.md named TensorRT FP8/INT8 engines for the dense 2D convolutions; as in W4, the 14 dense
  operators use the same lowered GEMMs as the 3D operators (one family, identical geometry).
- DSVT has two FP16 baselines: native PyTorch (FP16/BF16 cells) and lowered (FP8/INT8/FP4 matched
  baseline, D1). Lowered FP16 is within 0.04 pp of native FP16.
- The native FP16/BF16 cells keep their backend; only their evidence moved to the fixed encoder.
  Old records are kept and listed under `superseded` in the inventory.
- The backbone's duplicate-index set-to-voxel `scatter_` was repeatable in every check; the stage
  checks would still catch it if it ever varied.
- Latency not benchmarked; A5 not started.

## Commands (Docker; Nsight needs `--cap-add SYS_ADMIN --security-opt seccomp=unconfined`)

    python -m scripts.prepare_lowered_dsvt --output ../2026-10-31-dsvt-lowered-family
    ncu --profile-from-start off --nvtx --nvtx-include 'regex:bmq_lowered_.*/' --section InstructionStats \
      --target-processes all -o ROOT/cache/native_TIER \
      python -m scripts.run_fixed_order_dsvt scripts.capture_lowered_family --setup SETUP --precision TIER --output ROOT/capture
    python -m scripts.summarize_lowered_dsvt_instructions --root ROOT --setup SETUP
    python -m scripts.measure_dsvt_layernorm_drift --setup SETUP --output ../2026-10-31-dsvt-layernorm-drift
    python -m scripts.run_fixed_order_dsvt --stamp accuracy.json scripts.evaluate_native_kitti --backbone-precision {fp16,bf16} --output ...
    python -m scripts.run_fixed_order_dsvt --stamp accuracy.json scripts.evaluate_lowered_kitti --setup SETUP --output ../2026-10-31-dsvt-lowered-accuracy
    python -m scripts.review_lowered_kitti --configuration dsvt_kitti ... --tests full-tests.txt --output ../2026-10-31-dsvt-lowered-family-review/review.json
    python -m scripts.run_fixed_order_dsvt scripts.register_lowered_kitti --configuration dsvt_kitti \
      --inventory ../2026-10-30-second-registration/inventory.json ... --output ../2026-10-31-dsvt-lowered-registration
    python -m scripts.register_fixed_order_dsvt --inventory ../2026-10-31-dsvt-lowered-registration/inventory.json \
      --fp16-accuracy ... --bf16-accuracy ... --output ../2026-10-31-dsvt-fixed-order-registration
    LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so python -m scripts.check_active_dispatch \
      --inventory ../2026-10-31-dsvt-fixed-order-registration/inventory.json --output ../2026-10-31-dispatch-smoke   # bmq:sparse-int8

Regressions (bmq:sparse-int8): `full-tests.txt` 359 passed before registration (review input);
`full-tests-registration.txt` 364 passed, 26 warnings after. `smoke.log`: dispatch smoke console output.
