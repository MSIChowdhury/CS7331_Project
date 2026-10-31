# W3 — PointPillars FP4 lowered family (2026-10-30)

Plan: `../2026-10-29-remaining-prerequisites/PLAN.md` (W3). Decision D1: per-family matched FP16 baseline.

Each dataset has one lowered family {FP16, FP4} built by `src/pipeline/lowered_family.py` on
the shared W2 lowering (`src/pipeline/matrix_lowering.py`, CUTLASS 79a two-level NVFP4).
All 19 weighted backbone operators (16 block convolutions + 3 deblocks; nuScenes: 17 + 2) are
lowered in both tiers with identical GEMM geometry. VFE/head/NMS FP32; inference BatchNorm folded
into block convolutions; deblock BatchNorm FP32. FP4 activation global scales are the absmax over
the 100 frozen training identities with the FP32 upstream path; no held-out frame chose anything.

| Evidence | KITTI | nuScenes |
|---|---|---|
| Setup (calibration, per-operator reference, stage checks) | `../2026-10-30-pp-kitti-lowered-family/setup.json` | `../2026-10-30-pp-nuscenes-lowered-family/setup.json` |
| Instruction proofs (fp16, fp4) | `../2026-10-30-pp-kitti-lowered-instructions/` | `../2026-10-30-pp-nuscenes-lowered-instructions/` |
| Full-validation accuracy | `../2026-10-30-pp-kitti-lowered-accuracy/` | `../2026-10-30-pp-nuscenes-lowered-accuracy/` |

## Results

| Check | Result |
|---|---|
| Lowered coverage | 19/19 operators per tier, unique names, no weighted fallbacks |
| Per-operator reference (3 frozen frames) | max rel. L2 7.3e-5 (KITTI FP16), 4.6e-5 (FP4); threshold 3e-3 |
| Same, vs FP32-output reference (disclosed) | FP16 ≤4.4e-4; FP4 ≤3.2e-3 (BF16 GEMM output rounding) |
| Stage checks (2 frozen training frames/tier) | forward, all ablations, isolated NMS equivalent; hooks removed |
| Executed native arithmetic (Nsight, 1 frame after 10 warmups) | FP16 `HMMA.16816.F32`, FP4 `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`; 19/19 both datasets |

| Tier | KITTI Car / Ped / Cyc moderate strict 3D AP_R11 (%) | nuScenes mAP (%) | nuScenes NDS (%) |
|---|---:|---:|---:|
| FP16 (matched) | 77.2286 / 52.2796 / 62.7272 | 44.6985 | 58.2813 |
| FP4 | 76.3793 / 49.6254 / 61.9530 | 39.2416 | 54.7531 |
| Δ FP4 − FP16 | −0.85 / −2.65 / −0.77 pp | −5.46 pp | −3.53 pp |

Full splits: 3,769 KITTI and 6,019 nuScenes frames, native protocols. ResultRows:
`results/csvs/phase_a_pointpillars_lowered_family_accuracy.csv` (40 rows). Reported, not tuned.

Disclosures:
- Reference-check correction: the first KITTI build stopped at `blocks.0.7` (FP4) because the
  reference kept an FP32 output while the 79a GEMM writes BF16. The threshold was unchanged; the
  reference now rounds to the declared GEMM output dtype (FP16 for torch.mm FP16, BF16 for NVFP4).
  The unmodeled error is recorded beside it. The failed attempt was deleted and rebuilt.
- Lowered FP16 backbone output differs from FP32 by 3.1% rel. L2 on a training frame
  (per-operator ~3e-4, accumulated); its accuracy matches the TRT FP16 family within 0.04 pp.
- Cross-family: this FP16 baseline is a different backend family from the TRT FP16/BF16/FP8
  and GEMM INT8 families; the five-point curve spans families (D1).
- Not yet registered in the active dispatcher/inventory; measurement contracts are W6.
- Latency not benchmarked. Shape/tactic generalization beyond the captured frame not established.

## Commands (Docker, `bmq:latest`)

    python -m scripts.prepare_lowered_pointpillars --dataset {kitti,nuscenes} --output ../2026-10-30-pp-DS-lowered-family
    ncu --profile-from-start off --nvtx --nvtx-include 'regex:bmq_lowered_.*/' --section InstructionStats \
      --target-processes all -o ROOT/cache/native_TIER \
      python -m scripts.capture_lowered_family --setup SETUP --precision TIER --output ROOT/capture
    python -m scripts.summarize_lowered_instructions --root ROOT --setup SETUP
    python -m scripts.evaluate_lowered_pointpillars --setup SETUP --output ../2026-10-30-pp-DS-lowered-accuracy
    LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so python -m pytest -q tests   # bmq:sparse-int8: 311 passed, 26 warnings

Nsight requires `--cap-add SYS_ADMIN --security-opt seccomp=unconfined`.
