# Strengthening plan: INT8 collapse, production gap, one coherent story (2026-11-21)

Scope: the three reviewer weaknesses Sameer kept (second device dropped). Order is fixed: **W3 and W4 produce
results, W2 writes the story last**, because the story depends on how W3/W4 come out. Every experiment follows the
project rules: one falsifiable sentence, literature check, claims committed to the STATUS Decisions Log before
measuring, Docker only, stop and ask before any run over 4 h, held-out labels never choose anything.

---

## W3 — Explain or fix the PointPillars INT8 collapse

**What we already know** (STATUS 2026-10-06/07, `experiments/phase_a_setup/2026-10-06-pp-int8-drift-review/`):
- Collapse: KITTI -32.05 AP, nuScenes -41.64 mAP vs matched FP16. SECOND/DSVT INT8 are fine.
- Training-only drift diagnosis: the three convolution blocks cause it, not the GEMM branches. Restoring the first
  block to FP32 cuts final feature error 67% (KITTI) / 25% (nuScenes); all blocks 97% / 73%.
- 2.75-6.75% of nonzero block inputs round to zero; clipping is ~0. That is the signature of a per-tensor scale set
  by a few large values on a mostly-empty pseudo-image (scattered pillars), so small activations vanish.
- Two training-only recipes (histogram MSE, output reconstruction) failed their pre-declared criteria.
- The precision contract says poor accuracy is "reported, not tuned". **Changing the INT8 recipe needs Sameer's
  approval** (same rule as the 2026-10-07 recipe trials: training-only selection, held-out AP measured once).

**W3a — Explain (always done, cheap).** Claim: "Keeping only the first convolution block in FP16 recovers most of
the INT8 AP loss on PointPillars/KITTI (>= 50% of the -32.05 points)." One full-validation run per dataset of the
existing FP32-first-block debug control (relabelled as a diagnostic, never as a study tier), plus the zero-rounding
rate per block on the calibration frames. ~2 GPU-h. Outcome either way gives the paper one concrete sentence:
"the collapse is first-block activation quantization of a sparse pseudo-image", backed by AP, not only feature error.

**W3b — Fix (only if Sameer approves the recipe change).** Literature check done 2026-11-21 (arXiv 2401.15865,
read verbatim through §4.4): LiDAR-PTQ's "sparsity-based calibration" is a per-tensor **max-min** calibrator plus an
MSE grid search over [αs0, βs0]; it does **not** mask empty locations. On CenterPoint-Pillar/Waymo, entropy loses
38.67 mAPH, max-min 7.41, +grid search 1.93, +TGPL and adaptive rounding 0.20. PointPillars is not evaluated.
Our 2026-10-05/07 trials already ran max-min/absmax and histogram-MSE ranges on PointPillars and both failed, so
the cheap half of LiDAR-PTQ is effectively tested here. What remains is its expensive half (TGPL: pseudo-label loss
fine-tuning activation scales; AdaRound-style rounding), ~3-5 days. Decision after W3a: if one block explains the
collapse, a block-local recipe (that block only) is tried first; the full LiDAR-PTQ pipeline only with Sameer's go.
Claim (unchanged bar): "the recipe brings PointPillars INT8 within 3 AP (KITTI) / 5 mAP (nuScenes) of matched FP16." Selection rule fixed in advance:
the recipe must first cut training feature drift below 0.2 (KITTI) on the 32 diagnostic frames; only then is held-out
AP measured, once. ~1-2 days engineering (TRT calibration cache writer), ~2 GPU-h accuracy.
- **If it passes:** INT8 kernels and latency are unchanged (same engine shapes), but detection counts change, so
  NMS latency changes. Re-run only the PP KITTI and PP nuScenes INT8 Phase B cells (2 x 8 shards, ~6-8 GPU-h, ask
  first) and the controller INT8 traces if INT8 rows stay in T3 (~3 GPU-h). The F2 nuScenes INT8 outlier disappears
  or shrinks; the text explaining it changes.
- **If it fails:** report W3a's explanation plus "a published sparsity-aware recipe did not recover it", which is
  itself a stronger statement than the current one.

**Kill criterion:** W3 is time-boxed to 3 days; no third recipe is tried.

---

## W4 — Close (or bound) the gap to production FP16

**What we already know:** fused FP4 frames trail production FP16 by 0.81 (PP KITTI), 1.03 (SECOND), 3.15 (PP
nuScenes) and 7.26 ms (DSVT). Two different costs are mixed in that gap:
1. **Lowering overhead common to FP4 and FP16\*** (explicit im2col, copies, our GEMM framework). For DSVT this is
   large: fused FP16\* frame 36.1 ms vs production PyTorch FP16 22.4 ms.
2. **FP4-only data preparation**: 1.02 / 2.20 / 1.22 / 6.19 ms per backbone pass, above the FP4 GEMM time on 3 of 4.

TensorRT has no native FP4 convolution in our path (Phase A), so "FP4 inside TensorRT" is not available for
PointPillars; SECOND's production path is spconv. **DSVT's production path is plain PyTorch**, which is where FP4
can be put into the production code without rewriting the framework.

**W4a — Diagnose the gap (gate for everything below).** Kernel-profile production FP16 vs fused FP16\* vs fused FP4
on 10 sweep frames per config (nsys, same buckets as `2026-11-20-fused-e2e-f3/prof.py`). Output: per config, how many
ms are lowering overhead and how many are FP4 data prep. ~1-2 GPU-h. No claim; descriptive only.
**Gate:** proceed with W4b only where FP4 data prep is >= 30% of the remaining production gap; with W4c only if
DSVT's GEMM time in production FP16 is large enough that a 2x faster GEMM could cover the gap (predicted from W4a).

**W4b — FP4-resident chain (removes most FP4 data prep).** Idea: the GEMM epilogue writes NVFP4 directly, and the
next layer's im2col copies packed 16-value blocks (8 bytes + 1 scale) instead of re-reading and re-quantizing
values. Requirement found in `fast_lowering.py`: K is ordered (channel, kh, kw), so today a 16-value block mixes
channels and kernel positions. The chain needs K reordered to (kh, kw, channel) with channels padded to 16, so that
each block is 16 channels of one pixel. **This changes the quantization blocks**, so detections are no longer
bitwise identical to the current FP4: accuracy must be re-measured on full validation (4 configs, ~4-6 GPU-h).
Literature: producer-side NVFP4 output is CUTLASS 79b/epilogue scaling (already used in §5.5); channel-wise blocks
are standard NVFP4 practice. Narrow, established. Claims:
- W4b-1: FP4 data prep per backbone pass falls >= 50% in every config (kernel profile, 50 frames).
- W4b-2: full-validation FP4 accuracy within 0.5 points of the current FP4 on every config (else W4b is reported
  but not adopted).
- W4b-3: fused-chain FP4 backbone beats the F3 FP4 backbone (paired 95% CI below 0) in every config.
~4-6 days engineering (reordered weights, packed im2col/sparse-gather kernels for blocks, epilogue that emits NVFP4
+ scales in the gather's layout), ~10 GPU-h measurement; Phase B rerun optional (~14 GPU-h, ask first).

**W4c — FP4 on the production DSVT path (the headline experiment).** Replace only the dense linear GEMMs of the
production PyTorch DSVT model with the F3 FP4 kernels (inputs quantized by the dense-row F3 packer, bias/activation in
the fused epilogue); everything else stays production. Literature: NVFP4 linear layers in production inference
exist for LLMs (TensorRT-LLM/ModelOpt, QuTLASS); applying them to a sparse voxel transformer's production path is
the narrow extension. Claims:
- W4c-1: DSVT production-FP4 frame is faster than production FP16 (paired 95% CI below 0, 200 sweep frames).
- W4c-2: full-validation accuracy within 2.0 AP of production FP16 (current lowered FP4 loses 1.58).
~2-3 days engineering, ~4 GPU-h. **If W4c-1 holds**, the paper gets its strongest result: FP4 beats a production
FP16 engine on a real LiDAR detector. **If it fails**, W4a's breakdown states exactly what is left (which kernels,
how many ms), which turns "production is still faster" from an admission into a measured bound.

**PointPillars and SECOND production paths** stay out of W4 (TensorRT plugin or spconv integration is weeks of work).
The paper states this with W4a's numbers.

**Kill criteria:** W4b is time-boxed to 6 working days; if the packed-block im2col is not bitwise-correct against a
Python reference by day 4, stop and report W4a + W4c only. W4c is time-boxed to 3 days.

---

## W2 — One coherent story (after W3/W4)

**Thesis (proposed, decide after W4):** "On Blackwell, whether FP4 speeds up a LiDAR detector is decided by the code
around its kernels and by the baseline it is compared with, not by the number format: unfused FP4 slows every
pipeline, fair fused FP4 speeds the backbone 1.09-1.22x without moving the bottleneck, and [W4c outcome]."
Title candidates are written once W4c is known (one if FP4 beats production DSVT, one if not).

Steps:
1. **Restructure** around that thesis: characterization (H1-H4) → why unfused loses (width break-even, kept intact)
   → fair fused comparison (§5.6 promoted to a full section) → production gap (W4a/W4c) → downstream control
   (condensed) → energy.
2. **One code version per figure.** Re-render F1 and F2 and T2 with the fused FP4/FP16\* cells beside the original
   ones (extra bars/rows in existing items, as the 2026-11-05 matched-baseline rendering did, so FIGURES.md gets a
   dated note but no new item). Needs a FIGURES.md revision note approved by Sameer.
3. **Condense §6.** Keep what AGENTS.md commits (rule, binned and kernel TQL, the 7-point robustness checklist: T3,
   T4, F4). Cut prose that repeats the tables; lead with the two findings that matter: headroom < 1% everywhere, and
   per-dataset threshold calibration is worth up to 18.5 mAP. Target: §6 shrinks by ~40%.
4. **Fold W3** into §4 (one paragraph + the control result) and **W4** into the fused section.
5. **Abstract and introduction** rewritten last, 5-sentence abstract around the thesis; contributions re-listed.
6. **Checks before handing back:** every number traced in `report/CLAIMS.md`; 10-page body; no em dashes or
   semicolons (author style); PDF rendered and read page by page; a simulated reviewer pass on the result.

~3-4 days writing. Paper edits wait for Sameer's review of the W3/W4 results (same rule as this round).

---

## Schedule and budget

| Step | Engineering | GPU-h | Needs approval |
|---|---|---|---|
| W3a explain | 0.5 day | ~2 | no |
| W4a diagnose | 0.5 day | ~2 | no |
| W3b fix | 1-2 days | ~2 (+6-8 Phase B, +3 traces if it passes) | **recipe change; Phase B rerun > 4 h** |
| W4c production DSVT FP4 | 2-3 days | ~4 | no (each run < 4 h) |
| W4b FP4-resident chain | 4-6 days | ~10 (+14 optional Phase B) | **optional rerun > 4 h** |
| W2 rewrite | 3-4 days | 0 | **FIGURES.md note; final paper review** |

Total ~12-16 working days, ~20-45 GPU-hours depending on which branches pass.
Recommended order: W3a + W4a together (cheap, both gates) → review with Sameer → W4c → W3b → W4b → W2.

## Risks

- W4c may lose because DSVT's non-GEMM production kernels dominate; W4a predicts this before any engineering.
- W3b may fix KITTI but not nuScenes (nuScenes drift is spread across blocks: first block only 25%).
- W4b changes FP4 numerics; if accuracy drops, it is reported as a latency/accuracy trade-off, not adopted silently.
- Every W2 framing must survive the outcome where both W3b and W4c fail; the thesis above does.
