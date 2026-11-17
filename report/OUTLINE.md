# Report Outline (W2)

Follows `report/WRITING_PLAN.md`. Two-column ACM sigconf, at most 10 pages plus references. Headings are descriptive
Title Case. Each section opens with one "In this section, we..." sentence and, where a next section follows, closes
with one hand-off sentence. Float IDs match `FIGURES.md`; in the text they are "Figure N" / "Table N".

## Page budget

| Section | Text | Floats | Pages |
|---|---|---|---|
| Abstract + 1 Introduction | ~650 words | none | 1.0 |
| 2 Background and Related Work | ~750 words | T6 (column) | 1.25 |
| 3 Methodology | ~900 words | T1 (column) | 1.5 |
| 4 Bottleneck Behaviour Across Precision Tiers | ~700 words | F1 (full), F2 (column), T2 (full) | 2.0 |
| 5 Why FP4 Is Slower Than FP16 | ~800 words | T5 (full), F7 (column) | 1.75 |
| 6 Downstream Control and Its Limits | ~650 words | T3 (full), T4 (column), F4 (full) | 1.75 |
| 7 Energy Cost of FP4 | ~200 words | none (prose, per FIGURES.md) | 0.25 |
| 8 Conclusion (with Limitations and Future Work) | ~400 words | none | 0.5 |
| Total | ~5,050 words | 4 figures, 6 tables | ~10.0 |

Risk: 5 full-width floats. If over 10 pages, first shrink F4 to one panel height, then move T4 rows into prose.

## Sections

### Abstract
One paragraph, 10-12 sentences, no citations. Problem (quantization expected to speed up LiDAR pipelines and move the
bottleneck) -> "As such, we..." characterization on RTX 5080, 4 configurations x 5 native tiers -> no backbone speedup
above 1.31x, FP4 18-37% slower, dominant stage unchanged -> cause: activation packing; break-even N 436-859 vs LiDAR
N 16-256, predicted on 36 held-out shapes -> energy 1.25-1.50x -> control: latency headroom at most 0.09 ms, threshold
is an accuracy lever.

### 1 Introduction
1. Stake: 10 Hz LiDAR, about 100 ms per frame, stages listed; quantization as the usual lever; Blackwell NVFP4.
2. Expectation and gap: Amdahl bound; the common expectation that the bottleneck migrates; "However, after going
   through the existing literature, we observed..." 4-bit LiDAR work reports accuracy, not measured acceleration
   (Point4bit), and FP4 speedups are measured on LLM-width layers.
3. Research questions, numbered (3 items, ending in "?" is off-voice, so phrase as "Whether..." / "Why..." /
   "How much..." statements after "This study asks the following questions:").
4. Contributions, numbered, flat claims with numbers; item 2 carries the narrowed novelty statement.
5. Hand-off.

### 2 Background and Related Work
- 2.1 LiDAR 3D Detection Pipelines: stages (preprocess, encode, backbone, head+NMS); PointPillars, SECOND, DSVT in a
  shared skeleton (same sentence frame per detector, C-3).
- 2.2 NVFP4 and Activation Packing: definition -> mechanism step by step (E2M1 values, E4M3 scale per 16 elements,
  FP32 tensor scale; activations packed before each GEMM, weights once) -> the width trade-off as the one
  too-narrow/too-wide pair -> "Therefore..." closer.
- 2.3 Performance Models: Amdahl's law and the roofline bound, each with its equation, lead-in and symbol gloss.
- 2.4 Related Work: four groups in one skeleton ("[Name] et al. [n] designed and developed..."): quantization for 3D
  detection (LiDAR-PTQ, Point4bit, Fuengfusin et al.); FP4 systems (NVIDIA, MR-GPTQ/QuTLASS, Fishman et al.);
  mixed-precision search (HAQ, HAWQ-V3); adaptive LiDAR pipelines (Anytime-Lidar, VALO). Synthesis: "Table 6 compares
  ... From Table 6, it can be seen that... None of the works discussed has..."

### 3 Methodology
- 3.1 Experimental Platform: bold-term list (GPU, CPU, software versions, pinned commits).
- 3.2 Configurations and Precision Tiers: 4 configurations; 5 native tiers; matched FP16* (D1) and the production
  FP16 rule; Table 1 shows the FP16 baselines reproduce published accuracy.
- 3.3 Measurement Procedure: numbered steps (warmup, repeats, pinning, CUDA events, stage ablation, residuals, energy
  windows with idle subtraction).
- 3.4 Profiling: Nsight Compute rule for latency/memory/compute bound; perf stat for CPU stages.
- 3.5 Pre-Declared Observations: E1-E4 as a numbered list with thresholds, fixed before the sweep.

### 4 Bottleneck Behaviour Across Precision Tiers
- "Figure 1 shows..." stage shares; "Figure 2 shows..." Amdahl predicted vs measured.
- Observations, numbered (P6): E1 not confirmed (within 1.02%); E2 not confirmed (dominant stage unchanged); E3 not
  supported; E4 consistent across the three contrasts; each followed by a "This shows..." interpretation.
- Table 2 summary; accuracy paragraph; INT8 collapse with "most likely due to" only if the cause is in an artifact,
  otherwise state it as observed.

### 5 Why FP4 Is Slower Than FP16
- Table 5 counters: kernel counts, bound classes.
- Iteration chain 1 (latency-bound expectation -> Nsight shows FP4 GEMMs 2.7-3.4x faster -> packer takes 30-37% ->
  led us to a per-shape microbenchmark).
- Iteration chain 2 (M hypothesis falsified -> N; pre-declared model; 36 held-out shapes; three pass criteria as a
  numbered list).
- "Figure 7 shows..." where LiDAR layers sit; pipeline link (62-97% explained); remainder "most likely due to" FP32
  operand construction (stated as unmeasured).

### 6 Downstream Control and Its Limits
- Knobs and policies as a numbered list; trace-driven evaluation, held-out roles.
- Iteration chain 3 (rule moved NMS to GPU -> calibration showed CPU faster -> corrected; never moves).
- "Table 3 lists..." results: latency headroom at most 0.09 ms, not recovered by either learner; learners slower but
  1.1-4.3 points more accurate; OpenPCDet default 0.28-0.39 ms slower and 3.0-4.2 points more accurate.
- Iteration chain 4 compressed into the diagnosis (overhead + resolution).
- "Table 4 and Figure 4 show..." robustness; transfer test not run, stated.
- Interpretation: the threshold is an accuracy decision, not a latency one; the objective missed it.

### 7 Energy Cost of FP4
- FP4 vs FP16*: GPU+CPU 1.25-1.50x per frame, latency 1.09-1.24x, GPU power rises; vs production 1.53-3.97x.
  Method sentence (NVML + package RAPL, idle-subtracted, 200 frames, bootstrap CIs).

### 8 Conclusion
- Recap in present/past with headline numbers; implication for practitioners.
- 8.1 Limitations and Future Work: "However, ... leaves room for future improvement. For instance:" numbered items,
  each with cause and remedy: unfused packer (fused quantizer); one GPU (other Blackwell parts); latency-only
  controller objective (accuracy-aware reward); replay and cross-configuration transfer not run; DSVT LayerNorm
  precision handling not separated; break-even formulated after the first sweep (confirmed on held-out shapes).
- Closing paragraph: when FP4 would pay off for LiDAR (layers at or above the break-even, or a fused quantizer).

## Open question

The current draft has an end-to-end speedup table (`tab:e2e`) that is not in `FIGURES.md`. Options: drop it and give
its numbers in prose (F2 and T2 already carry them), or add it to the catalog.
