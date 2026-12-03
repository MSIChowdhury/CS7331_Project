# IISWC submission plan (2026-12-03)

Target: IEEE International Symposium on Workload Characterization (IISWC), the 2027 edition. Sameer chose it after
an external five-reviewer critique (scores 2.0–3.0) that ranked IISWC/ISPASS as the fastest path.

**Not yet confirmed:** the IISWC 2027 call for papers, its deadline, page limit, format and double-blind rules. One
listing puts the 2026 deadline at 2026-08-03, which is not verified. Check the official call before fixing the page
budget.

## Decisions (Sameer, 2026-12-03)

- **One document.** The course report itself is revised in the IISWC manner. It keeps the course requirements from
  `project_description.pdf`:
  - ACM conference template, at most 10 pages plus references;
  - research-paper style, at workshop quality;
  - a clear research question, quantitative evaluation, multiple configurations, analysis of why, and a reproducible
    methodology.
  - It is not anonymized: the course report carries the author's name.
  - Part II is compressed, not deleted, so RQ3 stays answered.
- **No second GPU.** C1 is dropped, and the cross-GPU prediction stays a stated limitation.
- **Headless reruns approved.** Sameer stops rustdesk for the timing campaigns, and every run logs the GPU process list.
- **KITTI.** No download was needed: all 3,712 training frames were already in `data/dsvt_training/` (B1 runs now).

## 0. (superseded) The course report and the IISWC paper as two documents

The CS7331 report (`report/report.tex`) keeps:
- the proposal's title, which Sameer required;
- Part II, where the tabular Q-learning controller is a committed deliverable (AGENTS.md).

The IISWC paper is a separate derivative in `paper/iiswc/`:
- IEEE conference template;
- anonymized;
- Part II reduced to one paragraph.

The course report is not changed to suit the venue.

## 1. Triage of the review, checked against our data and sources

| # | Reviewer point | Verdict | Action |
|---|---|---|---|
| 1 | Section 7 (control) is dead weight | Valid for IISWC | Cut to one paragraph, "Implication for runtime control": the oracle bound of 1.33%, which falls to noise on a repeat measurement. |
| 2 | CUTLASS 4.8+ has `sm_120` block-scaled implicit-GEMM convolutions | **Partly true** | CUTLASS 4.8.0 (2026-09-17) added *CuTe DSL examples*: "GeForce Blockscaled Implicit-Gemm Fprop Conv". These are examples, not C++ library kernels. Our sentence is scoped to the pinned 3.9.2 stack, but an IISWC paper must benchmark against it (A2). The claim about TensorRT 11.x FP4 convolution is **not verified**. |
| 3 | One-paragraph kernel description, no roofline or occupancy | Valid | A5. |
| 4 | Untuned INT8 twin | Valid (we disclose it) | A6. |
| 5 | FP32 encoder and head confound RQ1 | Valid. FP32 lowers the backbone share f, so migration is more likely once those stages run in FP16 | A3. |
| 6 | Remote-desktop process on the GPU | Valid, and broader than the paper says | STATUS logs rustdesk (about 556 MiB) during Y, B, N2 and G, and the earlier editorial noted it during X3 and Part I. Rerun the headline campaigns headless (A4). |
| 7 | H1 is tautological | Valid (we already concede it) | Replace it with a prospective test (A3, A7): predict end-to-end latency from Eq. 1 plus Amdahl *before* measuring new conditions. |
| 8 | One consumer GPU, batch 1 | Valid. This is the main characterization gap | C1 (second GPU) and A7 (batch sweep). |
| 9 | Fine-tuning used only 250 KITTI frames | Valid | B1. The full 3,712-frame training split must be downloaded. |
| 10 | SECOND loses 5.81 points; no mixed-precision Pareto front | Valid | B2. |
| 11 | Legacy detectors | Partly valid | C2 (CenterPoint is in OpenPCDet and was the proposal's stretch configuration). Pushback: DSVT (2023) is current. |
| 12 | Strawman point-budget controller | Moot once Section 7 is cut | None. |
| 13 | Double-blind: name, affiliation, repo URL | Valid | A1: anonymous mirror for the artifact. |
| 14 | Packed sparse-3D, attention or FP8 kernels | Out of scope (weeks of kernel work) | Stated in Limitations. |

## 2. Work plan

Every new claim is pre-registered in STATUS before it is measured, as now. Runs over 4 h stop for approval.

### Tier A: required, no new hardware

- **A1. Restructure.**
  - Thesis: "On Blackwell, narrow-channel LiDAR backbones sit below the NVFP4 packing crossover, and same-code
    data-movement fixes deliver most of the gain."
  - Two contributions: the characterization with the width model, and the chain-persistent packed kernel.
  - IEEE template, anonymized artifact link, AD/AE appendix.
- **A2. CUTLASS 4.9 FP4 convolution baseline.**
  - Build an image with CUTLASS 4.9 and the CuTe DSL.
  - Time its GeForce block-scaled fprop conv per layer and per 3×3 chain, against our packed convolution.
  - Registered claim: our chain-persistent kernel beats the per-layer CUTLASS conv on every chain, because CUTLASS
    writes and re-packs between layers.
  - If it fails, report it and use CUTLASS as the FP4 reference.
  - Also check the latest TensorRT for FP4 convolution.
  - About 1 to 2 GPU-h, several days of engineering.
- **A3. Full-pipeline FP16 (encoder and head in FP16).**
  - Pre-register the predicted stage shares and migration factors from the existing stage costs and Eq. 1.
  - Then re-run the stage breakdown for 4 configurations × 5 precisions.
  - Prediction: no migration, but smaller migration factors than 1.5–12×.
  - About one Part I sweep of GPU time, plus an accuracy check.
- **A4. Headless reruns.**
  - Stop rustdesk and any display client, and log `nvidia-smi --query-compute-apps` before and after every run as the
    guard.
  - Rerun:
    - the X3-style final campaign (6 sessions of about 1.5 to 2 h, so 9 to 12 h, **needs approval**);
    - the controlled INT8 campaign (Fig. 10);
    - G1 and G2.
- **A5. Kernel characterization section.**
  - Nsight Compute on the packed convolution:
    - achieved FP4 TFLOP/s and DRAM GB/s as a share of peak;
    - occupancy, registers and shared memory;
    - the MMA instruction and tile, pipeline and swizzle choices.
  - A roofline figure for production FP16, best FP16, TensorRT INT8, CUTLASS FP4 (from A2) and ours.
  - Under 2 GPU-h.
- **A6. INT8 fairness.** Sweep tile size and pipeline depth for the INT8 twin, and add a CUTLASS INT8 implicit-GEMM
  conv as a second INT8 reference. Under 2 GPU-h.
- **A7. Batch sweep, B ∈ {1, 4, 8, 16}.**
  - Pre-register what the model predicts about the FP4 crossover and the stage shares as M grows.
  - Then measure 4 configurations × 4 variants.
  - About 4 to 6 GPU-h.

### Tier B: accuracy completeness (needs the full KITTI training split on disk)

- **B1.** Rerun quantization-aware fine-tuning on all 3,712 KITTI training frames (4 seeds), for INT8 and FP4.
- **B2.** Per-layer precision sensitivity (FP4, FP8, FP16) on all four detectors, and a latency–accuracy Pareto
  figure. SECOND's first two sparse convolutions in FP16 already recover 94% of its gap.

### Tier C: hardware and workload breadth (needs money or access)

- **C1. A second Blackwell GPU.**
  - An RTX 5090 or RTX PRO 6000 (both `sm_120`, so our kernels run unchanged) tests the width model's predicted
    crossovers (279–564 channels) directly. This is the single most valuable addition for IISWC.
  - Rented cloud time is enough. Measuring the crossover, a reduced final campaign and the batch sweep takes about
    10 to 15 GPU-h.
  - A B200 (`sm_100`) would need a kernel port, so it is not recommended.
- **C2. CenterPoint/KITTI** as a fifth configuration, the proposal's stretch.

## 3. Order of work

A1 → A2 → A5 → A6 (kernel story, no long runs) → A3 → A7 (prospective model tests) → A4 (headless campaign, approval
needed) → B1/B2 (after the dataset download) → C1 (if approved).
