# Editorial decision and revision roadmap: simulated review, 2026-12-03

**Manuscript:** "Bottleneck Migration Under Backbone Quantization in LiDAR 3D Object Detection Pipelines on Blackwell
GPUs". Commit 66e9c08, 10 PDF pages.

**Mode:** full. The five-seat panel used the user-accepted cards:
- Journal-Fit Reviewer (EIC);
- R1, Methodology;
- R2, Domain: low-bit inference and LiDAR deployment;
- R3, Real-time embedded systems;
- Devil's Advocate (DA).

**Provenance (disclosed, not claimed as independence):**
- All five seats ran on the same model family, each in a fresh subagent context, with no access to the other seats'
  reports.
- Single-call reviews. The two-phase paper-blind sprint contract was **not** used.
- Read-only access to the repository.
- No venue was author-confirmed, so there is no criteria binding and no venue-fit claim is made.
- Correlated errors across seats are possible.

**Verification by the editor:** the synthesis checked two concrete factual claims against the data, and both are
confirmed (see items 3 and 4).

## Decision: Major revision

All five seats signalled Major revision. Every seat calls the measurement engineering above venue standard; the matched
and best baselines, the pre-registration and the interleaved two-day protocol were praised by EIC, R1, R2, R3 and DA.
The problems are claims stated more broadly than the evidence, one test that is weak by construction, text that
contradicts its own tables, and registered failures left out of the text. Nearly all are fixable within 10 pages
without new GPU campaigns.

**CRITICAL items, adjudicated:**
- **R1-W1 (Amdahl result near-tautological): validated.** R1 and DA both traced the code: predicted =
  T0/(T0 − B0 + B1) and measured = T0/T1, with B from ablation. EIC and R2 raise the same point. The test only checks
  that non-backbone time is invariant across precisions.
- **R3 (control conclusion over-generalized): validated as a scoping defect.** The data stand, but the abstract and
  Conclusion generalize from two knobs and one state design. DA and EIC concur.
- **EIC (headline finding diffuse; title promises the weakest part): partly accepted.**
  - Accepted: reorder the emphasis toward the integration-versus-bit-width attribution.
  - Rejected for this revision: retitling. The author has required the proposal's title. This is recorded as an
    author constraint, not a rebuttal of the point.
- **DA:** raised no CRITICAL item.

## Consensus issues (number of seats raising each)

1. **The Amdahl agreement is close to true by construction.** Seats: R1 (CRITICAL), EIC, DA, R2 (as a question).
   - Present H1 as an additivity and invariance check: "non-backbone stages unchanged across precisions (gap ≤1.02%)".
   - Report the non-additivity residual: 0.31 ms of 7.20 ms on PointPillars/KITTI FP16 and 0.50 ms on SECOND BF16.
   - Take the result out of the abstract headline.
   - Add DA's counterfactual: the backbone speedup each configuration would need for its bottleneck to move, from the
     stage shares, against the speedups achieved (≤1.31× native, ≤1.22× fused). That makes "no migration" a tested
     statement.
2. **Control conclusions over-generalized.** Seats: R3 (CRITICAL), DA, EIC.
   - Scope the abstract, contribution 3, Takeaway 3 and the Conclusion to "NMS placement and threshold, and point
     budgets with point-count state".
   - State in Limitations that knobs acting on the backbone (frame skipping, branch routing, as in
     Agile3D/VALO/Anytime-Lidar) were not evaluated.
   - Put the point-budget oracle gain (1.5–2.4 ms) next to the 1.33% figure.
   - Precision invariance (DA): state that it holds where headroom is below noise, and lead with the point-budget
     counterexample (1.14 ms loss).
3. **Text ranges contradict Table 4a.** Seat: R1. Verified by the editor from score_x.json.
   - Packed FP4 against production: the text says 4.8–16.2%; the true range is 1.7–16.2%.
   - Production to best FP16: the text says 0.31–3.65 ms; the true range is 0.27–3.65 ms.
   - Packed against best FP16: the text says 0.20–1.19 ms; the true range is 0.175–1.19 ms.
   - Fix: compute min and max over configurations in `render_final_results.py` macros.
4. **"Integration was worth more than halving the bits" is false on 2 of 4 configurations.** Seat: DA. Verified by the
   editor.
   - Going from best FP16 to best INT8 saves 0.455 and 0.457 ms on SECOND and PointPillars/nuScenes, against 0.27 and
     0.28 ms for production to best FP16.
   - EIC adds that "most of that gain" is exactly 50% on PointPillars/nuScenes.
   - Fix: reword to "both matter; integration first", give per-configuration numbers, and correct the abstract's
     "most".
5. **Registered failures are omitted from the text.** Seats: R1, DA.
   - N1-a INT8 (p = 0.089), N2-a FP8, N2-b DSVT (p = 0.109).
   - N2-d: kernel TQL underpowered; binned TQL sign flip at λ = 10.
   - M2 fused-model sign criterion (21/24).
   - The claim "every later claim was registered" has exceptions: C1 was measured before registration, the width
     threshold was set after the data, and λ = 5 and 10 were exploratory.
   - Fix: one sentence per item, plus the permutation nulls.
6. **The oracle "bound" is quoted below its own interval.** Seat: R1.
   - Write "1.33% (95% upper 1.67%)"; the all-settings value is 1.49%.
   - Optional: a cross-validated oracle, choosing on half the repeats and scoring on the other half, **if the raw
     repeats are stored**.
   - Add one sentence on the replay assumptions (no carry-over or queueing). R3 adds the slack argument: frames are
     6.5–32 ms against a 100 ms deadline.
7. **The INT8 tier in Part I and Part II is the collapsed post-training INT8 detector.** Seats: R2, DA.
   - Disclose it. The R6 re-measured INT8 exists (fixed policy 6.755 ms; ranking unchanged). Use it or footnote it.
   - Drop the INT8 mAP gains (+8.2, 26.19).
   - Add one sentence on the PTQ collapse.
8. **Takeaway 2 conflicts with the packed result and rests on a failed test.** Seats: EIC, R1, R2.
   - Restate: "with unfused packing, FP4 needs N ≳ 265–860; packing once per chain removes the crossover for 3×3 chains
     (Figure 10)".
   - Explain why the crossover changed between the two tests (436–859 against 339–430).
   - State the packed convolution's own crossover, if measured.
9. **Generality.** Seats: EIC, R3, R2.
   - Title: kept (author constraint). In Limitations, say sm_100 data-centre Blackwell and embedded Thor are untested.
   - Scope "most LiDAR layers" to the studied detectors and similarly sized backbones.
   - Optional (R2): place layer widths of other public detectors on Figure 7, from shape lists only.
10. **Tail latency is missing.** Seats: R3, R1, DA.
    - The traces store `latency_p95_ms`, so p95 is available for Part II and possibly for X3.
    - Report p95 where it exists, and the contention run's p95 (the worst was 46.0 ms, per R3 from STATUS).
11. **The DSVT production baseline is weak.** Seats: R2, DA.
    - Label it "reference PyTorch".
    - Headline percentages should also be given against best FP16 (−0.8 to −2.5%).
12. **"Data movement" is used loosely.** Seat: DA.
    - On SECOND, best FP16 has more GPU kernel time than production but a faster frame, so host and launch overhead are
      plausible.
    - Optional: launch counts from existing profiles; otherwise scope the wording.

## Minor issues, author's choice

- **Fine-tuning claims.**
  - DSVT: fine-tuned 76.85 is below unequalized 77.20, so "recovered the layout's loss on all four" is wrong.
  - SECOND: the seed mean of 72.79 is below 72.85.
  - Frame counts: state 250 KITTI and 1000 nuScenes explicitly.
  - Raised by R2 and DA.
- **Energy.**
  - "Energy follows latency" fails on SECOND, where the energy ratio is 1.00 (EIC).
  - The ratio appears as 0.74 in one place and 0.71 in another, so reconcile the two campaigns (DA).
- **Accuracy metric.**
  - KITTI AP_R11 Car-only in T7b, against R40 in Part II, and NDS is dropped (R2, DA).
  - Either justify R11 or add R40 three-class results, only if the full-validation outputs already contain them.
- **Measurement disclosures (R1):**
  - hot-cache repeated frames;
  - day-to-day drift of up to about 20% in earlier unlocked sessions;
  - the remote-desktop process was invisible to the guard during X3 and Part I as well;
  - define "x% slower";
  - Table 3 has no seed intervals;
  - kernel TQL's verdict is about its overhead, not its decision quality.
- **"62–97% explained".** Say "accounts for", and name the residual: about 1 ms on nuScenes, with 199 against 180
  kernel launches (R1).
- **INT8 twin.** Soften "At equal kernel design, FP4 is the faster format" to "with an FP4-tuned design" (R2).
- **Encoder and head in FP32.** State their effect on the backbone share f (R2).
- **Citations.**
  - spconv is uncited.
  - Simonelli et al. ICCV 2019 for AP_R40 (R2).
  - DNN-SAM, RTAS 2022 (R3).
  - Every suggested reference must be verified via Crossref before it is added.
- **Teaser figure.** Annotate the accuracy change so "INT8 faster *and* more accurate" is visible (EIC).
- **Takeaways (EIC, R3):**
  - Replace Takeaway 1 with "build a same-code FP16 baseline first", if the reworded integration claim supports it.
  - Consider "measure slack and co-tenancy before tuning precision".

## Disagreements

- **Size of Part II.**
  - EIC: cut it to three things (oracle bound, precision invariance, one line on the learners).
  - R3 and DA want scoping rather than cutting.
  - The course proposal committed to the tabular Q-learning controller.
  - **Editor's position:** keep the results but scope them; the depth of the cut is the author's choice.
- **Live-loop or tightened-deadline replay.** R3 suggests a tightened per-detector budget (8–10 ms) replay on the
  existing traces.
  - This is a CPU-only analysis, feasible and cheap.
  - It is new scope and would need pre-registration.

## What would need new GPU runs (optional; none required for Major → Accept)

- **Cold-cache streaming run** over 100 frames for production FP16 and packed FP4 (R1-W5).
- **Power-limited or clock-limited emulation**, to see whether the INT8 > FP4 order and the CPU-NMS choice survive
  (R3).
- **Re-running Part I's INT8 column with fine-tuned weights** (R2); disclosure is the cheaper alternative.
- **Frame-level DRAM bytes and launch counts** with ncu (DA); check the existing profiles first.
