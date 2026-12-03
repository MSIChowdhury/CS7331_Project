# Report revision plan: top-conference practices within 8 pages

Written 2026-12-03.

**Constraints:**
- 8 pages of body plus references (the user's limit). ACM sigconf template.
- Proposal title and structure kept.
- The FIGURES.md catalog is respected, and any change to it needs approval.
- No new hardware: one RTX 5080.

This plan applies what separates a top-venue paper from a good course report: one thesis, claims scaled to the
evidence, a teaser result early, rigour presented as a contribution, actionable takeaways, and honest threats to
validity. It does this without adding pages.

## 1. One thesis, stated in the first paragraph and repeated in the last

> On Blackwell, LiDAR detectors are bound by data movement, not arithmetic. FP4 pays off only above a channel-width
> crossover that most LiDAR layers sit below. Because the bottleneck never migrates, neither does what a run-time
> controller should do.

Every section answers to this sentence:
- Part I shows the bottleneck does not migrate.
- Section 6 explains why and moves the crossover.
- Part II shows the control-side consequence.

## 2. Page budget

Current page of each section:

| Section | p1 | p2 | p3 | p4 | p5 | p6 | p7 | p8 |
|---|---|---|---|---|---|---|---|---|
| Intro, Background | x | | | | | | | |
| Related Work, Methodology | | x | | | | | | |
| Part I | | | x | | | | | |
| Why (6.1–6.4) | | | x | x | x | x | | |
| Part II | | | | | | x | x | x |
| Limitations, Conclusion | | | | | | | | x |

Target:

| Section | Target pages | Change |
|---|---|---|
| Abstract + Introduction | 1.0 | Thesis first. Teaser pointer to the width-crossover figure (Figure 3). Contributions reworded (item 4). Abstract claims scaled to the evidence (item 3). |
| Background | 0.35 | Trimmed by about 5 lines (stage descriptions duplicate the introduction). |
| Related Work (with T6) | 0.5 | One sentence places Agile3D, VALO and MURAL. Gap stated: none treats precision as a fixed outside condition. |
| Methodology | 0.6 | Unchanged content. Pre-registration presented as part of the method, not a footnote. |
| Part I | 0.75 | Unchanged (F1, F2, H1–H4 table). |
| Section 6 (why, kernel, latency/energy, accuracy) | 3.0 | Unchanged; this is the core. F7 (crossover) is the centrepiece and is cited from the introduction. |
| Part II: Bottleneck-Aware Control | **0.9** (from about 1.5) | Reorganized as "implications of non-migration" (item 5). T3 becomes single-column (**needs approval**). |
| Takeaways (new, untitled paragraph block before Limitations) | 0.3 | Paid for by the Part II cut (item 6). |
| Limitations, written as threats to validity | 0.4 | Adds measurement noise (the repeat-measurement result) and single-GPU external validity, with the width model's predictions for other Blackwell GPUs as the stated falsifiable test. |
| Conclusion | 0.25 | Three sentences: RQ1, RQ2, RQ3, then the thesis again. |
| **Total** | **≈ 8.0** | |

## 3. Claims scaled to the evidence (abstract, introduction, conclusion)

| Current | Revised | Evidence |
|---|---|---|
| "a hindsight oracle bounds its gain at 1.33% of a frame" | "an upper bound of 1.33% of a frame" | N2-a: remeasuring cut the headroom 0.36% → 0.10% |
| "tabular Q-learning controllers recover none of it" | "...none of it, also with accuracy-aware rewards and per-frame point budgets" | A, B, B-exploratory |
| (absent) | "and a controller trained at one precision works at another" | N1-c, N2-c (NMS settings only; point budget excluded) |
| "Quantization never moves the bottleneck" | kept: four configurations × five precisions | Part I |

## 4. Contributions (introduction), three items plus rigour

1. **Characterization:** Amdahl's law holds to within 1.02%, and the bottleneck stage never changes.
2. **Explanation, model and kernel:**
   - a packing-cost model predicts the FP4 width crossover;
   - the packed NVFP4 convolution moves it;
   - most of the end-to-end gain is in the surrounding code.
3. **Consequence for control:**
   - an oracle upper bound on per-frame control (≤1.33%, inflated by measurement noise);
   - learned controllers do not beat fixed settings;
   - for NMS control, what to control does not depend on the precision: the per-frame best setting agrees about as
     often as two FP16 measurements do (78%).
4. **Method as a contribution (one sentence, not a numbered item):** every hypothesis was registered before measurement,
   and wrong predictions are reported. Systems papers rarely do this, and reviewers value it.

## 5. Part II compressed to about 0.9 page (results kept, prose cut)

Five paragraphs, in order:
1. **Formulation:** one paragraph instead of the enumerated list (−6 lines). State, actions, reward, three policies,
   trace replay.
2. **T3**, single-column (**approval needed**). Same rows and data; the 8 columns do not fit in one column, so:
   - the "mAP change" column moves to the text, which already gives those ranges;
   - row labels are shortened ("Fixed (ms)", "Oracle", "Default");
   - the remaining columns are the 5 precisions plus controller time.
3. **"There is almost nothing to recover"**: the oracle bound with the noise caveat; learners slower; ablations; zero
   violations; transfer.
4. **"Neither cheaper decisions, accuracy rewards nor point budgets change this"**: the A/B/C follow-ups, as now but 2
   lines shorter.
5. **"Precision does not change what to control"** (its own bold lead, since this is the novel result): agreement
   73–80% vs repeat 78%; transfer on all four configurations; point budget is the exception.

The "kernel TQL robustness" paragraph shrinks to one sentence: 27 settings within 0.075 ms; converges in 3,190
updates vs 11,745.

## 6. Takeaways block (new, about 0.3 page)

Top papers end their evaluation with actionable lessons. Three, each one sentence with a number:
1. **Check the stage share before lowering bits.** The frame speedup cannot exceed 1/(1 − backbone share). Measured
   within 1.02%.
2. **FP4 pays only above the width crossover.** Compute N* from the GPU's bandwidth and tensor throughput before
   porting. Fuse packing into the producer, or the crossover moves out of reach.
3. **Do not build a per-frame controller before bounding it.** Measure the hindsight headroom with a repeat
   measurement. Here it was ≤1.33% and mostly noise.

## 7. Things that would make it a main-track paper but are out of scope now (stated in Limitations)

- **A second Blackwell GPU** (Jetson Thor, RTX 5090 or B200). It would test the model's predicted crossovers (279–564
  channels). This is the single most valuable addition, and it needs hardware we do not have.
- **Production TensorRT FP8/NVFP4 baselines.** Optional, decision 3 below.
- **A packed kernel for sparse 3D convolution and attention.** Weeks of work.

## Decisions needed from the user

1. **T3 to single-column** (render change, same data), so Part II fits in about 0.9 page.
   - If declined: keep T3 full-width and cut Part II prose harder, which drops the follow-ups to 2 lines.
2. **Takeaways block** (no new figure or table, about 0.3 page). Yes or no.
3. **Optional experiment:** check whether the installed TensorRT supports FP8 and NVFP4 convolution for these
   backbones. If it does, time it on the 200 sweep frames (under 1 GPU-hour, pre-registered). If not, one sentence in
   Limitations.

## Order of work

- Abstract and introduction.
- Part II restructure and T3.
- Takeaways.
- Limitations and conclusion.
- Rebuild and check the page count: body ≤ 8 pages, no float on page 9.
- Simulated peer review.
- Fix.
- Commit.

## Update 2026-12-03: limit raised to 10 pages plus references

Text cut only for space was restored, and a Reproducibility section was added. The body ends on page 9. The remaining
page is reserved for a teaser figure (needs approval) and fixes from the simulated review.
