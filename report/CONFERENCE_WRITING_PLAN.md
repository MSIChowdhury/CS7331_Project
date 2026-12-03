# Conference-Style Writing Plan (2026-12-03)

Goal: rewrite the prose of `report/report.tex` (commit 964ffaa) to top-conference conventions. Keep its structure,
its numbers and its claims. No new experiments, no new figures, no new numbers.

## Fixed constraints

| Source | Requirement | How the plan keeps it |
|---|---|---|
| `project_description.pdf` | Research-paper style, workshop-submission depth, ACM conference template | `acmart` sigconf stays; workshop-style sections |
| `project_description.pdf` | Clear research question or hypothesis | Three numbered research questions in the introduction (RQ1-RQ3), H1-H4 kept |
| `project_description.pdf` | Quantitative evaluation, multiple configurations | Unchanged: 4 configurations, 5 precisions, bootstrap intervals |
| `project_description.pdf` | Analysis of *why*, not only timings | Section 4 states each mechanism as a claim, then its evidence |
| `project_description.pdf` | Reproducible methodology: systems, software versions, **compiler options**, datasets, procedures | Add a compact setup table with nvcc/CUTLASS build flags (missing now) and the repository link |
| Sameer (2026-12-03) | **8 pages + references** | Budget below. The body must end on page 8 |
| Sameer (2026-12-03) | Same title as the proposal, stay close to the proposal | Title and Part I / Part II order unchanged |
| AGENTS.md / FIGURES.md | Only catalogued figures and tables; every number traced to an artifact | No new floats; keep the `% Source:` comments |
| Earlier rule | Citations verified, never written from memory | Any new reference is fetched from Crossref/Semantic Scholar first |
| `AUTHOR_WRITING_STYLE.md` | Sameer's voice: collective "we", flat claims, numbered lists after a colon sentence, figures introduced before they appear, "such as" rather than "e.g." | Conference conventions are applied *inside* this voice, not instead of it |

## Diagnosis of the current draft

1. **The abstract is too long and too dense.** It runs to about 13 lines and gives 11 numbers. The top-venue pattern is
   5-7 sentences: question, why it matters, approach, main findings with 3-4 headline numbers, and the takeaway.
2. **The introduction doesn't state numbered research questions.** The proposal's three questions sit in one long
   sentence. There is no early "headline result" sentence and no practical takeaway paragraph.
3. **Section 2 mixes four jobs:** background, implementations, measurement and related work, all as bold run-in
   paragraphs. Conferences separate *Background*, *Methodology* and *Related Work*. Related work also reads as a
   list of papers rather than being grouped by theme and contrasted with this study.
4. **Terminology drifts.** The same oracle is called "offline oracle" in Table 3 and "hindsight oracle" in the text.
   "Declared" appears 11 times in different senses. The FP16 variants (production, matched, best) each need a single
   definition and the same name every time.
5. **Many sentences carry lists of four numbers**, such as "by A, B, C and D on W, X, Y and Z". These numbers already
   sit in Table 7 and Table 2, so the text should give the range and the extreme case and point to the table.
6. **Paragraphs don't open with their claim.** The Section 4 subsections open with method detail. Conference
   convention is a claim-first topic sentence, then the evidence, then the consequence.
7. **Captions are phrased as questions** ("Where does the frame time go...?"). The convention, and the earlier plan, is
   a descriptive noun phrase followed by one takeaway sentence, readable without the body text.
8. **Some acronyms are used before they are defined.** NVML, RAPL, spconv and TQL in the abstract, and AP$_{R40}$
   against AP$_{R11}$, which is used for a different metric in Part II. Define each at first use.
9. **Reproducibility gaps against the course PDF.** Compiler options are missing (nvcc flags, CUTLASS build, TensorRT
   builder settings), as are the total compute hours and a link to the code and artifacts.
10. **Typography.** About 90 semicolons; the style guide expects about 6. Some numeric spacing and en dashes are
    inconsistent ("4--6", "H1 to H4"). Four `\resizebox` tables shrink fonts below the template size; at least
    Table 7 must stay legible when printed.
11. **The Limitations section mixes threats-to-validity with leftover protocol notes.** One example is the 2-frame smoke
    runs. Rewrite it as a short numbered list (internal, external and construct validity), each item with its effect
    on the claims.
12. **The conclusion repeats the abstract.** It should restate the answer to each research question in one sentence,
    give the implication, and add one line of future work, such as a per-frame point budget or an equally mature FP4
    kernel.

## Target structure and page budget (body ≤ 8.0 pages)

| § | Section | Pages | Main changes |
|---|---|---|---|
| — | Abstract | 0.25 | 6-7 sentences, 4 headline numbers, no citations |
| 1 | Introduction | 0.9 | Stake → gap → RQ1-RQ3 (numbered) → approach → 3 contributions with one headline number each → takeaway |
| 2 | Background | 0.5 | Pipeline stages, NVFP4 and packing, Amdahl/roofline in a define → mechanism → consequence order |
| 3 | Methodology | 0.9 | Configurations and T1; implementations as a description list with one stable name each; setup table (hardware, software, **compiler flags**); timing protocol as numbered steps; H1-H4 as a numbered list with thresholds; statistics; pre-registration in one sentence |
| 4 | Part I: The Bottleneck Does Not Migrate (RQ1) | 1.3 | F1, F2, T2; one paragraph per hypothesis, opening with the verdict |
| 5 | Why the Speedup Is Small: Data Movement (RQ2) | 2.4 | 5.1 packing cost, 5.2 width model with F7, 5.3 fusion and packed convolution with F8, 5.4 detector results (T7, F10, F9), 5.5 accuracy. Each subsection opens with its claim |
| 6 | Part II: Bottleneck-Aware Control (RQ3) | 0.9 | Formulation (state, actions, reward, TQL variants) as a short list; T3; result, ablations, robustness and transfer, oracle bound |
| 7 | Related Work | 0.45 | Three themes: low-bit LiDAR detection; low-bit kernels and data movement; adaptive and real-time control. Each theme ends with how this study differs; T6 |
| 8 | Limitations | 0.25 | Numbered threats-to-validity |
| 9 | Conclusion | 0.2 | One answer per RQ, implication, future work |
| | **Total** | **8.05** | Fit by tightening; floats placed `[t]` |

Moving Related Work after the results is the usual order for measurement papers, and it lets §2 stay short. If
Sameer prefers it before the method, as in the proposal, it moves without other changes.

## Editing passes (in order, compile after each)

1. **Terminology sheet.** Add a comment block at the top of `report.tex` listing the canonical names:
   - production FP16, matched FP16 (FP16\*), best FP16, best INT8;
   - unfused FP4, fused FP4, packed FP4;
   - packing; output width $N$;
   - hindsight oracle (and rename "Offline oracle" in the T3 renderer);
   - binned TQL, kernel TQL;
   - "pre-registered" (one sense only).

   Then apply it everywhere.
2. **Abstract and introduction.** Rewrite them last-in-first-out against the final results.
   - Abstract template: question; why it matters on Blackwell; approach (4 configurations × 5 precisions,
     pre-registered hypotheses, a packed NVFP4 convolution, tabular Q-learning); findings (Amdahl within 1.02%, FP4
     8-19% slower from packing, packed FP4 faster than production, INT8 still ahead, control ≤ 1.33%); takeaway.
3. **Split §2 into Background and Methodology.** Add the setup table: GPU, CPU, driver, CUDA, nvcc flags, CUTLASS
   version and build options, TensorRT builder flags, PyTorch, OpenPCDet commit, datasets and frames. The flags come
   from the build scripts and are verified against the repository, not written from memory.
4. **Results sections, claim first.** Each paragraph follows topic claim → evidence (figure or table) →
   consequence. Replace four-number lists with a range, the extreme case and a table reference. Give each H1-H4
   verdict as **Holds / Fails / Not supported** in bold at the start of its sentence.
5. **Captions.** Each caption becomes a noun phrase plus one takeaway sentence, and states n, sessions and the
   interval type. Make the T3 caption state that it was measured on the original code (FP4 at 12.08 ms).
6. **Related work by theme.** The same 20 citations, regrouped. Optionally add 1-2 verified LiDAR pipeline-latency
   characterization papers if a search finds them. Mark any unverified one as a placeholder and report it.
7. **Style audit** (from `AUTHOR_WRITING_STYLE.md` and the skill's micro rules):
   - semicolons ≤ 10;
   - no "e.g.";
   - no filler words ("actually", "very", "quite");
   - sentences mostly 15-25 words;
   - each acronym defined once;
   - en dashes for ranges;
   - `\,` before units.

   A small grep script reports the counts.
8. **Legibility.** Remove `\resizebox` where the table fits at `\small`. Otherwise check the printed font size is at
   least 7 pt. Check that F1 and F9 read in grayscale.
9. **Fact audit.** Diff every number in the new text against the old text and `report/AUDIT.md`. No number may change
   or appear without a source comment.
10. **Build check.**
    - 0 errors and 0 undefined references;
    - body ends on page 8;
    - every float referenced before it appears;
    - tagged PDF still builds.

    Then update STATUS.md and commit.

## Out of scope

- New experiments, figures or tables. FIGURES.md is unchanged, except the T3 renderer label rename in pass 1.
- Changing claims or their strength. Rewording must keep each claim's scope, such as the INT8 kernel-maturity
  caveat.
- An appendix: the course limit counts only the body, and a reader of this report would not read one.

## Decisions (Sameer, 2026-12-03)

1. Related Work goes **before** the results (after Background, before Methodology).
2. "Offline oracle" renamed to "hindsight oracle" in `scripts/render_controller.py`; T3 and T4 regenerated (label only).

Deviation from the plan: the setup is a paragraph with versions and compiler flags, not a new table, so FIGURES.md
needs no amendment.
