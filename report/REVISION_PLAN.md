# Revision Plan: Draft to Final Paper (R-plan)

The numbers and findings stay as they are. This plan changes how the paper reads. Today it reads like a lab notebook
written to a style checklist, and the target is a conference paper. AUTHOR_WRITING_STYLE.md still governs the voice.
What changes is how often its devices appear.

## 1. Diagnosis: why the draft reads oddly

1. **Lab-notebook narration.** The draft tells the story of the project instead of reporting results. Examples:
   - "Our initial explanation was...", "Our initial rule moved NMS to the GPU... This led us to correct the rule".
   - The whole "Calibration and the Rule Correction" subsection.
   - "We did not run the cross-configuration transfer test, since...", which sits in the results.
2. **Audit-trail language.** Phrases such as "pre-declared", "committed predictions", "fitted before the confirmation
   run" and "fixed before the sweep" appear about 8 times. A paper says this once, in Methodology.
3. **Internal jargon in the text and tables.** Examples:
   - In the text: "tier", "lowered/lowering", "matched", "production FP16", "CPU@0.5", "Q-value unit", "hindsight
     reference", "plain-table TQL", "decided points", "near-tie".
   - In the tables: "head\_nms", "Confirmed?", "Obs.", "Delta (pp)", "Safety (lookup) violations", "Gap closure".
4. **Too many numbered lists.** There are 9 `enumerate` blocks. Platform, measurement steps, policies and results are
   all lists, so pages 4 to 7 read like slides (see page 7).
5. **Mechanical signposting.** Every section has an "In this section, we..." opener and an "As we have..., in the
   next section, we..." closer. Related work repeats "designed and developed" 3 times.
6. **The abstract and introduction are too dense with numbers.** The abstract has 12 sentences and about 20 numbers.
   It includes reviewer-hostile detail such as "sign right on all 30 decided points". The research questions are
   sentence fragments that start with "Whether...". Contribution 2 contains the awkward sentence "That FP4 gains grow
   with layer width ... are known."
7. **Unbalanced emphasis.** Section 6 (control) takes about 1.5 pages and 3 floats for a negative result with
   0.09 ms at stake. The paper's main contribution, the width break-even, gets about the same space.
8. **Presentation.**
   - Tables are scaled with `resizebox`, so T1, T2, T4, T5 and T6 each end up at a different font size.
   - F2 and F7 carry titles inside the image, and F2's axis text is unreadable.
   - The bibliography is hand-written and inconsistent: some entries use "et al.", some have no year, none have
     pages.
   - The affiliation is the course name rather than the university.
   - The source still carries a DRAFT header and the `\pending` macro.

## 2. Revision passes

Each pass ends with a build, the style audit and a stop for review, as before.

**R1. Front matter and framing (abstract, introduction)**
- Rewrite the abstract to 7 or 8 sentences, in this order:
  1. Context and expectation.
  2. Gap.
  3. What we measured.
  4. Three headline findings: no migration, the width break-even, energy.
  5. One line on control.
  6. Implication.
- Keep at most 6 numbers in the abstract.
- State the research questions as RQ1 to RQ3 in declarative form ("RQ1 examines whether..."), and keep them as a list.
- Tighten the 4 contributions to one or two sentences each, with the novelty sentence rewritten plainly.
- Fix the affiliation and add an ACM keywords line.

**R2. Methodology as a design description**
- Turn the platform and the measurement procedure into prose, or into one compact setup table if that saves space.
- Rename "Pre-Declared Observations" to "Hypotheses" (H1 to H4). Say once that hypotheses and thresholds were fixed
  before the sweep.
- Introduce one clear term for the FP16 baseline on the same kernel path, and use it everywhere. "Tier" becomes
  "precision".

**R3. Results sections (Sections 4, 5 and 7)**
- Section 4: replace the observation list with one paragraph per hypothesis outcome, and keep T2.
- Section 5: keep one discovery chain, from packer to width, because it is the paper's insight. Present the
  held-out test as a validation subsection with its 3 criteria. That is the only list that stays.
- Merge the energy results into the end of the results (Section 5 or a short Section 6), with no stand-alone stub.
- Drop the audit-trail phrases after their one mention in Methodology.

**R4. Control section compressed to about 0.75 pages**
- Describe the controller design in prose, with no story about correcting the rule.
- Give one results paragraph: headroom 0.09 ms, the learners' cost, and the threshold as an accuracy lever.
- Give one robustness paragraph, and move "transfer not run" to Limitations.
- T3: keep the main rows (Fixed, Rule, both learners, oracle, OpenPCDet default) and move the 3 kernel ablation rows
  into a sentence or into T4. T4: rename its rows into plain language.

**R5. Add a Discussion section and tighten the Conclusion**
- Add a short Discussion of about 0.5 pages:
  - When FP4 pays off for LiDAR: wide layers or a fused quantizer.
  - What this means for practitioners.
  - How the result generalizes to other Blackwell parts.
- Shorten the Conclusion to a recap and the Limitations list. The final paragraph moves into the Discussion.

**R6. Floats and references**
- Size every table consistently, with no `resizebox` on column tables where `\small` fits. Reword cells in plain
  language, with no code identifiers.
- Remove the titles inside F2, F4 and F7, and enlarge F2's axis text. These are regenerated by their scripts.
- Move the bibliography to `references.bib` with `ACM-Reference-Format`. Give every entry full authors, venue, year
  and pages or DOI, and check each one against the paper.
- Source hygiene: remove the DRAFT header, `\pending` and `xcolor`.

**R7. Final checks**
- Page count at most 10 plus references.
- Build with 0 warnings.
- `scripts/style_audit.py`.
- Every number re-traced against `report/CLAIMS.md`.
- Full-page visual check.
- Then stop for your read. Submission still needs your explicit go-ahead (AGENTS.md).

## 3. Decisions needed

1. **Affiliation:** the exact university and department text.
2. **Signpost density:** keep the style guide's opener and closer at every section, or use them only on the major
   sections (Methodology, Results, Discussion). Recommended: major sections only.
3. **Title:** keep the question form, or switch to a declarative title, since the style guide avoids questions. A
   candidate is "Layer Width Decides: Why Unfused FP4 Slows LiDAR 3D Detection on Blackwell GPUs".
4. **T3 ablation rows:** move the 3 kernel-TQL ablation rows out of T3 (to T4 or the text). Recommended: yes.

## Status (2026-11-17)
R1-R6 done and R7 checks run: build clean (9 pages, 0 overfull boxes, 0 undefined references), style audit clean,
new numbers traced to their experiment summaries, full-page visual check. Added content: Section 5.5 (fused FP4),
the controller speed paragraph, clock results in Section 7, and the Discussion. Four bibliography entries keep
"and others" until their author lists are checked against the papers. Awaiting Sameer's read before submission.
