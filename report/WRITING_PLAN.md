# Final Report Writing Plan

Approved by Sameer 2026-11-17 ("I agree with all 4"). Style source: `AUTHOR_WRITING_STYLE.md` (dominant plain voice).

## Rules the report must satisfy

- Course (`project_description.pdf`): at most 10 pages plus references, ACM conference template, written as a research
  paper of workshop-submission depth. It must show a clear research question or hypothesis, quantitative evaluation,
  multiple configurations, analysis of why, and a reproducible methodology.
- Project (`AGENTS.md`, `METHODOLOGY.md`, `FIGURES.md`): exactly the catalogued items with captions in
  `results/figures/captions.yaml`; every number traced to a committed artifact (source comment beside it); lowered
  cells also show the production FP16 time and the lowered/production ratio; dataset-native accuracy; E1-E4 reported
  honestly; Q-learning robustness points covered, with the dropped transfer test stated.

## Decisions (2026-11-17)

1. `FIGURES.md`: F3, F5 and replay T6 dropped; F4 panel (d) dropped; T3 PointPillars/KITTI only, no TensorRT-default
   column; F1 reworded (bottleneck does not migrate).
2. Energy: analyse committed Phase B NVML/RAPL data; report FP16 vs FP4 per configuration in prose. If the data is
   unreliable, say so in one sentence instead.
3. New T6: small related-work comparison table reusing the proposal's literature-gap table, "Our study" last row,
   unverified cells marked.
4. Limitations: inside the Conclusion as a labelled "Limitations and Future Work" subsection, numbered items, each
   with a cause and a remedy.

## Style changes against the current draft

| Author's style | Draft now | Change |
|---|---|---|
| About 6 semicolons in 18k words | 43 | Split into sentences |
| *such as*, never *e.g.* | 2 | Replace |
| Sentences 15-25 words, paragraphs 2-4 sentences | Long, dense | Split |
| "Figure N shows" / "Table N lists" openers | "Fig.~\ref", "Table N gives" | Lead with the visual |
| Numbered lists after a colon sentence | Run-in bold heads | Lists for questions, contributions, setup, E1-E4, observations, limitations |
| Trial, noticed, learned, led us to | Bare outcomes | One true chain per section at most |
| Flat claims, hedges on numbers and anomalies | Mixed | Plain supported claims; "most likely due to" for the unexplained residual and the INT8 collapse |
| One-line opener and hand-off per section | None | One sentence each |
| Captions: descriptive noun phrase, no full stop | "F1:" prefixes, interpretive | Rewrite |
| Limitations as a numbered list in the Conclusion | Separate section | Move (decision 4) |
| Collective "we", never "I"; no ornate vocabulary | | Keep |

## Structure and page budget

1. Abstract: one paragraph, 10-12 sentences, no citations.
2. Introduction (1 page): stake, observed gap, research questions (numbered), contributions with the narrowed novelty
   statement (numbered), hand-off.
3. Background and Related Work (1.25): pipeline stages; NVFP4 format and packing mechanism; Amdahl and roofline;
   related work in four groups; "None of the works discussed has..." synthesis; T6.
4. Methodology (1.5): setup as a bold-term list; timing protocol as numbered steps; stage ablation; profiling; E1-E4 as
   a numbered list with thresholds.
5. Characterization (2): T1, end-to-end table, F1, F2, T2; numbered observations each with interpretation; accuracy.
6. Why FP4 Is Slower (1.75): T5; latency-bound-to-packer chain; M-to-N chain; pre-declared confirmation; F7;
   pipeline link.
7. Downstream Control (1.25): knobs and policies list; rule-correction chain; T3; T4 and F4; headroom below overhead;
   calibrated setting beats the OpenPCDet default.
8. Energy (0.25-0.5): prose.
9. Conclusion (0.5): recap with headline numbers, implication, Limitations and Future Work list, closing paragraph.

## Control-section framing (Sameer, 2026-11-17)

Downstream knobs have almost no latency headroom (at most 0.09 ms, and neither learner recovered any of it; corrected 2026-11-17: plain-table overhead 0.042 ms is below the FP4 headroom), but the score
threshold is an accuracy lever worth 3-4 mAP points (26 at INT8) for about 0.3 ms. The controller objective penalized
only drops relative to CPU@0.5, which turned out to be the less accurate baseline, so it missed this. State that
openly. No re-run with an accuracy-aware reward; list it as future work.

## Iteration chains (true only, at most one per section)

1. M break-even hypothesis falsified, which led to N and a pre-declared held-out test.
2. Expected latency-bound FP4; Nsight showed fast GEMMs, which led to the packer.
3. Rule moved NMS to GPU; calibration showed CPU faster; rule corrected.
4. Q-learners lost to fixed; diagnosis found controller overhead plus estimates that cannot resolve 0.1 ms.

## Work order (review stop after each)

- W1 evidence: T3, T4, F4 with captions; convergence and sensitivity summary; energy analysis; T6; claims ledger.
- W2 outline: headings, float placement, page budget.
- W3 drafting: (a) Methodology and Characterization; (b) FP4 mechanism, Control, Energy; (c) Related Work,
  Introduction, Conclusion, Abstract last.
- W4 audits: style script (semicolons, e.g., dashes, contractions, "I", sentence lengths, "we" density per section,
  figure-led openers) plus the guide's 14-point checklist; fact audit against the ledger; build (0 errors, at most 10
  pages, every float referenced and captioned).
- W5: STATUS.md and FIGURES.md tracker, commit.
