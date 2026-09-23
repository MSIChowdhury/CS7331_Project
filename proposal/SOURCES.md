# Verified sources for the proposal draft

## Current source version

The latest user-edited proposal/proposal.tex is the source of truth for proposal
wording (MD Sameer Iqbal Chowdhury; CS7331 High-Performance Computing;
Instructor Dr. Apan Qasem). Repository synchronization preserved that wording
and bibliography, changing only the figure path from Figures/pilot_stage_share.pdf
to ../results/figures/pilot_stage_share.pdf so the documented Docker build works.
The rebuilt PDF is two pages. README and STATUS distinguish proposed controller
behavior from the actual Phase 0 measurements; switching-cost/control results
have not yet been measured. Submission is not recorded.

Rechecked 2026-09-23. Course requirements were read in the root
`project_description.pdf`: 1–2 proposal pages; problem/goals, methodology,
experimental setup, and computing resources. The ACM template is required
for the final report, not the proposal. The completed proposal is two pages
including references. Pilot numbers come from `experiments/phase_0_pilot/run/`.
CVF pages returned HTTP 403 on this recheck; author-posted versions verified:
https://arxiv.org/abs/1812.05784 and https://arxiv.org/abs/1811.08886.

Build from the repository root (existing TeX Live container):
```bash
docker run --rm -v "$(pwd):/workspace" -w /workspace/proposal texlive/texlive:latest \
  sh -c 'pdflatex -interaction=nonstopmode -halt-on-error proposal.tex && pdflatex -interaction=nonstopmode -halt-on-error proposal.tex'
```

The pilot figure was revised for proposal-size readability on 2026-09-23.
It retains a zero-based full share scale, direct labels, and signed residuals;
callouts distinguish marginal backbone cost from pooled total median latency.
Regenerate from saved measurements, without rerunning inference:
```bash
docker run --rm --entrypoint python -v "$(pwd):/workspace" bmq:latest \
  scripts/summarize_phase0.py experiments/phase_0_pilot/run
```

- PointPillars, CVPR 2019:
  https://openaccess.thecvf.com/content_CVPR_2019/html/Lang_PointPillars_Fast_Encoders_for_Object_Detection_From_Point_Clouds_CVPR_2019_paper.html
- HAQ, CVPR 2019:
  https://openaccess.thecvf.com/content_CVPR_2019/html/Wang_HAQ_Hardware-Aware_Automated_Quantization_With_Mixed_Precision_CVPR_2019_paper.html
- HAWQ-V3, ICML 2021:
  https://proceedings.mlr.press/v139/yao21a.html
- Published checkpoint/configuration and upstream code:
  https://github.com/open-mmlab/OpenPCDet/tree/233f849829b6ac19afb8af8837a0246890908755
- NVIDIA compute-capability table (RTX 5080: 12.0):
  https://developer.nvidia.com/cuda/gpus

The revised proposal foregrounds characterization and kernel-generalized
Q-learning as two connected contributions. The matched TD formulation and
bounded novelty check are documented in [LEARNING_REVIEW.md](LEARNING_REVIEW.md),
with primary sources for Q-learning, kernel RL, Chameleon, IPA, ReSPEC, and
learned 3D NMS. That note states the depth and limits of the review.
The short table distinguishes objectives; it does not establish that no prior
paper studied the exact BMQ combination. Other older references (including
QuantPipe/QPART) remain unverified by this check. Measured pilot numbers and
the existing figure are unchanged.

The approved baseline/ablation and resource revision is detailed in
[EVALUATION_BUDGET.md](EVALUATION_BUDGET.md). The current proposal budgets
approximately 85 local GPU-reservation hours (81.31 calculated with contingency),
not the earlier 30.09-hour broad extrapolation. Saved pilot data is unchanged.
