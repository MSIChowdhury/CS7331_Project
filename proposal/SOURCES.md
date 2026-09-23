# Verified sources for the proposal draft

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

The short comparison table establishes differences in research objectives.
It does not establish that no prior paper has studied LiDAR bottleneck migration.
The broader references named in the project specification have not yet been
verified for this draft. No pilot measurements or computing-hour numbers
should be filled from hypothetical or smoke-test outputs.
