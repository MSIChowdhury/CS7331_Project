# Experiments index

One dated folder per run. Each holds its run script, raw logs or CSVs, a scorer, and a scored `*_results.json`,
`score*.json` or `summary.json`. Nothing here was edited after measuring; superseded runs are kept so the
[Decisions Log](../STATUS.md#decisions-log) can be checked against them. [`ARTIFACT.md`](../ARTIFACT.md) maps every
report section to its files; this page is the short version.

## Folders behind the final report and talk

| Claim (talk slide) | Folder |
|---|---|
| FP4 frames 9–24% slower; bottleneck never moves (Q1, slide 3) | `phase_b/2026-11-01-*`, `phase_b/2026-11-02-*`, `phase_b/2026-11-03-*` (stage sweeps); `phase_b/2026-11-15-speedup-evidence/` |
| Break-even width 436–859, model fit and held-out test (slides 4–5) | `phase_b/2026-11-16-fp4-breakeven/` |
| Half bandwidth ×2.40, 43-detector width census, INT8/FP8 break-even (slide 6) | `phase_b/2026-12-09-breakeven-generality/` |
| Packed FP4 convolution, accuracy fixes, fine-tuned weights (slide 7) | `phase_b/2026-11-22-implicit-conv/` |
| Frame times vs production FP16, same-code FP16, INT8 (slide 8) | `phase_b/2026-12-03-iiswc/a4-headless/` (headless reruns), `phase_b/2026-11-25-best-baselines/` |
| Sessions, attribution, model tests | `phase_b/2026-11-24-reviewer-revision/` |
| Same-code FP16 staircase, energy (Backup E), other-GPU predictions (Backup H) | `phase_b/2026-12-02-controlled/` (`score_y.json`, `y4_prediction.json`) |
| Kernel roofline, CUTLASS FP4 (Backups A, D) | `phase_b/2026-12-03-iiswc/a5-kernel/`, `phase_b/2026-12-07-open/` |
| Controllers and the oracle bound (Q3, slide 9) | `phase_c/2026-11-17-controller-evaluation/`, `phase_c/2026-11-22-headroom-bound/` |

## Everything else

| Folder | What it is |
|---|---|
| `phase_0_pilot/` | The September pilot (PointPillars/KITTI, FP16 vs INT8) used for the proposal; its README has the full environment setup |
| `phase_a_setup/` | Setup and validation of every precision tier, dataset manifests, accuracy checks (frame IDs: `2026-10-03-kitti-full/`, `2026-10-04-nuscenes-prepared/`) |
| `phase_b_setup/`, `smoke/` | Instrument checks and smoke tests before the sweeps |
| other `phase_b/` and `phase_c/` folders | Earlier or superseded runs (for example the first fused-FP4 campaign and controller variants), kept for the record |
