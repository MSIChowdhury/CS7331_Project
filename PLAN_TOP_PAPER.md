# Plan: from technical report to a top-venue paper (drafted 2026-11-25, not yet approved)

Status: PROPOSAL. Nothing here is registered or run. Each experiment is registered in the `STATUS.md` Decisions Log
(one falsifiable sentence, committed) before it is measured. Anything over 4 h of GPU time, any FIGURES.md change and
the final campaign need Sameer's approval. Docker only; no deep RL; backbone precision stays exogenous.

## 1. The story this plan serves

**Thesis.** In low-bit LiDAR detection on a Blackwell GPU, latency is decided by data movement around the arithmetic,
not by the arithmetic's bit width. It shows at three levels:

| Level | Claim | Evidence we have | Evidence missing |
|---|---|---|---|
| Layer | Packing costs more than FP4 saves below a width crossover | Sec. 3, width model, 36 held-out shapes | The width model failed both later tests (X6) |
| Detector | Integration around the convolutions decides the outcome | E1 (TRT chains tie on CNNs), E1b kernel profile, E2 stages | An all-FP16 best baseline (X1); INT8 (X2) |
| Frame | The dominant stage doesn't move, so control after the backbone recovers almost nothing | A3, oracle bound 1.33% | None |

The packed NVFP4 convolution is the **existence proof**: remove the movement and FP4 wins where the arithmetic is a
large share (DSVT). It is no longer the headline. Proposed title: *"Data Movement, Not Bit Width: Where Low-Bit
LiDAR Detectors Spend Their Time on Blackwell GPUs"* (alternatives in section 5).

**The question a top reviewer asks first, and that the plan must answer:** *"Against the best FP16 and INT8 you can
build, does FP4 buy anything, and at what accuracy?"* X1–X3 answer it in one final measurement campaign.

## 2. Experiments

Codes X1–X7 avoid clashing with the existing A, R, E, P16 and M2 codes. Cost estimates come from `run_e.log`:
- E1 session (3 variants × 50 frames × 4 configs): about 40 min.
- E2 session: about 60 min.
- Full-validation accuracy: 40 s to 15 min per config.
- Fine-tuning of DSVT: about 14 min for the 3-value learning-rate grid.

### X1. An all-FP16 "best FP16" baseline (must)
- **Why.** E1's TRT-chain variant still runs DSVT's attention layers in fused FP4, so it is a hybrid. There is no
  all-FP16 detector with our glue yet.
- **Variant `fp16_best`.** The matched FP16 harness with `fu.configure_f3("fp16")` (fused FP16 glue, exists) plus
  `trt_chain.install` (TRT FP16 chains, exists). Small change in `e2e.py run_measure`: a harness choice per mode.
- **Check first (smoke, 2 frames).** `ic.chain_spec` must find the chains in the matched FP16 harness. For PointPillars
  that harness's blocks may be TRT engines rather than lowered convolutions. If so, use the lowered FP16 family for the
  blocks and note this.
- **Accuracy.** One full-validation run per config. It should equal matched FP16 within noise; that is the correctness
  check.
- **Registered claim (draft).** On DSVT, packed FP4 frame latency is below `fp16_best` (two-level CI upper < 0). The CNN
  configurations are reported only.
- **Outcome → story.**
  - If it holds, "FP4 wins only where arithmetic is a large share" (DSVT).
  - If it fails, FP4 buys nothing over a well-integrated FP16 on this GPU. That is still a clean characterization
    result and fits the thesis. The kernel then becomes "removes FP4's penalty" rather than "beats FP16".

### X2. INT8 baselines with fixed calibration (must)
- **PointPillars, KITTI and nuScenes.**
  - What runs: TensorRT INT8 engines rebuilt from the W3b-ext tuned caches and alphas
    (`2026-11-21-pp-int8-scale-search/README.md`).
  - Accuracy is known: 76.24 Car AP_R11 and 40.89 mAP, against 77.33 and 44.67 for matched FP16.
  - Timing only.
- **SECOND.**
  - What runs: spconv + TRT INT8 blocks (the inventory `int8` entry).
  - Find its full-validation accuracy in `results/csvs/phase_a_*`. If it is missing, run it once. If it collapses
    like PointPillars did, apply the same alpha search (150 training frames, same script) before timing.
- **DSVT.**
  - What runs: no TRT INT8 path exists. Extend `src/pipeline/trt_chain.py` with an INT8 build that uses explicit Q/DQ
    layers, with per-tensor activation scales from the 100 calibration frames (TRT 10 deprecates implicit
    calibration). The attention layers stay in matched FP16 (`fp16_best` glue).
  - Accuracy: one full-validation run. If it collapses, run the alpha search on training frames, time-boxed to one day.
- **Registered claims (draft).**
  - Report-only for latency on all four configurations.
  - One accuracy claim: "after range widening, INT8 is within 1.5 points of matched FP16 on at least 3 of 4".
- **Outcome → story.**
  - If INT8 is as fast as packed FP4 and as accurate, the paper says so: bit width is secondary, which is the thesis.
  - If packed FP4 is faster, the comparison anchors the FP4 contribution.

### X3. Final measurement campaign on two days with locked clocks (must)
- **Why.** The three primary sessions ran on one day, and the drift was large (production DSVT took 23.9 to 27.3 ms).
  Table 5a currently mixes R1 sessions with E1 sessions.
- **One matrix, run interleaved per frame.** It merges X1, X2 and the headline so that every column of the new
  Table 5a comes from the same sessions. Variants:
  - production FP16
  - `fp16_best`
  - INT8 (X2)
  - fused FP4
  - packed FP4 (fine-tuned weights)
  - TRT chains in the FP4 path
- **Clock locking.**
  - Probe once: `nvidia-smi -lgc <f>,<f>` from a container with `--privileged` (or the `cap_add` already in
    `docker-compose.profiling.yml`), never on the host.
  - If the probe fails, keep logged clocks and say so.
  - Lock to the median observed clock (2707–2730 MHz).
- **Size.** 100 frames × 6 variants ≈ 2.7 h per session. Three sessions on day A and three on day B, at least
  24 h apart. That is about 16 h in total, over the 4 h rule, so it needs approval.
- **Analysis.** `score.two_level` over (day, session, frame). Add a day level to `score.py` with a few lines and an
  assert-based self-check.
- **Registered claims.** Re-register A2 and E1 on the new data. The PointPillars/nuScenes claim stays report-only
  unless its sign holds on both days.

### X4. Fine-tuning seeds (must)
- **Why.** Every accuracy number is a single fine-tuning run. The DSVT cost of −0.38 and the selection rule's 3/4
  could be seed noise.
- **Change.** `qat.py` hard-codes `torch.manual_seed(7331)` at line 158. Add `--seed`. Keep the registered
  learning-rate grid and frames so the recipe is unchanged; only the seed varies.
- **Runs.** Seeds 7332–7334 (4 in total with the existing one) × 4 configs. Then full validation and the E4 rule for
  each seed. About 3 h of GPU time.
- **Registered claims (draft).**
  - The DSVT fine-tuned AP is below the unequalized AP on at least 3 of 4 seeds (the cost is real).
  - On the CNN configurations, fine-tuned recovers to within 0.5 points of the original FP4 recipe on all seeds.
  - Report mean ± sd in Table 5b, and the rule's hit rate over 16 (config, seed) cases.
- **Optional, only if X4 shows DSVT is seed-stable.** Add "unequalized" as the DSVT deployment choice, picked by
  the rule only if the rule is fixed. Otherwise leave it as stated.

### X5. Packed FP8 chain kernel: the causal ablation (should; go/no-go after X3)
- **Why.** It separates "the resident packed layout helps" from "FP4 arithmetic helps". It is the cleanest direct
  test of the thesis.
- **Work.**
  - Write an e4m3 variant of `nvfp4_implicit.cu`: the same tiles and the same in-place packed reads. On sm_120a it
    uses the block-scaled `mxf8f6f4` MMA kind, with block-32 scales.
  - Correctness check against the FP32 reference chain, then the 20-shape kernel bench and one 3-session frame
    measurement.
- **Cost.** 2–4 days of engineering. The risk is the MMA layout and scale format.
- **Go/no-go.**
  - Do it if X3 shows packed FP4 beating `fp16_best` only on DSVT. Then packed FP8 versus packed FP4 tells whether
    the DSVT gain is the layout or the bit width.
  - Skip it, and say so as a limitation, if the time budget is short.
- **Registered claim (draft).** Packed FP8 keeps at least 50% of packed FP4's backbone saving over `fp16_best` on DSVT.

### X6. Repair or demote the width model (should)
- **Evidence.** P16 overstates the saving from fewer bytes (crossover 1.25–1.52× off). M2 places the crossover
  wrong near M = 8192.
- **One registered repair attempt.** Fit the packer with separate read and write bandwidth plus a per-row term on the
  existing P16 data, then test on a new held-out sweep (new (M, K) pairs, 3 runs, about 1–2 h).
- **Pass bar.** The same bars as before: median error ≤ 1.25×, crossover within 1.5×, signs right on decided shapes.
- **If it fails,** the paper presents the model as a ranking heuristic ("sign right far from the crossover"). No third
  attempt.

### X7. Kernel-category breakdown for all variants (should, cheap)
- **What.** Rerun `profile_kernels.py` with the X1 and X2 variants added. About 10 min.
- **Why.** It feeds the proposed detector-level figure in section 4.

### Not planned (stated as limitations)
- A second GPU: none available.
- Sparse 3D convolution and attention kernels in packed form: new kernels, out of scope.
- More training data for SECOND's 5.74-point loss: only 250 KITTI training frames are on disk.

## 3. Order, gates and time

| Step | Work | GPU time | Gate |
|---|---|---|---|
| 1 | Engineering: `fp16_best` mode, INT8 Q/DQ in `trt_chain.py`, `qat.py --seed`, day level in `score.py`, clock-lock probe; 2-frame smoke of every variant | under 30 min | none |
| 2 | Register X1, X2, X3 and X4 in STATUS (one commit, before measuring) | none | none |
| 3 | X2 accuracy: SECOND INT8, DSVT INT8 chains, alpha search if needed; `fp16_best` full validation | about 1–3 h | Stop if INT8 DSVT collapses past the one-day time box |
| 4 | X4 seeds, then the E4 rule on each | about 3 h | none |
| 5 | **X3 final campaign, day A** (3 sessions) | about 8 h | **Ask before starting (over 4 h)** |
| 6 | X3 day B (3 sessions, at least 24 h later), then X7 | about 8.5 h | Covered by the same approval |
| 7 | Score; X6 repair attempt | about 2 h | none |
| 8 | X5 go/no-go | 2–4 days if go | **Ask** |
| 9 | Rewrite (section 4) | none | **Ask** for the FIGURES.md amendment |

The critical path without X5 is about 4–5 days of calendar time, mostly unattended GPU time.

## 4. Paper restructuring (after the data)

1. **Abstract and introduction.**
   - Write them around the thesis. Contributions are the three levels plus the kernel as the existence proof.
   - Replace "beats production" with "beats the best FP16 and INT8 we could build on X/4 configurations".
2. **Sections.**
   - 2 Background and setup: add the `fp16_best` and INT8 definitions to "Implementations compared".
   - 3 Layer level: packing versus arithmetic, the width model (repaired or demoted).
   - 4 The packed convolution: unchanged, plus FP8 if X5 runs.
   - 5 Detector level: the new Table 5a (all variants, same sessions), the kernel-category breakdown, the stages.
   - 6 Frame level: A3 and the oracle bound. Condense the autotuner to one paragraph. Its full robustness results
     move to the artifact (decision needed: see section 5).
   - 7 Accuracy: seeds, INT8, and the configuration-specific story.
   - 8 Discussion and limitations.
3. **Proposed FIGURES.md amendment (needs approval).**
   - One new figure: stacked GPU time per frame by kernel category for production, `fp16_best`, INT8 and packed FP4,
     on all four configs (from X7). It shows the thesis directly.
   - Table 6 (control) leaves the main text if the autotuner moves to the artifact.
4. **Related work.**
   - Add deployment-integration work: TensorRT LiDAR deployments, spconv INT8, recent FP4 kernel and quantization
     papers.
   - Every citation is fetched and verified programmatically, never written from memory.
5. **Release.** The final `ARTIFACT.md`, a one-command reproduction script per table, and the checkpoints (done).

## 5. Decisions only Sameer can make

1. **Target venue.** MLSys, ISPASS or IISWC (characterization), or ICRA or IROS (robotics systems). This sets the page
   limit, the framing emphasis and anonymization. Until it is chosen, the report stays venue-neutral, as instructed.
2. **The autotuner.** AGENTS.md makes the tabular Q-learning autotuner committed course scope. For a venue paper it
   would shrink to one paragraph. Keep it in full for the course report and condense it only in the venue version?
3. **Approval of the X3 campaign** (about 16 h of GPU time) and the **X5 go/no-go** after X3.
4. **The title** among: "Data Movement, Not Bit Width: …", or keep the current one.
