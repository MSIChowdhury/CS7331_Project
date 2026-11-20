# C2 — controller headroom under GPU co-tenancy, 2026-11-19

Claims pre-declared in STATUS.md (commit 61868ab). Traces: `experiments/phase_c/2026-11-19-cotenant-traces/`
(`scripts/run_cotenant_traces.sh`: PP KITTI controller_test, first 100 frames, FP16 and FP4, core 2, while a second
container pinned to cores 8-15 looped 4096² FP16 GEMMs, 540–700 GEMM/s per `cotenant.log`; both runs exit 0).
`transfer/`: `python -m scripts.run_transfer` on those traces (idle-trained source controllers, 5 seeds).
`headroom.py` → `headroom.txt`: idle baseline from `2026-11-16-controller-traces` on the same 100 frames.

| Tier | Condition | best eligible static | per-frame oracle | headroom |
|---|---|---|---|---|
| FP16 | idle | cpu@0.5 6.85 ms | 6.82 | 0.36% |
| FP16 | co-tenant | cpu@0.5 35.70 | 35.51 | 0.53% |
| FP4 | idle | cpu@0.5 11.60 | 11.55 | 0.44% |
| FP4 | co-tenant | cpu@0.5 44.18 | 44.16 | 0.06% |

C2a falsified: contention inflates frames 5.2× (FP16) and 3.8× (FP4) but leaves the ranking of NMS settings
unchanged (cpu@0.5 still best, spreads stay under 2%), so per-frame headroom stays under 1%. C2b holds: 0 lookup and
0 deadline violations in 40 policy runs; worst p95 46.0 ms against the 100 ms deadline. Policy means: fixed/rule equal
the best static; table Q +0.84% (FP16) / +0.56% (FP4); kernel Q +0.42% / +0.34%. Held-out accuracy was not re-scored:
the knobs do not change with contention, and C2b is defined on the lookup. Per the pre-declared condition (deadline
misses or C2a holding), real-time replay is not built.
