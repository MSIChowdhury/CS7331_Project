# R5 — C2 on F3 glue (STATUS 2026-11-20, commit aeace94)

Traces `../2026-11-21-f3-cotenant-traces/` (`TIERS=fp4 GLUE=f3 scripts/run_cotenant_traces.sh`, same co-tenant,
~600 GEMM/s). `transfer/`: `scripts/run_transfer.py` with the R1 source on those traces. `headroom.py` → `headroom.txt`.

| FP4 (F3) | best eligible static | per-frame oracle | headroom |
|---|---|---|---|
| idle, 500 test frames | cpu@0.5 7.68 ms | 7.67 | 0.20% |
| idle, same 100 frames | cpu@0.5 7.62 | 7.60 | 0.34% |
| co-tenant | cpu@0.5 36.36 | 36.26 | 0.29% |

R5 holds: headroom < 1%, 0 lookup and 0 deadline violations in 20 policy runs (fixed +0.54%, rule +0.56%, table Q and
kernel Q +1.20% vs the best static).
