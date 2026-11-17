# Controller speed fixes (2026-11-17)

Sameer: "Do the speed fixes and your recommended steps". `scripts/controller_speed.py` on the committed PP KITTI
traces (test role, 500 frames, 5 seeds x 5 tiers), hyperparameters as chosen on validation in
`../2026-11-17-controller-evaluation` (sigma 1.0, k 25, epsilon 0.02), Docker `bmq:sparse-int8`, pinned to one core.
`speed.csv` holds every row (`run/speed.json` local, as *.json is not committed); `run.log` the console.

| Variant | Frame time (ms) | Decision (ms) | Update (ms) | Inline overhead (ms) | p99 overhead (ms) | Overlapped, other core | Overlapped, same core |
|---|---|---|---|---|---|---|---|
| Kernel TQL (as in T3) | 7.890 | 0.139 | 0.166 | 0.304 | 0.492 | 0.000 | 0.001 |
| Fast kernel TQL (same decisions) | 7.890 | 0.047 | 0.135 | 0.181 | 0.516 | 0.002 | 0.004 |
| Fast kernel TQL, gamma = 0 | 7.867 | 0.139 | 0.002 | 0.142 | 0.276 | 0.000 | 0.000 |
| Compiled grid, frozen | 7.873 | 0.005 | 0 | 0.005 | 0.007 | 0.000 | 0.000 |
| Fixed CPU@0.5 (T3) | 7.826 | | | 0 | | | |

- Fast kernel TQL makes the same decision as kernel TQL on all 12,500 test frames (0 mismatches; also a unit test
  with FIFO overwrites, `tests/test_controllers.py`), at 0.181 instead of 0.304 ms per frame (1.7x).
- Running the decision and update while the frame's pre-NMS work runs (another core) or while the GPU backbone runs
  (same core) hides almost all of it: at most 0.004 ms per frame stays on the critical path (modelled from the
  traces, not measured in a running pipeline).
- The compiled grid (12 bins per continuous feature, built in 5.5-5.7 s per seed) decides in 5 microseconds with a
  7 microsecond p99, 60x faster than kernel TQL, with a similar policy (41% vs 43% of frames at threshold 0.3).
- Speed does not create headroom: on frame time alone the learners stay 0.041-0.064 ms slower than the fixed policy,
  because they choose the 0.3 threshold that the reward does not value. With the grid, the total gap falls from
  +0.364 to +0.052 ms per frame.
