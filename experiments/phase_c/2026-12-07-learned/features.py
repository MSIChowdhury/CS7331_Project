"""L1-L3 (STATUS 2026-12-07, pre-registered): cheap per-frame scene features from the raw KITTI point cloud, computable
before preprocessing, and their extraction time (CPU core 2, one thread; file reading excluded, the pipeline reads
the points anyway). Frames: every frame in the PP KITTI controller traces, the SECOND/DSVT transfer-target traces and
the clean point-budget traces. bmq:latest.  python experiments/phase_c/2026-12-07-learned/features.py -> features.json"""
import csv
import json
import os
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
VELO = Path("data/kitti/training/velodyne")
RANGE = (0.0, -39.68, -3.0, 69.12, 39.68, 1.0)  # PointPillars KITTI POINT_CLOUD_RANGE
TRACE_DIRS = [Path("experiments/phase_c/2026-11-21-f3-controller-inputs/traces"),
              Path("experiments/phase_c/2026-11-21-f3-transfer-targets/second_kitti"),
              Path("experiments/phase_c/2026-11-21-f3-transfer-targets/dsvt_kitti"),
              Path("experiments/phase_c/2026-12-07-point-budget-clean/traces")]
NAMES = ["log_points", "in_range", "pillars", "above_ground", "within_30m"]


def features(p):
    x0, y0, z0, x1, y1, z1 = RANGE
    m = (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1) & (p[:, 2] >= z0) & (p[:, 2] < z1)
    q = p[m]
    cells = np.unique(((q[:, 0] - x0) / 0.16).astype(np.int32) * 1000 + ((q[:, 1] - y0) / 0.16).astype(np.int32))
    return [float(np.log(len(p))), float(len(q)), float(len(cells)), float((q[:, 2] > -1.4).sum()), float((q[:, 0] < 30).sum())]


def main():
    os.sched_setaffinity(0, {2})
    frames = set()
    for d in TRACE_DIRS:
        for f in d.glob("*/results.csv"):
            frames |= {r["frame_id"] for r in csv.DictReader(f.open())}
    out, ms = {}, []
    for fid in sorted(frames):
        p = np.fromfile(VELO / f"{fid}.bin", dtype=np.float32).reshape(-1, 4)
        features(p)  # warm
        t = time.perf_counter(); v = features(p); ms.append(1e3 * (time.perf_counter() - t))
        out[fid] = v
    rec = {"names": NAMES, "range": RANGE, "frames": out, "extract_ms_median": float(np.median(ms)),
           "extract_ms_p95": float(np.percentile(ms, 95)), "n": len(out)}
    (HERE / "features.json").write_text(json.dumps(rec) + "\n")
    print({k: rec[k] for k in ("n", "extract_ms_median", "extract_ms_p95")})


if __name__ == "__main__":
    main()
