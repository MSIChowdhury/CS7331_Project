"""Y5 (registered 2026-12-02): pick the lowest selection loss over the widened 5-value lr grid (old 3e-5/1e-4/3e-4 runs
plus the new 1e-3/3e-3 runs), same rule as A7/X2b, no validation data. CPU only.
Writes y5_select.json and prints one line per winner that needs a new accuracy run:
  fp4 <qat-dir> <config>     or     int8 <config>
  python experiments/phase_b/2026-12-02-controlled/y5_select.py"""
import json
from pathlib import Path

HERE = Path(__file__).parent
IMPL = HERE.parent / "2026-11-22-implicit-conv"
BEST = HERE.parent / "2026-11-25-best-baselines"
CONFIGS = ("pointpillars_kitti", "second_kitti", "pointpillars_nuscenes", "dsvt_kitti")


def main():
    out, jobs = {"fp4": {}, "int8": {}}, []
    for seed in (7331, 7332, 7333, 7334):
        old_dir = "qat" if seed == 7331 else f"qat-seed{seed}"
        for c in CONFIGS:
            old = json.loads((IMPL / old_dir / c / "summary.json").read_text())
            new = json.loads((IMPL / f"qat-hi-s{seed}" / c / "summary.json").read_text())
            grid = {**{k: v["selection_loss"] for k, v in old["runs"].items()}, **{k: v["selection_loss"] for k, v in new["runs"].items()}}
            lr = min(grid, key=grid.get)
            win = f"qat-hi-s{seed}" if lr in new["runs"] else old_dir
            out["fp4"].setdefault(str(seed), {})[c] = {"grid": grid, "picked_lr": lr, "qat_dir": win, "changed": win != old_dir}
            if win != old_dir:
                jobs.append(f"fp4 {win} {c}")
    for c in CONFIGS:
        old = json.loads((BEST / "int8" / f"{c}-ft.json").read_text())
        new = json.loads((BEST / "int8" / f"{c}-ft-y5hi.json").read_text())
        changed = new["picked_selection_loss"] < old["picked_selection_loss"]
        out["int8"][c] = {"old": [old["picked_calibrator"], old["picked_lr"], old["picked_selection_loss"]],
                          "new": [new["picked_calibrator"], new["picked_lr"], new["picked_selection_loss"]], "changed": changed}
        if changed:
            jobs.append(f"int8 {c}")
    n = sum(v["changed"] for s in out["fp4"].values() for v in s.values())
    out["summary"] = {"fp4_changed": n, "fp4_runs": 16, "int8_changed": sum(v["changed"] for v in out["int8"].values())}
    (HERE / "y5_select.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(jobs))


if __name__ == "__main__":
    main()
