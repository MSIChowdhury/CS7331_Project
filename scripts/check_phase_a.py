"""Phase A readiness audit. No benchmark results or privilege changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

def command(argv, timeout=90):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return {"status": "passed" if p.returncode == 0 else "blocked",
                "command": argv, "returncode": p.returncode,
                "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "blocked", "command": argv, "error": str(exc)}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_manifest(manifest, root, checkpoint):
    errors = []
    ev, cal = manifest["evaluation_ids"], manifest["calibration_ids"]
    if len(set(ev)) != len(ev) or len(set(cal)) != len(cal) or set(ev) & set(cal):
        errors.append("duplicate or overlapping frame IDs")
    for item in manifest["files"]:
        path = root / item["path"]
        if not path.is_file() or sha(path) != item["sha256"]:
            errors.append(str(path))
    if not checkpoint.is_file() or sha(checkpoint) != manifest["checkpoint"]["sha256"]:
        errors.append(str(checkpoint))
    return {"status": "passed" if not errors else "blocked", "errors": errors,
            "evaluation_frames": len(ev), "calibration_frames": len(cal),
            "verified_files": len(manifest["files"]) - sum(str(root / x["path"]) in errors for x in manifest["files"]),
            "scope": "pilot subset only; not full validation readiness"}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kitti", type=Path, default=Path("data/kitti"))
    parser.add_argument("--nuscenes", type=Path, default=Path("data/nuscenes"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "phase": "A", "kind": "readiness_only", "phase_b_ready": False}
    report["environment"] = command([sys.executable, "scripts/check_phase0_environment.py"])
    affinity = sorted(os.sched_getaffinity(0))
    report["cpu_affinity"] = affinity
    report["perf"] = command(["taskset", "-c", str(affinity[0]), "perf", "stat",
        "-e", "cycles,instructions,cache-misses,cache-references,LLC-load-misses",
        sys.executable, "-c", "sum(i*i for i in range(100000))"])
    report["topology"] = command(["hwloc-ls", "--of", "console"])
    report["ncu"] = command(["ncu", "--target-processes", "all", "--launch-count", "1",
        "--metrics", "sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed",
        sys.executable, "-c",
        "import torch; x=torch.ones(64,64,device='cuda'); y=x@x; torch.cuda.synchronize()"], 120)
    # Class symlinks may dangle in Docker: inspect both supported mount layouts.
    rapl = []
    for root in (Path("/sys/class/powercap"), Path("/sys/devices/virtual/powercap"), Path("/host-powercap")):
        if root.exists():
            for path in root.glob("**/energy_uj"):
                try:
                    rapl.append({"path": str(path), "energy_uj": int(path.read_text()),
                                 "name": (path.parent / "name").read_text().strip()})
                except (OSError, ValueError) as exc:
                    rapl.append({"path": str(path), "error": str(exc)})
    report["rapl"] = {"status": "passed" if any("energy_uj" in x for x in rapl) else "blocked",
                      "readings": rapl, "note": "access probe only; no idle-subtracted energy result"}
    import pynvml
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        values = {}
        for name, fn in (("power_mw", pynvml.nvmlDeviceGetPowerUsage),
                         ("total_energy_mj", pynvml.nvmlDeviceGetTotalEnergyConsumption)):
            try:
                values[name] = {"status": "passed", "value": fn(handle)}
            except pynvml.NVMLError as exc:
                values[name] = {"status": "blocked", "error": str(exc)}
        report["nvml"] = values
        pynvml.nvmlShutdown()
    except pynvml.NVMLError as exc:
        report["nvml"] = {"status": "blocked", "error": str(exc)}
    manifest = json.loads(Path("experiments/phase_0_pilot/data_manifest.json").read_text())
    report["pilot_provenance"] = verify_manifest(manifest, args.kitti, Path("weights/pointpillar.pth"))
    report["datasets"] = {
        "kitti": {"root": str(args.kitti), "lidar_files": len(list(args.kitti.glob("training/velodyne/*.bin"))),
                  "official_val_split_present": (args.kitti/"ImageSets/val.txt").is_file()},
        "nuscenes": {"root": str(args.nuscenes), "exists": args.nuscenes.is_dir(),
                     "sample_tables": [str(p) for p in args.nuscenes.glob("*/sample.json")]}}
    import yaml
    configs = []
    for path in sorted(Path("/opt/OpenPCDet/tools/cfgs").glob("*_models/*.yaml")):
        cfg = yaml.safe_load(path.read_text())
        model = cfg.get("MODEL", {})
        if model.get("NAME") in ("PointPillar", "CenterPoint", "SECONDNet") or "DSVT" in str(model):
            configs.append({"path": str(path), "sha256": sha(path),
                "model": model.get("NAME"), "backbone_3d": model.get("BACKBONE_3D", {}).get("NAME"),
                "head": model.get("DENSE_HEAD", {}).get("NAME")})
    report["upstream_configs"] = configs
    report["openpcdet_commit"] = command(["git", "-C", "/opt/OpenPCDet", "rev-parse", "HEAD"])
    import tensorrt as trt
    report["precision"] = {"tensorrt": trt.__version__,
        "api_types": {name: hasattr(trt, name) for name in ("float16", "bfloat16", "fp8", "int8", "fp4", "int4")},
        "native_backbone_support": "FP16/INT8 pilot evidence only; remaining tiers unverified. API presence is not kernel support."}
    if report["pilot_provenance"]["status"] == "passed":
        report["pointpillars_kitti_smoke"] = command([sys.executable, "scripts/smoke_phase_a.py", "--root", str(args.kitti)], 120)
    else:
        report["pointpillars_kitti_smoke"] = {"status": "blocked", "reason": "provenance failed"}
    (args.output / "readiness.json").write_text(json.dumps(report, indent=2)+"\n")
    checks = ("environment", "perf", "ncu", "rapl", "pilot_provenance", "pointpillars_kitti_smoke")
    lines = ["# Phase A readiness", "", "Setup evidence only; Phase B is not ready.", "",
             "| Check | Status |", "|---|---|"]
    lines += [f"| {key} | {report[key]['status']} |" for key in checks]
    lines += ["", "Full details and command outputs: [readiness.json](readiness.json).",
              "Remaining configuration/checkpoint and dataset work: [SOURCES.md](../SOURCES.md)."]
    (args.output/"README.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({key: report[key]["status"] for key in checks}, indent=2))

if __name__ == "__main__":
    main()
