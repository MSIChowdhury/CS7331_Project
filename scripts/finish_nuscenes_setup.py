"""Continue the authorized data preparation and native baseline after download finishes."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path("data/nuscenes")
PREP=Path("experiments/phase_a_setup/2026-10-04-nuscenes-prepared")
EVAL=Path("experiments/phase_a_setup/2026-10-04-nuscenes-fp16-evaluated")
INVENTORY=Path("experiments/phase_a_setup/2026-10-04-nuscenes-validated-inventory")

def main():
    progress=ROOT/"setup_progress.json"
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"waiting_for_download",
            "authorized_by":"User: Implement the next phase; user: I want you to download it",
            "phase_b_measurements":"Not launched; remaining precision prerequisites must pass"}
    def save():
        record["updated_utc"]=datetime.now(timezone.utc).isoformat()
        temp=progress.with_suffix(".tmp");temp.write_text(json.dumps(record,indent=2)+"\n");temp.replace(progress)
    ROOT.mkdir(parents=True,exist_ok=True);save()
    deadline=time.monotonic()+4*3600
    try:
        while True:
            path=ROOT/"download_manifest.json"
            download=json.loads(path.read_text()) if path.exists() else {}
            if download.get("status")=="completed":break
            if download.get("status")=="blocked":raise RuntimeError("Dataset download blocked: "+str(download.get("error")))
            if time.monotonic()>=deadline:raise TimeoutError("Stopped waiting for download after four hours; raw partials are resumable")
            time.sleep(15)
        jobs=[
            ("preparing",["-m","scripts.prepare_nuscenes_study","--output",str(PREP)]),
            ("evaluating",["-m","scripts.evaluate_nuscenes_baseline","--manifest",str(PREP/"data_manifest.json"),"--output",str(EVAL)]),
            ("rendering",["-m","scripts.render_phase_a_baseline",
                "--accuracy","experiments/phase_a_setup/2026-10-03-pp-kitti-fp16-evaluated/accuracy.json",
                "--second-accuracy","experiments/phase_a_setup/2026-10-04-second-kitti-fp16-evaluated/accuracy.json",
                "--dsvt-accuracy","experiments/phase_a_setup/2026-10-04-dsvt-kitti-fp16-evaluated/accuracy.json",
                "--dsvt-reference","experiments/phase_a_setup/2026-10-04-dsvt-validated-inventory/published_reference_review.json",
                "--nuscenes-accuracy",str(EVAL/"accuracy.json")]),
            ("inventory",["-m","scripts.inventory_phase_a","--output",str(INVENTORY),
                "--study-manifest","experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json",
                "--nuscenes-manifest",str(PREP/"data_manifest.json"),
                "--phase-b-authorization","experiments/phase_b_setup/2026-10-04-implementation/authorization.json",
                "--native-precision-evidence","experiments/phase_a_setup/2026-10-04-dsvt-bf16/precision.json",
                "--native-precision-evidence","experiments/phase_a_setup/2026-10-04-second-bf16/precision.json",
                "--precision-evidence","experiments/phase_a_setup/2026-10-03-bf16-final/precision.json",
                "--precision-evidence","experiments/phase_a_setup/2026-10-03-fp8-strong/precision.json",
                "--accuracy-evidence","experiments/phase_a_setup/2026-10-03-pp-kitti-fp16-evaluated/accuracy.json",
                "--accuracy-evidence","experiments/phase_a_setup/2026-10-04-second-kitti-fp16-evaluated/accuracy.json",
                "--accuracy-evidence","experiments/phase_a_setup/2026-10-04-dsvt-kitti-fp16-evaluated/accuracy.json",
                "--accuracy-evidence",str(EVAL/"accuracy.json")])
        ]
        with (ROOT/"setup.log").open("a") as log:
            for stage,args in jobs:
                record.update(status=stage,command=[sys.executable,*args]);save()
                result=subprocess.run([sys.executable,*args],stdout=log,stderr=subprocess.STDOUT,timeout=3.9*3600)
                if result.returncode:raise RuntimeError(stage+" failed; evidence and setup.log preserved")
        record.update(status="completed",baseline_accuracy=str(EVAL/"accuracy.json"),
                      inventory=str(INVENTORY/"inventory.json"),finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)})
        raise
    finally:save()

if __name__=="__main__":
    main()
