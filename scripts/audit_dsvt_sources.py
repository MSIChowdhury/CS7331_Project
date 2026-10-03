"""Audit public DSVT/KITTI sources and validate one pinned config. No training."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import requests

def digest(data):
    return hashlib.sha256(data).hexdigest()

def fetch(url):
    response = requests.get(url, timeout=45)
    response.raise_for_status()
    return response

def box_listing(url):
    response = fetch(url)
    match = re.search(r"Box\.postStreamData\s*=\s*", response.text)
    if not match:
        raise ValueError("Public Box listing missing; do not infer empty folder")
    data = json.JSONDecoder().raw_decode(response.text[match.end():])[0]
    folder = data["/app-api/enduserapp/shared-folder"]
    # Retain public item metadata only, never session/config tokens.
    if folder.get("pageCount") != 1 or folder.get("pageNumber") != 1:
        raise ValueError("Public Box listing paginated; no complete checkpoint conclusion")
    items = [{key: item[key] for key in ("id", "typedID", "name", "type") if key in item}
             for item in folder["items"]]
    return {"url": url, "response_sha256": digest(response.content), "items": items,
            "pageCount": folder["pageCount"], "pageNumber": folder["pageNumber"]}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "kind": "dsvt_kitti_source_audit", "phase": "A", "phase_b_ready": False,
              "checkpoint_status": "unresolved", "training": "none",
              "accuracy": "not evaluated", "latency": "not benchmarked", "repositories": [],
              "issues": [], "errors": []}
    try:
        for repo in ("Haiyang-W/DSVT", "happinesslz/LION", "cxy1997/DiffuBox"):
            base = "https://api.github.com/repos/" + repo
            branch = fetch(base).json()["default_branch"]
            commit = fetch(base + "/commits/" + branch).json()["sha"]
            tree = fetch(base + "/git/trees/" + commit + "?recursive=1").json()
            readme = fetch("https://raw.githubusercontent.com/" + repo + "/" + commit + "/README.md")
            paths = [item["path"] for item in tree["tree"]]
            report["repositories"].append({
                "repository": repo, "commit": commit, "tree_truncated": tree.get("truncated"),
                "readme_url": "https://github.com/" + repo + "/blob/" + commit + "/README.md",
                "readme_sha256": digest(readme.content),
                "dsvt_kitti_configs": [path for path in paths if "dsvt" in path.lower()
                                      and "kitti" in path.lower() and path.endswith(".yaml")],
                "weight_paths": [path for path in paths if path.endswith((".pth", ".pt", ".ckpt"))],
                "checkpoint_links": re.findall(r"\[[^\]]*(?:checkpoint|model|download)[^\]]*\]\(([^)]+)\)",
                                               readme.text, flags=re.I),
            })
        for number in (44, 64, 79, 85):
            base = "https://api.github.com/repos/Haiyang-W/DSVT/issues/" + str(number)
            issue = fetch(base).json()
            comments = fetch(base + "/comments?per_page=100").json()
            if len(comments) != issue["comments"]:
                raise ValueError("Incomplete issue comments: " + str(number))
            report["issues"].append({
                "url": issue["html_url"], "title": issue["title"], "state": issue["state"],
                "updated_at": issue["updated_at"], "comment_count": len(comments),
                "body_sha256": digest((issue.get("body") or "").encode()),
                "comments": [{"url": item["html_url"], "updated_at": item["updated_at"],
                              "body_sha256": digest(item["body"].encode()),
                              "links": re.findall(r"https?://[^\s<>\)]+", item["body"])}
                             for item in comments],
            })
        share = "https://cornell.box.com/s/cqa3c6q16avtzc2lmyx94lm3xynwn5wd"
        report["diffubox_public_checkpoint_listing"] = box_listing(share + "/folder/310774203652")
        repo = next(item for item in report["repositories"] if item["repository"] == "happinesslz/LION")
        config_paths = ("tools/cfgs/kitti_models/second_with_DSVT_pillar.yaml",
                        "tools/cfgs/dataset_configs/kitti_dataset.yaml")
        report["candidate_files"] = []
        for path in config_paths:
            url = "https://raw.githubusercontent.com/happinesslz/LION/" + repo["commit"] + "/" + path
            response = fetch(url)
            destination = output / path.removeprefix("tools/")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(response.content)
            report["candidate_files"].append({"path": str(destination.relative_to(output)),
                                              "url": url, "sha256": digest(response.content)})
        from easydict import EasyDict
        from pcdet.config import cfg_from_yaml_file
        from pcdet.datasets import DatasetTemplate
        from pcdet.models import build_network
        import torch
        report["environment"] = {
            "torch": torch.__version__,
            "openpcdet_commit": subprocess.check_output(
                ["git", "-C", "/opt/OpenPCDet", "rev-parse", "HEAD"], text=True).strip(),
            "installed_dsvt_sha256": digest(Path(
                __import__("pcdet.models.backbones_3d.dsvt", fromlist=["DSVT"]).__file__).read_bytes()),
        }
        root = Path("data/kitti").resolve()
        previous = Path.cwd()
        try:
            os.chdir(output)
            cfg = cfg_from_yaml_file("cfgs/kitti_models/second_with_DSVT_pillar.yaml", EasyDict())
        finally:
            os.chdir(previous)
        torch.manual_seed(7331)
        dataset = DatasetTemplate(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False, root_path=root)
        model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
        report["candidate_construction"] = {
            "status": "passed", "model": cfg.MODEL.NAME, "backbone_3d": cfg.MODEL.BACKBONE_3D.NAME,
            "head": cfg.MODEL.DENSE_HEAD.NAME, "classes": list(cfg.CLASS_NAMES),
            "grid_size": dataset.grid_size.tolist(), "parameter_count": sum(p.numel() for p in model.parameters()),
            "epochs_in_candidate": cfg.OPTIMIZATION.NUM_EPOCHS,
            "batch_size_in_candidate": cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU,
            "gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
            "weight_loading": "none; architecture construction only",
            "forward_inference": "not run",
            "scope": "Construction does not verify checkpoint compatibility, training, accuracy or precision.",
        }
    except Exception as exc:
        report["errors"].append({"type": type(exc).__name__, "message": str(exc)})
    report["training_budget_if_needed"] = {
        "candidate_only": True, "official_train_frames": 3712, "epochs": 80,
        "single_gpu_batch_size": 4, "optimizer_steps": 74240,
        "gpu_hours_formula": "74240 * measured_training_step_seconds / 3600, plus validation/setup/reruns",
        "training_step_seconds": None, "memory_fit_on_16GB": "unverified",
        "note": "This is not a measured training estimate or authorization to train. "
                "The existing 85-hour proposal budget excludes detector training.",
    }
    report["conclusion"] = ("No compatible trained DSVT/KITTI checkpoint was verified in the checked sources. "
                            "Public configuration leads are preserved. This search is not proof none exists.")
    (output / "source_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(output), "checkpoint_status": report["checkpoint_status"],
                      "candidate_construction": report.get("candidate_construction"),
                      "errors": report["errors"]}, indent=2))
    if report["errors"]:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
