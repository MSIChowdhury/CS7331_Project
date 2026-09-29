"""Download and strictly validate the published OpenPCDet nuScenes PointPillar checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import gdown
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network

SOURCE_ID = "1p-501mTWsq0G9RzroTWSXreIMyTUUpBM"
EXPECTED_SHA256 = "0d241edcfc089a1d1901c2747ea9cb8cb3eec80c9e86a551727ac526e063e77d"
COMMIT = "233f849829b6ac19afb8af8837a0246890908755"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/pointpillar_nuscenes.pth"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint, output = args.checkpoint.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        temporary = checkpoint.with_suffix(".download")
        gdown.download(id=SOURCE_ID, output=str(temporary), quiet=False)
        temporary.replace(checkpoint)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError("Checkpoint does not match the verified official artifact")
    config = Path("/opt/OpenPCDet/tools/cfgs/nuscenes_models/cbgs_pp_multihead.yaml")
    os.chdir("/opt/OpenPCDet/tools")
    cfg_from_yaml_file(str(config), cfg)
    dataset = DatasetTemplate(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False,
                              root_path=Path("/workspace/data/nuscenes"))
    model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), dataset)
    # Official upstream checkpoint, not an arbitrary supplied pickle.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"], strict=True)
    record = dict(pipeline="pointpillars", dataset="nuscenes",
        checkpoint=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        bytes=checkpoint.stat().st_size, strict_state_load="passed",
        source=f"https://drive.google.com/file/d/{SOURCE_ID}/view",
        config=str(config), config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        openpcdet_commit=COMMIT, inference="not run: dataset required",
        caveat="MultiHead variant changes head and input features relative to KITTI; not a sensor-only control.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(record, indent=2))

if __name__ == "__main__":
    main()
