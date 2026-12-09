"""Output-width census of LiDAR detector backbones (analysis for the break-even generality, 2026-12-09).

Builds every OpenPCDet KITTI / nuScenes / Waymo model config on the CPU (no weights, no data) and records the
output channels of each convolution or linear layer in the 3D backbone, 2D backbone and point/BEV encoders, which is
the GEMM output width N the break-even model uses. Transposed convolutions are recorded separately: lowered to a GEMM
their N is out_channels x kernel area. Configs that need images or extra data fail to build and are listed as skipped.

  python -m scripts.width_census --output experiments/phase_b/2026-12-09-breakeven-generality/width_census.json
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from easydict import EasyDict
from pcdet.config import cfg_from_yaml_file
from pcdet.models import build_network

ROOT = Path("/opt/OpenPCDet/tools")
CAMERA = ("CaDDN", "multimodal", "bevfusion")  # image backbones, not LiDAR layers
PARTS = ("vfe", "backbone_3d", "map_to_bev_module", "pfe", "backbone_2d")


class Dataset:
    def __init__(self, cfg):
        d = cfg.DATA_CONFIG
        self.class_names = cfg.CLASS_NAMES
        self.point_cloud_range = np.array(d.POINT_CLOUD_RANGE, dtype=np.float32)
        voxel = next((p for p in d.DATA_PROCESSOR if "VOXEL_SIZE" in p), None)  # point-based models have none
        self.voxel_size = np.array(voxel.VOXEL_SIZE if voxel else [0.05, 0.05, 0.1], dtype=np.float32)
        self.grid_size = np.round((self.point_cloud_range[3:] - self.point_cloud_range[:3]) / self.voxel_size).astype(np.int64)
        used = d.POINT_FEATURE_ENCODING.used_feature_list
        self.point_feature_encoder = EasyDict(num_point_features=len(used))
        self.depth_downsample_factor = None
        self.dataset_cfg = d


def widths(model):
    rows = []
    for part in PARTS:
        module = getattr(model, part, None)
        if module is None:
            continue
        for name, layer in module.named_modules():
            kind = type(layer).__name__
            out = getattr(layer, "out_channels", None) or getattr(layer, "out_features", None)
            inp = getattr(layer, "in_channels", None) or getattr(layer, "in_features", None)
            if out is None or not any(t in kind for t in ("Conv", "Linear")):
                continue
            ks = getattr(layer, "kernel_size", 1)
            area = int(np.prod(ks)) if not isinstance(ks, int) else ks ** 2
            rows.append({"part": part, "layer": name, "kind": kind, "out": int(out), "in": int(inp or 0), "area": area,
                         "gemm_n": int(out) * (area if "Transpose" in kind or "Inverse" in kind else 1)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    import os
    os.chdir(ROOT)
    result, skipped = {}, {}
    for path in sorted(Path("cfgs").glob("*_models/*.yaml")):
        if path.parent.name not in ("kitti_models", "nuscenes_models", "waymo_models"):
            continue
        key = f"{path.parent.name}/{path.stem}"
        if any(t in path.stem for t in CAMERA):
            skipped[key] = "uses camera images"
            continue
        try:
            cfg = EasyDict(); cfg.ROOT_DIR = ROOT.parent; cfg.LOCAL_RANK = 0
            cfg_from_yaml_file(str(path), cfg)
            with torch.device("cpu"):
                model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=Dataset(cfg))
            rows = widths(model)
            if rows:
                result[key] = rows
        except Exception as e:  # image, fusion or data-dependent configs
            skipped[key] = f"{type(e).__name__}: {str(e)[:120]}"
    summary = {}
    for key, rows in result.items():
        conv = [r for r in rows if "Transpose" not in r["kind"] and "Inverse" not in r["kind"]]
        summary[key] = {"layers": len(conv), "max_out": max(r["out"] for r in conv) if conv else None,
                        "share_out_le_256": sum(r["out"] <= 256 for r in conv) / max(len(conv), 1),
                        "transposed_gemm_n": sorted({r["gemm_n"] for r in rows if r not in conv})}
    args.output.write_text(json.dumps({"kind": "lidar_width_census", "summary": summary, "layers": result,
                                       "skipped": skipped}, indent=1) + "\n")
    for key, s in summary.items():
        print(f"{key:45s} layers {s['layers']:3d} max {s['max_out']} <=256 {s['share_out_le_256']:.2f} deconv N {s['transposed_gemm_n']}")
    print(len(summary), "built,", len(skipped), "skipped")


if __name__ == "__main__":
    main()
