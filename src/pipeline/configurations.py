"""Pinned model artifacts for the four committed BMQ controls."""
from pathlib import Path
from src.data.kitti_manifest import sha256

OPENPCDET_COMMIT = "233f849829b6ac19afb8af8837a0246890908755"
PRECISIONS = ("fp16", "bf16", "fp8", "int8", "fp4", "int4")
CONFIGURATIONS = (
    {"id": "pointpillars_kitti", "pipeline": "pointpillars", "dataset": "kitti",
     "config": "kitti_models/pointpillar.yaml",
     "config_sha256": "170a9ffe76cfd8509d1044cfbcf1cbd44c5d320fda81bf0089a8d5efaf1c91c8",
     "dataset_config": "kitti_dataset.yaml",
     "checkpoint": "pointpillar.pth",
     "checkpoint_sha256": "4c83fc0fa02575b9b3e9dec676f698e7a70bb5a795e89f91df8a96b916fa19e2",
     "backbone_modules": ["backbone_2d"]},
    {"id": "second_kitti", "pipeline": "second", "dataset": "kitti",
     "config": "kitti_models/second.yaml",
     "config_sha256": "a75a0c3e41d659f834ffa3b356f5ca5d6613d7d73b0d735286985e44eb55a6f2",
     "dataset_config": "kitti_dataset.yaml",
     "checkpoint": "second_kitti.pth",
     "checkpoint_sha256": "33e337b9ad2c2efad974f4827045551ffad272c7df3de8d44bee174f7e2d5136",
     "backbone_modules": ["backbone_3d", "backbone_2d"]},
    {"id": "pointpillars_nuscenes", "pipeline": "pointpillars", "dataset": "nuscenes",
     "config": "nuscenes_models/cbgs_pp_multihead.yaml",
     "config_sha256": "1f628098208d1619d9373ab8ff90904a4e3582227d5676ea9ef5a94530848dad",
     "dataset_config": "nuscenes_dataset.yaml",
     "checkpoint": "pointpillar_nuscenes.pth",
     "checkpoint_sha256": "0d241edcfc089a1d1901c2747ea9cb8cb3eec80c9e86a551727ac526e063e77d",
     "backbone_modules": ["backbone_2d"]},
    {"id": "dsvt_kitti", "pipeline": "dsvt", "dataset": "kitti",
     "config_root": "experiments/phase_a_setup/2026-10-03-dsvt-reviewed/cfgs",
     "config": "kitti_models/second_with_DSVT_pillar.yaml",
     "config_sha256": "cba17b6041a6bd73f52eb9f37862425be3c3ba08785ebcb839dde7b31901b080",
     "dataset_config": "kitti_dataset.yaml",
     "dataset_config_sha256": "614f737cc14fbcd0f78bde62a0b1c828b5581d0fac3c8199f56a187816406985",
     "checkpoint": "dsvt_kitti/checkpoint_epoch_80.pth",
     "checkpoint_sha256": "2cc65acdc759a7932f4998120796fadf5880f64f92afc4b63ad9ae314aa66533",
     "backbone_modules": ["backbone_3d", "backbone_2d"],
     "checkpoint_origin": "Self-trained fixed epoch 80; original batch-4 recipe uses microbatch 2/accumulation 2"},
)
DATASET_CONFIG_HASHES = {
    "kitti_dataset.yaml": "a6c44a7b0f15b94e135946cecbd8b5541906a69d37811705e9884a411e7b1797",
    "nuscenes_dataset.yaml": "a9a561d3da8a05e0537da55c15817b19dd5ff60c968a562d9475bc71094e1036",
}


def check_artifact(path, expected):
    path = Path(path)
    if expected is None:
        return {"status": "blocked", "path": str(path), "reason": "No verified hash pinned"}
    if not path.is_file():
        return {"status": "blocked", "path": str(path), "reason": "Missing artifact"}
    actual = sha256(path)
    return {"status": "passed" if actual == expected else "blocked",
            "path": str(path), "expected_sha256": expected, "actual_sha256": actual}
