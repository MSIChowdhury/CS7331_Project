"""Reject training leakage and verify optimizer/schedule continuation after resume."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest
from scripts import train_dsvt_kitti as trainer
from scripts.prepare_dsvt_training import KINDS

def test_full_training_verification_rejects_leakage_and_corruption(tmp_path, monkeypatch):
    frames = ["000001", "000002", "000003", "000004"]
    monkeypatch.setattr(trainer, "official_splits", lambda directory: {"train": frames, "val": ["000005"]})
    config = tmp_path / "config.yaml"
    config.write_text("pinned config")
    records = []
    for frame in frames:
        for kind, ext in KINDS.items():
            relative = f"training/{kind}/{frame}.{ext}"
            path = tmp_path / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((kind + frame).encode())
            records.append({"path": relative, "sha256": trainer.sha(path)})
    planes = []
    for frame in frames:
        path = tmp_path / "training/planes" / (frame + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"verified plane")
        planes.append({"frame": frame, "sha256": trainer.sha(path)})
    recipe = {"config_sha256": trainer.sha(config), "road_planes": planes,
              "groundtruth_objects": {"Car": 1, "Pedestrian": 1, "Cyclist": 1}}
    for filename, key in (("kitti_infos_train.pkl", "infos_sha256"),
                           ("kitti_dbinfos_train.pkl", "dbinfos_sha256")):
        (tmp_path / filename).write_bytes(b"prepared")
        recipe[key] = trainer.sha(tmp_path / filename)
    manifest = {"status": "ready", "root": str(tmp_path), "training_validation_disjoint": True,
                "train_frames": frames, "recipe": recipe, "files": records}
    assert trainer.verify_dataset(manifest, config)[1] == frames
    leaked = copy.deepcopy(manifest); leaked["train_frames"][-1] = "000005"
    with pytest.raises(ValueError, match="split differs"):
        trainer.verify_dataset(leaked, config)
    duplicated = copy.deepcopy(manifest); duplicated["files"][-1] = duplicated["files"][0]
    with pytest.raises(ValueError, match="missing, duplicate or extra"):
        trainer.verify_dataset(duplicated, config)
    (tmp_path / records[0]["path"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Training input changed"):
        trainer.verify_dataset(manifest, config)

def test_resume_rejects_wrong_recipe_or_partial_epoch():
    identity = {"recipe": "frozen"}
    checkpoint = {"training_identity": identity, "epoch": 1, "it": 928}
    assert trainer.validate_resume(checkpoint, identity, 928, 80) == (1, 928)
    with pytest.raises(ValueError, match="identity differs"):
        trainer.validate_resume(checkpoint, {"recipe": "changed"}, 928, 80)
    with pytest.raises(ValueError, match="epoch boundary"):
        trainer.validate_resume({**checkpoint, "it": 927}, identity, 928, 80)

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_saved_optimizer_and_onecycle_resume_match_next_update(tmp_path, device):
    import torch
    from easydict import EasyDict
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA resume check requires Docker --gpus all")
    sys.path.insert(0, "/opt/OpenPCDet/tools")
    from train_utils.optimization import build_optimizer, build_scheduler
    cfg = EasyDict(OPTIMIZER="adam_onecycle", LR=.003, WEIGHT_DECAY=.01,
                   MOMS=[.95,.85], DIV_FACTOR=10, PCT_START=.4, DECAY_STEP_LIST=[35,45],
                   LR_DECAY=.1, LR_CLIP=1e-7)
    torch.manual_seed(7331)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 1)).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler, _ = build_scheduler(optimizer, 2, 80, -1, cfg)
    x, y = torch.randn(4, 3, device=device), torch.randn(4, 1, device=device)
    def update(model, optimizer, scheduler, step):
        scheduler.step(step); optimizer.zero_grad()
        torch.nn.functional.mse_loss(model(x), y).backward(); optimizer.step()
    for step in range(2):
        update(model, optimizer, scheduler, step)
    identity = {"recipe": "frozen"}
    path = tmp_path / "latest.pth"
    trainer.save_checkpoint(path, model, optimizer, 1, 2, identity, [])
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert trainer.validate_resume(state, identity, 2, 80) == (1, 2)
    restored = copy.deepcopy(model)
    restored_optimizer = build_optimizer(restored, cfg)
    restored_scheduler, _ = build_scheduler(restored_optimizer, 2, 80, -1, cfg)
    restored.load_state_dict(state["model_state"])
    restored_optimizer.load_state_dict(state["optimizer_state"])
    update(model, optimizer, scheduler, 2)
    update(restored, restored_optimizer, restored_scheduler, 2)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, restored.state_dict()[name], rtol=0, atol=0)
    trainer.save_checkpoint(path, model, optimizer, 2, 4, identity, [])
    assert torch.load(tmp_path / "previous.pth", map_location="cpu", weights_only=False)["epoch"] == 1
    assert torch.load(path, map_location="cpu", weights_only=False)["epoch"] == 2
