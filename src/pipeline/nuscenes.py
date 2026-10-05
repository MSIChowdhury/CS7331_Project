"""Native pinned PointPillars-MultiHead/nuScenes; annotations excluded from inference."""
import json
import os
from pathlib import Path
import torch
from easydict import EasyDict
from src.data.kitti_manifest import sha256
from src.data.nuscenes_manifest import numpy_frame_seed, scene_split_identity
from src.pipeline.configurations import CONFIGURATIONS, DATASET_CONFIG_HASHES, check_artifact

class PointPillarsNuScenes:
    def __init__(self, manifest_path, precision="fp16"):
        if precision not in ("fp32","fp16","bf16"):
            raise ValueError("Only native FP32/FP16/BF16 is implemented for nuScenes")
        from pcdet.config import cfg_from_yaml_file
        from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
        from pcdet.models import build_network
        from pcdet.utils import common_utils
        self.manifest_path=Path(manifest_path)
        self.manifest=json.loads(self.manifest_path.read_text())
        if (self.manifest["status"]!="passed" or self.manifest["version"]!="v1.0-trainval"
                or self.manifest["val_frames"]!=6019 or self.manifest["max_sweeps"]!=10
                or self.manifest["official_scene_splits_sha256"]!=scene_split_identity()):
            raise ValueError("Complete verified official ten-sweep nuScenes manifest required")
        self.spec=next(s for s in CONFIGURATIONS if s["id"]=="pointpillars_nuscenes")
        self.checkpoint=Path("weights")/self.spec["checkpoint"]
        config_path=Path("/opt/OpenPCDet/tools/cfgs")/self.spec["config"]
        for path,expected in ((self.checkpoint,self.spec["checkpoint_sha256"]),
                             (config_path,self.spec["config_sha256"]),
                             (config_path.parent.parent/"dataset_configs"/self.spec["dataset_config"],
                              DATASET_CONFIG_HASHES[self.spec["dataset_config"]])):
            if check_artifact(path,expected)["status"]!="passed":
                raise ValueError("Pinned nuScenes model artifact changed")
        for item in self.manifest["infos"].values():
            if sha256(Path(item["path"]))!=item["sha256"]:
                raise ValueError("nuScenes infos changed since preparation")
        old=Path.cwd()
        try:
            os.chdir("/opt/OpenPCDet/tools")
            self.config=cfg_from_yaml_file(str(config_path),EasyDict())
        finally: os.chdir(old)
        self.root=Path(self.manifest["base"])
        self.dataset=NuScenesDataset(self.config.DATA_CONFIG,self.config.CLASS_NAMES,training=False,
                                     root_path=self.root,logger=common_utils.create_logger())
        self.indices={info["token"]:i for i,info in enumerate(self.dataset.infos)}
        if len(self.indices)!=6019 or set(self.indices)!=set(self.manifest["roles"]["full_validation"]):
            raise ValueError("Native infos do not cover the full official validation split")
        self.model=build_network(self.config.MODEL,len(self.config.CLASS_NAMES),self.dataset)
        state=torch.load(self.checkpoint,map_location="cpu",weights_only=False)
        self.model.load_state_dict(state["model_state"],strict=True)
        self.model.cuda().eval()
        self.precision=precision;self.engine=None;self.execution={};self.validation_hooks=[]
        if precision!="fp32":
            self.model.backbone_2d.to(dtype=torch.float16 if precision=="fp16" else torch.bfloat16)
            self.model.backbone_2d.register_forward_pre_hook(self._cast_backbone)
            self.model.dense_head.register_forward_pre_hook(self._cast_head)
        self.validation_hooks.append(self.model.vfe.register_forward_hook(self._capture("vfe","pillar_features",torch.float32)))
        dtype={"fp16":torch.float16,"bf16":torch.bfloat16,"fp32":torch.float32}[precision]
        self.validation_hooks.append(self.model.backbone_2d.register_forward_hook(self._capture("backbone_2d","spatial_features_2d",dtype)))
        self.validation_hooks.append(self.model.dense_head.register_forward_pre_hook(self._verify_head))

    @staticmethod
    def _cast_backbone(module,inputs):
        inputs[0]["spatial_features"]=inputs[0]["spatial_features"].to(dtype=next(module.parameters()).dtype)
    @staticmethod
    def _cast_head(module,inputs):
        inputs[0]["spatial_features_2d"]=inputs[0]["spatial_features_2d"].float()
    def _verify_head(self,module,inputs):
        tensor=inputs[0]["spatial_features_2d"]
        if tensor.dtype!=torch.float32 or not tensor.is_cuda:
            raise ValueError("nuScenes head input must be CUDA FP32")
        self.execution["head_input"]={"dtype":str(tensor.dtype),"cuda":tensor.is_cuda}
    def _capture(self,stage,field,dtype):
        def hook(module,inputs,output):
            value=output[field]
            if value.dtype!=dtype or not value.is_cuda or not bool(torch.isfinite(value).all()):
                raise ValueError("Invalid native nuScenes features at "+stage)
            self.execution[stage]={"dtype":str(value.dtype),"cuda":value.is_cuda}
        return hook
    def load_frame(self,token):
        with numpy_frame_seed(token):
            points=self.dataset.get_lidar_with_sweeps(self.indices[token],max_sweeps=10)
        return {"points":points,"frame_id":token,"metadata":{"token":token}}
    def pillarize(self,raw):
        from pcdet.models import load_data_to_gpu
        # Preserve native test-time shuffling while freezing repeated-frame inputs.
        with numpy_frame_seed(raw["frame_id"]):
            prepared=self.dataset.prepare_data({"points":raw["points"].copy(),
                "frame_id":raw["frame_id"],"metadata":{"token":raw["frame_id"]}})
        if any(key.startswith("gt_") for key in prepared):
            raise ValueError("Ground truth entered nuScenes inference")
        batch=self.dataset.collate_batch([prepared]);load_data_to_gpu(batch)
        return batch
    def pfn(self,batch):
        return self.model.map_to_bev_module(self.model.vfe(batch))
    def backbone(self,batch):
        if self.engine is not None:
            batch["spatial_features_2d"]=self.engine(batch["spatial_features"])
            return batch
        return self.model.backbone_2d(batch)
    def head_nms(self,batch):
        return self.model.post_processing(self.model.dense_head(batch))[0]
    def run(self,raw):
        if self.engine is not None:
            return self.head_nms(self.backbone(self.pfn(self.pillarize(raw))))
        return self.model(self.pillarize(raw))[0]

    def load_calibration_frame(self,token):
        if token not in self.manifest["roles"]["calibration"]:
            raise ValueError("Only frozen training calibration tokens are accepted")
        return self._load_training_points(token)

    def load_training_frame(self,token):
        roles=self.manifest["roles"]
        heldout=set().union(*(set(roles.get(role,[])) for role in
                              ("full_validation","controller_validation","controller_test")))
        if token not in roles["controller_train"] or token in heldout:
            raise ValueError("Only disjoint controller-training tokens are accepted")
        return self._load_training_points(token)

    def _load_training_points(self,token):
        if not hasattr(self,"calibration_reader"):
            import copy, pickle
            info=self.manifest["infos"]["train"]
            if sha256(Path(info["path"]))!=info["sha256"]:
                raise ValueError("Training infos changed since preparation")
            self.calibration_reader=copy.copy(self.dataset)
            with Path(info["path"]).open("rb") as stream:
                self.calibration_reader.infos=pickle.load(stream)
            self.calibration_indices={row["token"]:i for i,row in enumerate(self.calibration_reader.infos)}
        with numpy_frame_seed(token):
            points=self.calibration_reader.get_lidar_with_sweeps(self.calibration_indices[token],max_sweeps=10)
        return {"points":points,"frame_id":token,"metadata":{"token":token}}
