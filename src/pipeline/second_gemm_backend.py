"""SECOND setup backend: upstream sparse kernels, TRT blocks, GEMM deblocks.

This backend remains separate from the reviewed study registry until its
accuracy, instruction, fallback and measurement contracts are accepted.
"""
import copy
import json
from pathlib import Path
import torch
from src.data.kitti_manifest import sha256
from src.pipeline.second import SecondKitti
from src.pipeline.padded_sparse_int8 import PaddedSparseInt8
from src.pipeline.nonoverlap_deconv import NonOverlapDeconv
from src.pipeline.tensorrt_backbone import TensorRTBackbone


class BlockExport(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, spatial_features):
        return self.block(spatial_features)


class DenseGemmBackend(torch.nn.Module):
    def __init__(self, original, precision, block_paths, scales):
        super().__init__()
        if len(original.blocks) != 2 or len(original.deblocks) != 2:
            raise ValueError("Pinned SECOND two-branch topology required")
        self.precision = precision
        self.engines = [TensorRTBackbone(path) for path in block_paths]
        self.deblocks = torch.nn.ModuleList()
        for i, deblock in enumerate(original.deblocks):
            if len(deblock) != 3 or not isinstance(deblock[0], torch.nn.ConvTranspose2d):
                raise ValueError("Expected ConvTranspose/BatchNorm/ReLU branch")
            self.deblocks.append(torch.nn.Sequential(
                NonOverlapDeconv(deblock[0], precision, scales[i], "deblocks."+str(i)+".0"),
                copy.deepcopy(deblock[1]).float().eval(), copy.deepcopy(deblock[2])))
        self.num_bev_features = original.num_bev_features

    def forward(self, batch):
        value = batch["spatial_features"].float()
        branches = []
        for i, (engine, deblock) in enumerate(zip(self.engines, self.deblocks)):
            with torch.cuda.nvtx.range("bmq_second_dense_block_"+self.precision+":blocks."+str(i)):
                value = engine(value)
            branches.append(deblock(value))
        batch["spatial_features_2d"] = torch.cat(branches, dim=1)
        return batch


class SecondGemmBackend(SecondKitti):
    def __init__(self, root, precision, setup_path):
        if precision not in ("fp16", "int8"):
            raise ValueError("Only matched FP16/INT8 setup paths supported")
        setup_path = Path(setup_path)
        record = json.loads(setup_path.read_text())
        if record["status"] != "passed":
            raise ValueError("Successful frozen setup required")
        for name, expected in record["implementation_sha256"].items():
            if sha256(Path(name)) != expected:
                raise ValueError("Backend implementation changed: " + name)
        for name, expected in record["linked_evidence_sha256"].items():
            if sha256(Path(name)) != expected:
                raise ValueError("Linked setup changed: " + name)
        super().__init__(root, "fp32")
        if record["checkpoint_sha256"] != sha256(self.checkpoint):
            raise ValueError("Checkpoint mismatch")
        for handle in self.validation_hooks:
            handle.remove()
        self.validation_hooks = []
        self.precision = precision
        self.setup_path = setup_path
        if precision == "int8":
            for name, values in record["sparse_ranges"].items():
                parent, child = name.rsplit(".", 1)
                module = self.model.backbone_3d.get_submodule(name)
                adapter = PaddedSparseInt8(module, max(values["input_absmax"]/127,1e-8),
                    max(values["output_absmax"]/127,1e-8),name).eval()
                self.model.backbone_3d.get_submodule(parent)._modules[child] = adapter
        else:
            self.model.backbone_3d.half()
            self.model.backbone_3d.register_forward_pre_hook(self._cast_voxels)
        paths = []
        for block in record["blocks"]:
            tier = block["engines"][precision]
            path = Path(tier["engine_path"])
            if sha256(path) != tier["engine_sha256"]:
                raise ValueError("Block engine changed")
            inspector = Path(tier["inspector_path"])
            if sha256(inspector) != tier["inspector_sha256"]:
                raise ValueError("Inspector changed")
            paths.append(path)
        original = self.model.backbone_2d
        replacement = DenseGemmBackend(original, precision, paths, record["deconv_input_scales"]).eval()
        self.model.backbone_2d = replacement
        self.model.module_list = [replacement if module is original else module for module in self.model.module_list]
        self.report.update(setup_sha256=sha256(setup_path), backend="spconv/TRT-blocks/GEMM-deblocks",
                           production_diagnostic_hooks=False)
