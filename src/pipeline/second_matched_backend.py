"""Matched SECOND FP16 baseline with the INT8 path's FP32 normalization."""
import torch
from spconv.pytorch.conv import SparseConvolution
from spconv.pytorch.modules import SparseModule
from src.pipeline.second_gemm_backend import SecondGemmBackend


class SparseFp16Boundary(SparseModule):
    """Native spconv FP16 weighted operation with FP32 feature boundaries."""
    def __init__(self, original):
        super().__init__()
        self.native = original.half().eval()

    def forward(self, source):
        output = self.native(source.replace_feature(source.features.half()))
        return output.replace_feature(output.features.float())


class SecondMatchedGemmBackend(SecondGemmBackend):
    def __init__(self, root, precision, setup_path):
        super().__init__(root, precision, setup_path)
        if precision == "fp16":
            backbone = self.model.backbone_3d
            # Parent probe used a whole-backbone half cast. Restore checkpoint
            # normalization exactly rather than upcasting already rounded values.
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=False)["model_state"]
            for name, module in list(backbone.named_modules()):
                if isinstance(module, torch.nn.BatchNorm1d):
                    module.float()
                    values = {key:state["backbone_3d."+name+"."+key] for key in module.state_dict()}
                    module.load_state_dict(values, strict=True)
                elif isinstance(module, SparseConvolution):
                    parent, child = name.rsplit(".",1)
                    backbone.get_submodule(parent)._modules[child] = SparseFp16Boundary(module)
            # The per-operation adapter performs the FP16 input conversion.
            # The old whole-stage cast would send FP16 into FP32 normalization.
            for key, hook in list(backbone._forward_pre_hooks.items()):
                if hook is self._cast_voxels:
                    del backbone._forward_pre_hooks[key]
        for module in self.model.backbone_3d.modules():
            if isinstance(module, torch.nn.BatchNorm1d) and module.weight.dtype != torch.float32:
                raise ValueError("Sparse normalization must be FP32 in both compared tiers")
        for deblock in self.model.backbone_2d.deblocks:
            if deblock[1].weight.dtype != torch.float32:
                raise ValueError("Deblock normalization must be FP32 in both compared tiers")
        self.report["normalization"] = "Identical checkpoint FP32 sparse/deblock BN; TRT block BN folded"
