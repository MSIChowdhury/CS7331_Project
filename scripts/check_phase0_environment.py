"""Verify the real GPU and dependencies without mistaking import success for kernels."""
import importlib.metadata
import json
import shutil

import torch
import pcdet
import tensorrt
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network
from pcdet.ops.iou3d_nms.iou3d_nms_utils import nms_gpu


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable")
    matrix = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    assert torch.isfinite(matrix @ matrix).all()
    boxes = torch.tensor([[0, 0, 0, 2, 2, 2, 0], [0, 0, 0, 2, 2, 2, 0]],
                         device="cuda", dtype=torch.float32)
    keep, _ = nms_gpu(boxes, torch.tensor([.9, .8], device="cuda"), .1)
    assert keep.tolist() == [0], "OpenPCDet CUDA NMS kernel sanity check failed"
    report = dict(gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                  torch=torch.__version__, float4_dtype=hasattr(torch, "float4_e2m1fn"),
                  pcdet=pcdet.__version__, nuscenes=importlib.metadata.version("nuscenes-devkit"),
                  tensorrt=tensorrt.__version__,
                  tools={name: shutil.which(name) for name in ("perf", "ncu", "taskset", "hwloc-ls")},
                  cuda_nms="passed")
    print(json.dumps(report, indent=2))
    if not all(report["tools"].values()):
        raise RuntimeError("A required profiling executable is missing")


if __name__ == "__main__":
    main()
