"""Native SM120 NVFP4 projection feasibility; no detector-wide FP4 claim."""
from pathlib import Path
import torch
from src.data.kitti_manifest import sha256

CUTLASS_COMMIT="ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e"

def load_extension(cache):
    from torch.utils.cpp_extension import load
    import subprocess
    import os
    if subprocess.check_output(["git","-C","/opt/cutlass","rev-parse","HEAD"],text=True).strip()!=CUTLASS_COMMIT:
        raise ValueError("CUTLASS source revision changed")
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).parent/"native"
    prior_arch=os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"]="12.0a"
    try:
        return load(name="bmq_nvfp4_sm120",sources=[str(source/"nvfp4.cpp"),str(source/"nvfp4.cu")],
        build_directory=str(cache),extra_include_paths=[
            "/opt/cutlass/include","/opt/cutlass/tools/util/include","/opt/cutlass/examples/common",
            "/opt/cutlass/examples/79_blackwell_geforce_gemm"],
        extra_cflags=["-O2"],extra_cuda_cflags=["-O2","--expt-relaxed-constexpr",
            "-gencode=arch=compute_120a,code=sm_120a","-lineinfo"],verbose=False)
    finally:
        if prior_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST",None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"]=prior_arch

def projection(extension,inputs,weight,bias=None,reference=False):
    # Packing and boundary casts are part of this callable, never hidden from future timing.
    if inputs.shape[-1]!=weight.shape[-1]:
        raise ValueError("Projection dimensions differ")
    shape=inputs.shape[:-1]+(weight.shape[0],)
    output,xq,wq=extension.forward(inputs.reshape(-1,inputs.shape[-1]).float().contiguous(),
                                 weight.float().contiguous(),reference)
    output=output.reshape(shape).float()
    if bias is not None:
        output=output+bias.float()
    return output,xq,wq

def source_identity():
    source=Path(__file__).parent/"native"
    return {str(p):sha256(p) for p in [Path(__file__),source/"nvfp4.cpp",source/"nvfp4.cu"]}
