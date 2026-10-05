# Small download/test image; all data preparation also runs in Docker.
FROM python:3.11-slim AS data-tools
RUN pip install --no-cache-dir requests==2.32.3 remotezip==0.12.3 \
    gdown==5.2.0 pytest==8.3.5 numpy==1.26.4 pillow==11.1.0
WORKDIR /workspace
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/workspace

# Phase 0: OpenPCDet PointPillars/KITTI on RTX 5080 (sm_120).
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace:/opt/OpenPCDet \
    TORCH_CUDA_ARCH_LIST="12.0" CUDA_ARCHITECTURES=120 MAX_JOBS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-dev python3-pip git curl ca-certificates \
    build-essential cmake ninja-build libboost-all-dev \
    linux-tools-generic hwloc util-linux nsight-compute-2025.1.1 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && ln -s /usr/bin/python3 /usr/local/bin/python
RUN pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu128
RUN pip install --no-cache-dir \
    numpy==1.26.4 scipy pandas matplotlib pyyaml pytest \
    scikit-image scikit-learn numba llvmlite tensorboardX easydict \
    SharedArray tqdm av2 nuscenes-devkit==1.1.11 spconv-cu126==2.3.8 \
    onnx==1.17.0 tensorrt-cu12==10.9.0.34 nvidia-ml-py

ARG OPENPCDET_COMMIT=233f849829b6ac19afb8af8837a0246890908755
RUN git clone https://github.com/open-mmlab/OpenPCDet.git /opt/OpenPCDet \
    && cd /opt/OpenPCDet && git checkout "$OPENPCDET_COMMIT" \
    && pip install --no-cache-dir --no-build-isolation .
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir einops kornia==0.6.5 timm==1.0.15 \
       requests==2.32.3 remotezip==0.12.3 gdown==5.2.0 \
    && pip install --no-cache-dir torch-scatter==2.1.2 \
       -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
# Bypass Ubuntu's perf wrapper, which expects the host kernel's package.
RUN ln -s "$(find -L /usr/lib/linux-tools -name perf -type f | sort | tail -n 1)" /usr/local/bin/perf \
    && ln -s /opt/nvidia/nsight-compute/2025.1.1/ncu /usr/local/bin/ncu
# Native-FP4 feasibility uses NVIDIA's existing SM120 kernel, never fake quantization.
# Keep detector dependencies unchanged; pin upstream source for reproducibility.
ARG CUTLASS_COMMIT=ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e
RUN git clone --depth 1 --branch v3.9.2 https://github.com/NVIDIA/cutlass.git /opt/cutlass \
    && test "$(git -C /opt/cutlass rev-parse HEAD)" = "$CUTLASS_COMMIT" \
    && cmake -S /opt/cutlass -B /opt/cutlass/build \
       -DCUTLASS_NVCC_ARCHS=120a -DCUTLASS_ENABLE_TESTS=OFF \
       -DCUTLASS_ENABLE_EXAMPLES=ON -DCUTLASS_ENABLE_PROFILER=OFF \
    && cmake --build /opt/cutlass/build \
       --target 79a_blackwell_geforce_nvfp4_bf16_gemm -j2 \
    && ln -s /opt/cutlass/build/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm \
       /usr/local/bin/bmq-nvfp4-gemm

WORKDIR /workspace
COPY . /workspace
# Import the installed wheel with its compiled CUDA extensions, not the
# unbuilt source package at /opt/OpenPCDet (kept for pinned model configs).
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/workspace
# Upstream find_packages() omits namespace-only helper directories such as
# datasets/argo2/argo2_utils, although datasets/__init__.py imports them.
# Overlay the pinned Python sources without removing installed CUDA binaries.
RUN cp -a /opt/OpenPCDet/pcdet/. /usr/local/lib/python3.10/dist-packages/pcdet/
CMD ["bash"]

# Pinned OpenPCDet uses the removed NumPy alias in fractional BEV upsampling.
RUN python -c "from pathlib import Path; p=Path('/usr/local/lib/python3.10/dist-packages/pcdet/models/backbones_2d/base_bev_backbone.py'); s=p.read_text(); assert 'astype(np.int)' in s; p.write_text(s.replace('astype(np.int)', 'astype(int)'))"

# Imported KITTI database builder needs Path outside its CLI-only block.
RUN python -c "from pathlib import Path; p=Path('/usr/local/lib/python3.10/dist-packages/pcdet/datasets/kitti/kitti_dataset.py'); s=p.read_text(); assert not s.startswith('from pathlib import Path'); p.write_text('from pathlib import Path\n' + s)"

# Pin the legacy OpenPCDet KITTI evaluator's Numba CUDA toolchain.
RUN pip install --no-cache-dir numba==0.61.2 llvmlite==0.44.0 cuda-python==12.8.0
# Official bindings avoid the legacy ctypes CUDA context query crash.
ENV NUMBA_CUDA_USE_NVIDIA_BINDING=1

# Repository inspection tools stay inside the development container.
RUN apt-get update && apt-get install -y --no-install-recommends ripgrep \
    && rm -rf /var/lib/apt/lists/*

# Opt-in sparse INT8 compatibility image. The default keeps the original loader
# policy; build bmq:sparse-int8 with this argument to audit CUDA 12.8 NVRTC.
ARG BMQ_NVRTC_PRELOAD=""
ENV LD_PRELOAD=$BMQ_NVRTC_PRELOAD
