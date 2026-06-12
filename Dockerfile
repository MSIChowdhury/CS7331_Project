# ============================================================
# APOLLO Dockerfile
# Base: NVIDIA CUDA 12.8 with Blackwell sm_100 support
# Container image: apollo:latest
# ============================================================

FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

LABEL maintainer="APOLLO Precision Study <txst>"
LABEL description="Reproducible environment for APOLLO precision tuning on RTX 5080 GB203"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/workspace
ENV CUDA_ARCHITECTURES=100
ENV TORCH_CUDA_ARCH_LIST="10.0"

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    ca-certificates \
    curl \
    gnupg \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
    git \
    wget \
    unzip \
    rsync \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    python3.11 \
    python3.11-dev \
    python3.11-distutils \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 100 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 100 \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11 \
    && python -m pip install --upgrade pip setuptools wheel

# PyTorch >= 2.4 is required by CLAUDE.md for torch.float4_e2m1fn checks.
# Keep the index explicit so missing CUDA 12.8 wheels fail during image build
# instead of silently installing a CPU wheel.
RUN pip install --no-cache-dir \
    "torch>=2.4" \
    torchvision \
    --index-url https://download.pytorch.org/whl/cu128

RUN pip install --no-cache-dir \
    numpy \
    scipy \
    pandas \
    scikit-learn \
    matplotlib \
    seaborn \
    pyyaml \
    tqdm \
    pycocotools \
    ultralytics \
    optuna \
    pynvml \
    nvidia-ml-py3 \
    transformers \
    einops \
    pytest

WORKDIR /workspace
COPY . /workspace

CMD ["bash"]
