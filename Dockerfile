# ============================================================
# Blackwell LiDAR Perception Study Dockerfile
# Base: NVIDIA CUDA 12.8 with Blackwell sm_100 support
# Container image: blackwell-study:latest
# ============================================================

FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

LABEL maintainer="Blackwell LiDAR Study <txst>"
LABEL description="Reproducible environment for LiDAR ICP characterization on RTX 5080 GB203"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV CUDA_ARCHITECTURES=100
ENV NVCC_FLAGS="-gencode arch=compute_100,code=sm_100"

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    ca-certificates \
    curl \
    gnupg \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
    cmake \
    ninja-build \
    gcc-12 \
    g++-12 \
    make \
    git \
    wget \
    unzip \
    rsync \
    pkg-config \
    python3.11 \
    python3.11-dev \
    python3.11-distutils \
    libpcl-dev \
    libflann-dev \
    libeigen3-dev \
    libboost-all-dev \
    libvtk9-dev \
    libgtest-dev \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 100 \
    && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-12 100 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 100 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 100 \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11

RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    scipy==1.13.0 \
    pandas==2.2.2 \
    scikit-learn==1.4.2 \
    matplotlib==3.9.0 \
    seaborn==0.13.2 \
    pyyaml==6.0.1 \
    tqdm==4.66.4 \
    h5py==3.11.0 \
    optuna==3.6.1 \
    pynvml==11.5.0 \
    nvidia-ml-py==12.535.133 \
    umap-learn==0.5.6 \
    transformers==4.41.2 \
    nuscenes-devkit==1.1.11 \
    pytest==8.2.0

RUN pip install --no-cache-dir \
    torch==2.3.0+cu121 \
    torchvision==0.18.0+cu121 \
    --extra-index-url https://download.pytorch.org/whl/cu121

RUN pip install --no-cache-dir open3d==0.18.0

WORKDIR /workspace
COPY . /workspace

CMD ["bash"]
