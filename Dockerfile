# ============================================================
# PCR-Bandit Dockerfile
# Base: NVIDIA CUDA 12.8 (Blackwell sm_100 support)
# Targets: sm_80 (LEAP2 A100) + sm_100 (RTX 5080 GB203)
# NEVER modify the host environment — this IS the environment.
# ============================================================

FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

LABEL maintainer="PCR-Bandit Team <txst>"
LABEL description="Reproducible environment for PCR-Bandit: geometry-aware CUDA kernel autotuning"

# Prevent interactive prompts during package install
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# ── System dependencies ──────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Build tools
    cmake \
    ninja-build \
    gcc-12 \
    g++-12 \
    make \
    git \
    wget \
    curl \
    unzip \
    # Python
    python3.11 \
    python3.11-dev \
    python3.11-distutils \
    python3-pip \
    # PCL dependencies
    libpcl-dev \
    libflann-dev \
    libeigen3-dev \
    libboost-all-dev \
    libvtk7-dev \
    # Misc
    libgtest-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Set gcc-12 as default
RUN update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 100 \
    && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-12 100

# ── Python 3.11 as default python ───────────────────────────
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 100 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 100 \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11

# ── Python packages ──────────────────────────────────────────
# Install in dependency order; pin versions for reproducibility
RUN pip install --no-cache-dir \
    # Core scientific
    numpy==1.26.4 \
    scipy==1.13.0 \
    pandas==2.2.2 \
    scikit-learn==1.4.2 \
    matplotlib==3.9.0 \
    # PyTorch (CUDA 12.x wheel)
    torch==2.3.0+cu121 \
    --extra-index-url https://download.pytorch.org/whl/cu121

RUN pip install --no-cache-dir \
    # Point cloud
    open3d==0.18.0 \
    # Autotuning
    optuna==3.6.1 \
    # GPU monitoring
    pynvml==11.5.0 \
    nvidia-ml-py==12.535.133 \
    # Experiment tracking
    pyyaml==6.0.1 \
    tqdm==4.66.4 \
    # Data
    h5py==3.11.0 \
    # Testing
    pytest==8.2.0

# ── CUDA compile flags ───────────────────────────────────────
# sm_80: LEAP2 A100 (GA100, Ampere)
# sm_100: RTX 5080 (GB203, Blackwell) — requires CUDA 12.8+
ENV CUDA_ARCHITECTURES="80;100"
ENV NVCC_FLAGS="-gencode arch=compute_80,code=sm_80 -gencode arch=compute_100,code=sm_100"

# ── Workspace ────────────────────────────────────────────────
WORKDIR /workspace

# Copy source (overridden by volume mount in dev mode)
COPY . /workspace

# Build CUDA kernels
# (skipped at image-build time; run via cmake inside container)
# To build: docker run ... bash -c "cmake -B build -GNinja && ninja -C build"

# ── Default command ──────────────────────────────────────────
CMD ["bash"]
