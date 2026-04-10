#!/usr/bin/env bash
# ============================================================
# setup.sh — One-command environment setup
# ============================================================
# Usage: bash scripts/setup.sh
# Builds Docker image and verifies GPU visibility.
# Run from the repo root.
# ============================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="pcr-bandit:latest"
CONTAINER_NAME="pcr-bandit-dev"

echo "=================================================="
echo "  PCR-Bandit Environment Setup"
echo "  Repo: $REPO_ROOT"
echo "=================================================="

# ── Check Docker ─────────────────────────────────────────────
if ! command -v docker &>/dev/null; then
    echo "[ERROR] Docker not found. Install Docker and nvidia-container-toolkit."
    exit 1
fi

if ! docker info &>/dev/null; then
    echo "[ERROR] Docker daemon not running."
    exit 1
fi

# ── Check nvidia-container-toolkit ───────────────────────────
if ! docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi &>/dev/null; then
    echo "[WARNING] GPU passthrough may not be working."
    echo "          Install nvidia-container-toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
fi

# ── Build Docker image ────────────────────────────────────────
echo ""
echo "[1/3] Building Docker image: $IMAGE_TAG"
echo "      (This may take 10-20 minutes on first run)"
docker build -t "$IMAGE_TAG" "$REPO_ROOT"
echo "      Image built successfully."

# ── Verify GPU visibility ─────────────────────────────────────
echo ""
echo "[2/3] Verifying GPU visibility inside container..."
docker run --gpus all --rm "$IMAGE_TAG" nvidia-smi || {
    echo "[WARNING] nvidia-smi failed inside container."
    echo "          Check CUDA driver compatibility (requires driver 565+ for Blackwell)."
}

# ── Test Python environment ───────────────────────────────────
echo ""
echo "[3/3] Testing Python environment..."
docker run --gpus all --rm \
    -v "$REPO_ROOT":/workspace \
    "$IMAGE_TAG" python -c "
import torch, open3d, optuna, pynvml, numpy
print('  torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())
print('  open3d:', open3d.__version__)
print('  optuna:', optuna.__version__)
print('  numpy:', numpy.__version__)
print('  pynvml: OK')
if torch.cuda.is_available():
    print('  GPU:', torch.cuda.get_device_name(0))
    print('  SM version:', torch.cuda.get_device_capability(0))
"

echo ""
echo "=================================================="
echo "  Setup complete!"
echo ""
echo "  Quick start:"
echo "    docker run --gpus all --rm -it \\"
echo "      -v \$(pwd):/workspace \\"
echo "      -v /path/to/kitti:/data/kitti:ro \\"
echo "      --name $CONTAINER_NAME \\"
echo "      $IMAGE_TAG bash"
echo "=================================================="
