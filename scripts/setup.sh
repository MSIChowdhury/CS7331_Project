#!/usr/bin/env bash
# Build the Docker image and verify the Blackwell study environment.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="blackwell-study:latest"
CONTAINER_NAME="blackwell-study-dev"

echo "Blackwell LiDAR study setup"
echo "Repo: $REPO_ROOT"

if ! command -v docker >/dev/null 2>&1; then
  echo "[ERROR] Docker not found. Install Docker and NVIDIA Container Toolkit."
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "[ERROR] Docker daemon is not running."
  exit 1
fi

echo "[1/4] Building Docker image: $IMAGE_TAG"
docker build -t "$IMAGE_TAG" "$REPO_ROOT"

echo "[2/4] Verifying GPU visibility inside container"
docker run --gpus all --rm "$IMAGE_TAG" nvidia-smi

echo "[3/4] Checking Python packages"
docker run --gpus all --rm -i -v "$REPO_ROOT":/workspace -e PYTHONPATH=/workspace "$IMAGE_TAG" python - <<'PY'
import numpy
import optuna
import pandas
import pynvml
import torch

print("numpy", numpy.__version__)
print("pandas", pandas.__version__)
print("optuna", optuna.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("pynvml OK")
if torch.cuda.is_available():
    print("GPU", torch.cuda.get_device_name(0))
    print("SM", torch.cuda.get_device_capability(0))
PY

echo "[4/4] Probing RAPL paths mounted from host"
docker run --rm -v /sys/class/powercap:/sys/class/powercap:ro "$IMAGE_TAG" \
  bash -lc 'find /sys/class/powercap -maxdepth 3 -type f -name energy_uj -o -name energy_pkg 2>/dev/null | sort || true'

echo "Setup complete."
echo "Interactive shell:"
echo "docker run --gpus all --rm -it \\"
echo "  -v \$(pwd):/workspace \\"
echo "  -v /path/to/kitti:/data/kitti:ro \\"
echo "  -v /path/to/nuscenes:/data/nuscenes:ro \\"
echo "  -v /sys/class/powercap:/sys/class/powercap:ro \\"
echo "  --name $CONTAINER_NAME \\"
echo "  $IMAGE_TAG bash"
