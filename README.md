# PCR-Bandit

> **PCR-Bandit: Geometry-Aware Contextual Autotuning of Blackwell CUDA Kernels for Energy-Efficient Point Cloud Registration in Mobile Robotics**

[![Build Status](https://img.shields.io/badge/build-scaffolding-yellow)](.)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-green)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Phase](https://img.shields.io/badge/phase-A%3A%20Data%20Backbone-orange)](CLAUDE.md)

**Institution:** Texas State University — CS PhD Program  
**Advisor:** Dr. Tsz-Chiu Au | **Course:** CS HPC (Dr. Apan Qasem)  
**Target Venue:** SC'26 / ICS'26 / PPoPP'27

---

## Abstract

Standard point cloud registration (PCR/ICP) libraries use static "one-size-fits-all" CUDA kernel configurations, ignoring the wide geometric variation in real LiDAR scans. PCR-Bandit is a lightweight contextual bandit that extracts an 8-dimensional *geometric fingerprint* from each incoming point cloud and selects the optimal joint configuration of Blackwell-specific CUDA kernel parameters—cluster size, thread-block dimensions, mixed-precision tier (FP4/FP8/FP16), shared-memory layout, and DVFS settings—at runtime. By navigating the latency-energy Pareto frontier adaptively, PCR-Bandit enables real-time LiDAR odometry under mobile robot energy budgets.

---

## Results (placeholder — updated as experiments complete)

| Method | Latency (ms) ↓ | Energy (mJ) ↓ | Pareto Rank |
|---|---|---|---|
| PCL CPU ICP | — | — | baseline |
| VAN-ICP (GPU) | — | — | — |
| Static Optuna Config | — | — | — |
| **PCR-Bandit (Ours)** | — | — | — |

*Pareto frontier figure will appear here after Phase C.*

---

## Architecture

```
LiDAR Frame (N points)
        │
        ▼
┌───────────────────┐
│  Geometric        │  CPU-side on 9800X3D (3D V-Cache)
│  Fingerprint      │  8-dim: density, entropy, cluster_ratio, ...
│  Extractor        │  Budget: < 0.5ms
└────────┬──────────┘
         │ context x ∈ ℝ⁸
         ▼
┌───────────────────┐
│   LinUCB          │  O(d²) update, microsecond inference
│   Contextual      │  Action: (cluster_size, block_dim, precision,
│   Bandit          │          voxel_tile, dvfs_pair)
└────────┬──────────┘
         │ kernel config a*
         ▼
┌───────────────────┐
│  Cluster-Aware    │  Blackwell sm_100 / Ampere sm_80
│  Voxel ICP Kernel │  DSMEM: 32-byte aligned voxel tiles
│  (FP4/FP8/FP16)   │  Max cluster size: 8 (portable)
└────────┬──────────┘
         │ reward: -(α·latency + β·energy)
         └──────────────► LinUCB update
```

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/MSIChowdhury/pcr-bandit.git
cd pcr-bandit

# 2. Build Docker image (one time)
docker build -t pcr-bandit:latest .

# 3. Verify GPU visibility
docker run --gpus all --rm pcr-bandit:latest nvidia-smi

# 4. Run interactive dev session
docker run --gpus all --rm -it \
  -v $(pwd):/workspace \
  -v /path/to/kitti:/data/kitti:ro \
  --name pcr-bandit-dev \
  pcr-bandit:latest bash

# 5. Inside container: build CUDA kernels
cmake -B build -GNinja -DCMAKE_CUDA_ARCHITECTURES="80;100"
ninja -C build

# 6. Run full benchmark pipeline
python /workspace/src/evaluation/benchmark.py \
  --config /workspace/configs/experiment_config.yaml \
  --output-dir /workspace/results
```

---

## Project Status

```
Phase A: Data Backbone         [ ] 0/9  tasks
Phase B: Kernel + Search       [ ] 0/8  tasks
Phase C: Bandit Training       [ ] 0/8  tasks
Phase D: Evaluation + Paper    [ ] 0/10 tasks
```

See [CLAUDE.md](CLAUDE.md) for detailed task tracking.

---

## Repository Structure

```
pcr-bandit/
├── src/
│   ├── kernels/        # CUDA: voxel ICP, fingerprint, precision variants
│   ├── autotuner/      # LinUCB bandit, search space, reward
│   ├── baselines/      # PCL CPU ICP, Optuna static, VAN-ICP wrapper
│   ├── profiling/      # NVML energy logger, roofline, Nsight parser
│   ├── evaluation/     # KITTI loader, benchmark runner, Pareto plotter
│   └── transfer/       # A100 → RTX 5080 transfer study
├── configs/            # YAML: search space, bandit, experiment settings
├── experiments/        # Phase outputs (not committed if large)
├── results/            # CSVs, figures, LaTeX tables (always committed)
├── paper/              # LaTeX draft (IEEE format)
├── scripts/            # setup.sh, run_all.sh, sync_results.sh
├── Dockerfile          # THE reproducible environment
└── docker-compose.yml  # Dev convenience wrapper
```

---

## Citation

```bibtex
@misc{pcrbandit2026,
  title  = {PCR-Bandit: Geometry-Aware Contextual Autotuning of Blackwell CUDA Kernels
             for Energy-Efficient Point Cloud Registration in Mobile Robotics},
  author = {Chowdhury, Sameer M. I. and Au, Tsz-Chiu},
  year   = {2026},
  note   = {Texas State University. Target: SC'26 / ICS'26}
}
```

---

## Acknowledgments

- **Dr. Apan Qasem** — CS HPC course, Texas State University
- **Dr. Tsz-Chiu Au** — PhD Advisor, Texas State University
- **TXST LEAP2 Cluster** — A100 GPU compute for energy-reliable RL training
