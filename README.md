# PCR-Bandit

**PCR-Bandit: Geometry-Aware Contextual Autotuning of Blackwell CUDA Kernels for Energy-Efficient Point Cloud Registration in Mobile Robotics**

---

## Abstract

Standard point cloud registration (PCR/ICP) libraries use static, one-size-fits-all CUDA kernel configurations that ignore the wide geometric variation in real LiDAR scans. PCR-Bandit is a lightweight contextual bandit that extracts an 8-dimensional geometric fingerprint from each incoming LiDAR frame and selects the optimal joint configuration of Blackwell-specific CUDA kernel parameters—cluster size, thread-block dimensions, mixed-precision tier (FP4/FP8/FP16), distributed shared memory layout, and DVFS settings—at runtime. By navigating the latency-energy Pareto frontier adaptively per point cloud geometry, PCR-Bandit enables real-time LiDAR odometry under mobile robot energy budgets without sacrificing registration quality.

---

## Results

Experiments in progress. Table updated as each phase completes.

| Method | Latency (ms) | Energy (mJ) | RTE (m) | RRE (deg) |
|---|---|---|---|---|
| PCL CPU ICP | — | — | — | — |
| VAN-ICP (GPU) | — | — | — | — |
| Static Optuna config | — | — | — | — |
| PCR-Bandit Sprint (alpha=1.0) | — | — | — | — |
| PCR-Bandit Balanced (alpha=0.5) | — | — | — | — |
| PCR-Bandit Limp-Home (alpha=0.0) | — | — | — | — |

Evaluated on KITTI Odometry sequences 07–10 (held out from training). Energy measured on the A100 cluster only (NVML ~1ms resolution). RTX 5080 consumer NVML (~10ms) is too coarse for 2ms kernels — this is a documented design constraint.

Pareto frontier figure (`results/figures/pareto_frontier.pdf`) generated after Phase C.

---

## Architecture

```
LiDAR frame (N points)
        |
        v
+-------------------------------+
| Geometric Fingerprint (CPU)   |  8-dim: density_mean, density_std,
| AMD Ryzen 9 9800X3D           |  local_entropy, centroid_x/y/z,
| 3D V-Cache                    |  cluster_ratio, bbox_volume
|                               |  Budget: < 0.5ms
+---------------+---------------+
                | context x in R^8
                v
+-------------------------------+
| LinUCB Contextual Bandit      |  a* = argmax_a [theta_a^T x
|                               |               + alpha * sqrt(x^T A_a^-1 x)]
| 432 discrete actions          |  O(d^2) update, d=8
| (cluster_size, block_dim,     |  Formal sublinear regret bound
|  precision, voxel_tile,       |
|  voxel_size, max_iters)       |
+---------------+---------------+
                | kernel config a*
                v
+-------------------------------+
| Cluster-Aware Voxel ICP       |  NVIDIA RTX 5080 (sm_100)
| CUDA Kernel                   |  or A100 (sm_80)
|                               |
| Thread block cluster owns     |  DSMEM tiles: 32-byte aligned
| 3D spatial partition.         |  Max cluster size: 8 (portable)
| Neighbor voxels via DSMEM     |  Precision: FP16 / FP8 / FP4
| (coalesced, no kd-tree).      |  (bandit learns per geometry)
+---------------+---------------+
                |
       latency (ms) + energy (mJ)
                |
                v
   reward r = -(alpha_w * latency + beta_w * energy)
                |
                v
   LinUCB update: A_a += x x^T,  b_a += r * x
```

Full SVG diagram: `results/figures/architecture.svg`

---

## Key Design Decisions

**Why LinUCB, not PPO.**  
The action space is small and discrete (~432 configs). PPO needs trajectories and a value function — unnecessary overhead. LinUCB has a formal O(d sqrt(T) log T) regret bound, runs O(d^2) per update (d=8, so ~64 ops), requires no GPU for inference, and exports trivially to a C++ header with no ONNX dependency.

**Why voxel grid + DSMEM, not kd-tree.**  
kd-tree nearest-neighbor search is pointer-chasing: random memory addresses, L2 misses, DRAM fetches, no coalescing. A regular voxel grid partitions 3D space so each thread block cluster owns a spatial tile. Neighbor voxel data is exchanged via distributed shared memory (DSMEM) — coalesced 32-byte aligned reads, ~4x lower latency than global memory. This is the key Blackwell-specific optimization.

**Why not assume FP8.**  
Per arXiv:2507.10789 (*Dissecting the NVIDIA Blackwell Architecture*), FP8 on GB203 (RTX 5080) underperforms FP16 for certain access patterns. The bandit learns whether FP8 or FP4 wins for each geometry. Static FP8 assumptions produce suboptimal results on this hardware.

**Why A100 for energy training.**  
Consumer RTX NVML samples power at ~10ms intervals. ICP kernels run in ~2ms. The energy signal is noise-dominated. The A100 cluster NVML counter has ~1ms resolution and is reliable for per-kernel energy accounting. Policy trained on A100 is transferred to RTX 5080 — the transfer study quantifies degradation and recovery.

---

## Geometric Fingerprint

Extracted in < 0.5ms on the AMD Ryzen 9 9800X3D. The 3D V-Cache (96MB L3) benefits this workload because voxel occupancy computation is an irregular spatial access pattern — the exact regime V-Cache is designed for.

| Dim | Name | Description |
|---|---|---|
| 0 | density_mean | Mean points per occupied voxel (normalized) |
| 1 | density_std | Coefficient of variation of per-voxel density |
| 2 | local_entropy | Normalized Shannon entropy of voxel occupancy |
| 3 | centroid_spread_x | Normalized x-axis spread of point distribution |
| 4 | centroid_spread_y | Normalized y-axis spread |
| 5 | centroid_spread_z | Normalized z-axis spread |
| 6 | cluster_ratio | Fraction of occupied voxels above density threshold |
| 7 | bbox_volume | log10 of bounding box volume, normalized |

---

## Quick Start

Requirements: Docker, nvidia-container-toolkit, NVIDIA driver >= 565.

```bash
# Clone
git clone https://github.com/MSIChowdhury/CS7331_Project.git
cd CS7331_Project

# Build image (first time ~15 min)
docker build -t pcr-bandit:latest .

# Verify GPU access
docker run --gpus all --rm pcr-bandit:latest nvidia-smi

# Interactive dev session
docker run --gpus all --rm -it \
  -v $(pwd):/workspace \
  -v /path/to/kitti:/data/kitti:ro \
  --name pcr-bandit-dev \
  pcr-bandit:latest bash

# Inside container: build CUDA kernels
cmake -B build -GNinja -DCMAKE_CUDA_ARCHITECTURES="80;100"
ninja -C build

# Run Phase A fingerprint benchmark
bash scripts/run_all.sh A

# Run full pipeline
bash scripts/run_all.sh ALL
```

KITTI Odometry dataset (required for full evaluation):
Download Velodyne laser data (sequences 00–10) from the KITTI website. ~22GB. Do not commit to git; mount read-only at `/data/kitti`.

---

## Repository Structure

```
.
├── Dockerfile                    # CUDA 12.8, Python 3.11, all deps
├── docker-compose.yml
├── CMakeLists.txt                # Dual-arch build: sm_80 + sm_100
├── CLAUDE.md                     # Agent operating manual + task tracker
│
├── src/
│   ├── kernels/
│   │   ├── voxel_icp.cu          # Cluster-aware voxel ICP kernel
│   │   ├── voxel_icp.cuh         # Structs: KernelConfig, PointCloud, ICPResult
│   │   ├── fingerprint.cu        # GPU geometric fingerprint extractor
│   │   └── precision_icp.cuh     # FP16/FP8/FP4 typed abstractions
│   ├── autotuner/
│   │   ├── bandit.py             # LinUCB: select, update, C++ header export
│   │   ├── search_space.py       # 432 KernelConfig actions
│   │   ├── fingerprint_cpu.py    # CPU fingerprint + benchmark CLI
│   │   └── reward.py             # Multi-objective reward + Pareto sweep
│   ├── baselines/
│   │   ├── pcl_icp.cpp           # PCL CPU ICP baseline
│   │   ├── optuna_static.py      # Bayesian static autotuner baseline
│   │   └── van_icp_wrapper.py    # VAN-ICP GPU baseline wrapper
│   ├── profiling/
│   │   ├── nvml_logger.py        # NVML energy logger (A100-aware)
│   │   ├── roofline.py           # Roofline model plotter
│   │   └── nsight_parser.py      # Nsight Compute CSV parser
│   ├── evaluation/
│   │   ├── kitti_loader.py       # KITTI .bin loader + pair iterator
│   │   ├── benchmark.py          # Full benchmark runner
│   │   └── pareto.py             # Pareto frontier computation + plot
│   └── transfer/
│       └── arch_transfer.py      # A100 → RTX 5080 transfer study
│
├── configs/
│   ├── search_space.yaml         # 432-action parameter space
│   ├── bandit_config.yaml        # LinUCB hyperparameters
│   └── experiment_config.yaml    # Dataset paths, Optuna settings
│
├── experiments/                  # Phase outputs (large files not committed)
│   ├── phase_a_data/
│   ├── phase_b_optuna/
│   ├── phase_c_bandit/
│   └── phase_d_eval/
│
├── results/                      # Always committed
│   ├── figures/
│   ├── tables/
│   └── csvs/
│
├── paper/
│   ├── main.tex
│   └── refs.bib
│
└── scripts/
    ├── setup.sh                  # Build image + verify GPU
    ├── run_all.sh                # Full pipeline (--phase A|B|C|D|ALL)
    └── sync_results.sh           # Pull results from A100 cluster via rsync
```

---

## Project Status

```
Phase A: Data Backbone         [~] 1/9  tasks
Phase B: Kernel + Search       [ ] 0/8  tasks
Phase C: Bandit Training       [ ] 0/8  tasks
Phase D: Evaluation + Paper    [ ] 0/10 tasks
```

See [CLAUDE.md](CLAUDE.md) for detailed task tracking.

---

## Citation

```bibtex
@misc{pcrbandit2026,
  title  = {{PCR-Bandit}: Geometry-Aware Contextual Autotuning of {Blackwell}
             {CUDA} Kernels for Energy-Efficient Point Cloud Registration
             in Mobile Robotics},
  author = {Chowdhury, Sameer M. I.},
  year   = {2026}
}
```
