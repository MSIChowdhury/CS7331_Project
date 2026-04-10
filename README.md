<div align="center">

# PCR-Bandit

### Geometry-Aware Contextual Autotuning of Blackwell CUDA Kernels<br>for Energy-Efficient Point Cloud Registration in Mobile Robotics

[![Build](https://img.shields.io/badge/build-scaffolding-yellow?style=flat-square)](.)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76b900?style=flat-square&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Python](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![Phase](https://img.shields.io/badge/phase-A%3A%20Scaffolding-orange?style=flat-square)](CLAUDE.md)
[![Target](https://img.shields.io/badge/target-SC'26%20%7C%20ICS'26-blueviolet?style=flat-square)](.)

**Texas State University — CS PhD Program**  
**Advisor:** Dr. Tsz-Chiu Au &nbsp;|&nbsp; **Course:** CS HPC (Dr. Apan Qasem)  
**Hardware:** NVIDIA RTX 5080 (GB203, Blackwell, sm_100) · TXST LEAP2 A100 (GA100, sm_80)

</div>

---

## Overview

Standard point cloud registration (PCR/ICP) libraries use **static, one-size-fits-all CUDA kernel configurations**, ignoring the wide geometric variation in real LiDAR scans. A dense urban scan and a sparse highway scan differ by an order of magnitude in point count, density, and spatial entropy — yet every standard library launches the same kernel configuration for both.

**PCR-Bandit** is a lightweight **contextual bandit** that extracts an 8-dimensional *geometric fingerprint* from each incoming LiDAR frame and selects the optimal **joint configuration** of Blackwell-specific CUDA kernel parameters — cluster size, thread-block dimensions, mixed-precision tier (FP4/FP8/FP16), distributed shared memory (DSMEM) layout, and DVFS settings — entirely at runtime. By navigating the **latency-energy Pareto frontier** adaptively, PCR-Bandit enables real-time LiDAR odometry under mobile robot energy budgets without sacrificing registration quality.

**One-sentence hypothesis:**
> A LinUCB contextual bandit that reads a geometric fingerprint of each incoming LiDAR scan and selects the optimal Blackwell CUDA kernel configuration can navigate the latency-energy Pareto frontier for point cloud registration, enabling real-time operation under mobile robot energy budgets.

---

## Key Results

> **Status:** Experiments in progress. Table and figure updated as each phase completes.

### Benchmark Comparison (KITTI Odometry, sequences 07–10)

| Method | Latency (ms) ↓ | Energy (mJ) ↓ | RTE (m) ↓ | RRE (°) ↓ | Pareto Rank |
|:---|:---:|:---:|:---:|:---:|:---:|
| PCL CPU ICP (Baseline 1) | — | — | — | — | — |
| VAN-ICP GPU (Baseline 2) | — | — | — | — | — |
| Static Optuna Config (Baseline 3) | — | — | — | — | — |
| **PCR-Bandit — Sprint (α=1.0)** | — | — | — | — | — |
| **PCR-Bandit — Balanced (α=0.5)** | — | — | — | — | — |
| **PCR-Bandit — Limp-Home (α=0.0)** | — | — | — | — | — |

*Energy measured exclusively on TXST LEAP2 A100 (NVML ~1ms resolution). RTX 5080 consumer NVML (~10ms) is too noisy for 2ms kernels — this is documented as a design constraint, not a limitation.*

### Pareto Frontier

```
Energy (mJ) ↑
      │
      │   × PCL CPU
      │
      │     × VAN-ICP
      │
      │       ∘ ─ ∘ ─ ∘ ─ ∘ PCR-Bandit frontier
      │                 × Static Optuna
      └─────────────────────────────────────────► Latency (ms)
                                                  (lower is better →)
```
*Publication-quality Pareto plot (`results/figures/pareto_frontier.pdf`) generated after Phase C.*

### Architecture Transfer Study (A100 → RTX 5080)

| Policy Trained On | Evaluated On | Pareto Gap vs. Oracle | Fine-tuning Episodes |
|:---|:---:|:---:|:---:|
| A100 (LEAP2) | A100 | 0% (oracle) | — |
| A100 (LEAP2) | RTX 5080 | — | 0 (zero-shot) |
| A100 + fine-tune | RTX 5080 | — | 50 |

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     PCR-Bandit Runtime Loop                      │
│                                                                  │
│  LiDAR Scan (N pts)                                              │
│       │                                                          │
│       ▼                                                          │
│  ┌─────────────────────────────────────────┐                     │
│  │         Geometric Fingerprint           │  AMD Ryzen 9 9800X3D│
│  │         Extractor (CPU)                 │  3D V-Cache         │
│  │                                         │  (irregular spatial │
│  │  x = [density_mean,  density_std,       │   queries benefit   │
│  │        local_entropy, centroid_x/y/z,   │   from 96MB V-Cache)│
│  │        cluster_ratio, bbox_volume]      │                     │
│  │              ∈ ℝ⁸, normalized [0,1]    │  Budget: < 0.3ms    │
│  └──────────────────────┬──────────────────┘                     │
│                         │ context x                              │
│                         ▼                                        │
│  ┌─────────────────────────────────────────┐                     │
│  │         LinUCB Contextual Bandit        │                     │
│  │                                         │                     │
│  │  a* = argmax_a [θ_a^T x               │                     │
│  │               + α√(x^T A_a⁻¹ x)]      │  O(d²) update       │
│  │                                         │  d = 8              │
│  │  Action space: 432 discrete configs     │  Budget: < 0.2ms    │
│  │  (cluster_size × block_dim ×            │                     │
│  │   precision × voxel_tile × max_iters)  │                     │
│  └──────────────────────┬──────────────────┘                     │
│                         │ config a* = (CS, BD, P, VT, MI)       │
│                         ▼                                        │
│  ┌─────────────────────────────────────────┐                     │
│  │     Cluster-Aware Voxel ICP Kernel      │  RTX 5080 sm_100   │
│  │                                         │  OR A100 sm_80     │
│  │  Thread Block Cluster → 3D partition    │                     │
│  │  Neighbor voxels via DSMEM exchange     │  DSMEM: 32-byte    │
│  │  (coalesced, no pointer-chasing)        │  aligned tiles     │
│  │                                         │                     │
│  │  Precision: FP16 / FP8 / FP4           │  Max cluster: 8    │
│  │  (agent learns per-geometry)            │  (portable spec)   │
│  └──────────────────────┬──────────────────┘                     │
│                         │                                        │
│              ┌──────────┴──────────────────┐                     │
│              │                             │                     │
│         Latency (ms)               Energy (mJ)                   │
│         [cudaEvent_t]        [NVML counter, A100 only]           │
│              │                             │                     │
│              └──────────┬──────────────────┘                     │
│                         │ reward r = -(α_w·lat + β_w·eng)       │
│                         ▼                                        │
│              LinUCB Update: A_a += xx^T, b_a += r·x             │
└──────────────────────────────────────────────────────────────────┘
```

*SVG diagram: [`results/figures/architecture.svg`](results/figures/architecture.svg) (generated after Phase A)*

---

## Technical Innovation

### What Makes This Novel

| Dimension | Prior Work | PCR-Bandit |
|:---|:---|:---|
| **Autotuning scope** | Static offline search (Optuna, Kernel Tuner) | Online, per-cloud adaptive |
| **RL target** | Registration *quality* (pose accuracy) | Hardware *configuration* |
| **Spatial data structure** | kd-tree (pointer-chasing → DRAM) | Cluster-aware voxel grid (DSMEM coalesced) |
| **Precision** | Fixed FP16 or FP8 assumption | Agent *learns* FP4/FP8/FP16 per geometry |
| **Energy signal** | RAPL / OS-level | NVML per-kernel (A100 only, by design) |
| **Bandit algorithm** | PPO / SAC (overkill, no regret bounds) | LinUCB (O(d²), provably sublinear regret) |

### Why LinUCB, Not PPO

PPO requires trajectories and a value function — unnecessary for a stateless action selection problem with ~432 discrete configurations. LinUCB has:
- Formal `O(d√T log T)` cumulative regret bound
- O(d²) per-update (d=8 → 64 FLOPs, microseconds)
- No GPU required for inference
- Trivial export to a C++ header (no ONNX needed)

### Why Voxel Grid + DSMEM, Not kd-tree

| Access Pattern | kd-tree | Voxel Grid + DSMEM |
|:---|:---|:---|
| Memory pattern | Random pointer chase → L2 miss → DRAM | Regular 3D partition → DSMEM read |
| Coalescing | Impossible (irregular addresses) | Guaranteed (32-byte aligned tiles) |
| Blackwell DSMEM benefit | None | Full: cross-block exchange at ~1/4 global mem latency |
| Cluster utilization | 0% (no cluster communication) | 100% (each cluster owns a 3D partition) |

### Why NOT Assume FP8

Per *Dissecting the NVIDIA Blackwell Architecture with Microbenchmarks* (arXiv:2507.10789), FP8 on GB203 (RTX 5080) underperforms FP16 for certain access patterns — the bandit **learns** whether FP8/FP4 wins for each geometry. Static FP8 assumptions will fail.

---

## Geometric Fingerprint

An 8-dimensional feature vector extracted in < 0.5ms on the AMD Ryzen 9 9800X3D:

| Dim | Feature | Description |
|:---:|:---|:---|
| 0 | `density_mean` | Mean points per voxel (normalized) |
| 1 | `density_std` | Coefficient of variation of voxel density |
| 2 | `local_entropy` | Normalized Shannon entropy of voxel occupancy |
| 3 | `centroid_spread_x` | Normalized x-axis point spread |
| 4 | `centroid_spread_y` | Normalized y-axis point spread |
| 5 | `centroid_spread_z` | Normalized z-axis point spread |
| 6 | `cluster_ratio` | Fraction of voxels above density threshold |
| 7 | `bbox_volume` | log₁₀ of bounding box volume (normalized) |

The 3D V-Cache (96MB vs. 32MB standard L3) benefits fingerprint extraction because the voxel occupancy computation is an irregular spatial access pattern — exactly the workload V-Cache is designed to accelerate.

---

## Hardware Targets

| Platform | GPU | Architecture | SM | DSMEM/SM | Tensor Cores | Role |
|:---|:---|:---|:---:|:---:|:---|:---|
| Dev machine | RTX 5080 (GB203) | Blackwell | sm_100 | 228 KB | FP4/FP8/FP16 (5th gen) | Latency profiling, bandit deployment |
| TXST LEAP2 | A100 SXM4 (GA100) | Ampere | sm_80 | 164 KB | FP16/BF16 (3rd gen) | Energy training, DVFS tuning |

**Why both?** The A100's NVML provides millijoule-resolution energy counters reliable for 2ms kernels. The RTX 5080's consumer NVML samples at ~10ms — too coarse. Training on A100, deploying on 5080 is the intended production scenario and motivates the transfer study.

---

## Quick Start

### Prerequisites

- Docker with [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- NVIDIA driver ≥ 565 (required for Blackwell sm_100)
- CUDA 12.8+ (inside container — do not install on host)

### 1. Clone and Build

```bash
git clone https://github.com/MSIChowdhury/pcr-bandit.git
cd pcr-bandit

# Build the Docker image (first time: ~15 minutes)
docker build -t pcr-bandit:latest .

# Verify GPU access
docker run --gpus all --rm pcr-bandit:latest nvidia-smi
```

### 2. Run One-Command Setup (Recommended)

```bash
bash scripts/setup.sh
```

This builds the image, verifies GPU passthrough, and tests the Python environment.

### 3. Download KITTI Odometry Dataset

```bash
# KITTI requires free registration at:
# http://www.cvlibs.net/datasets/kitti/eval_odometry.php
# Download: "Velodyne laser data" (sequences 00-10, ~22GB)

# Mount at /data/kitti when running the container:
export KITTI_PATH=/path/to/your/kitti
```

### 4. Build CUDA Kernels

```bash
docker run --gpus all --rm -it \
  -v $(pwd):/workspace \
  -v $KITTI_PATH:/data/kitti:ro \
  --name pcr-bandit-dev \
  pcr-bandit:latest bash

# Inside container:
cmake -B build -GNinja -DCMAKE_CUDA_ARCHITECTURES="80;100"
ninja -C build
```

### 5. Run Full Pipeline

```bash
# Phase A: fingerprint extraction benchmark
bash scripts/run_all.sh A

# Phase B: Optuna kernel search
bash scripts/run_all.sh B

# Full pipeline (all phases)
bash scripts/run_all.sh ALL
```

### 6. Reproduce Key Result (Phase D)

```bash
docker run --gpus all --rm \
  -v $(pwd):/workspace \
  -v $KITTI_PATH:/data/kitti:ro \
  pcr-bandit:latest \
  python /workspace/src/evaluation/benchmark.py \
    --config /workspace/configs/experiment_config.yaml \
    --bandit-state /workspace/experiments/phase_c_bandit/checkpoints/final.npz \
    --mode bandit \
    --sequences 7 8 9 10 \
    --output-dir /workspace/results
```

---

## Repository Structure

```
pcr-bandit/
│
├── Dockerfile                   ← THE reproducible environment (CUDA 12.8)
├── docker-compose.yml           ← Dev convenience wrapper
├── CMakeLists.txt               ← Dual-arch build: sm_80 (A100) + sm_100 (5080)
├── CLAUDE.md                    ← Autonomous agent operating manual + task tracker
│
├── src/
│   ├── kernels/
│   │   ├── voxel_icp.cu         ← Cluster-aware voxel ICP (FP16/FP8/FP4 dispatch)
│   │   ├── voxel_icp.cuh        ← KernelConfig, PointCloud, ICPResult structs
│   │   ├── fingerprint.cu       ← GPU geometric fingerprint extractor
│   │   └── precision_icp.cuh    ← FP16/FP8/FP4 typed abstractions
│   │
│   ├── autotuner/
│   │   ├── bandit.py            ← LinUCB (select, update, C++ header export)
│   │   ├── search_space.py      ← 432-action KernelConfig space
│   │   ├── fingerprint_cpu.py   ← CPU fingerprint + latency benchmark CLI
│   │   └── reward.py            ← Multi-objective reward + Pareto sweep
│   │
│   ├── baselines/
│   │   ├── pcl_icp.cpp          ← PCL CPU ICP (Baseline 1)
│   │   ├── optuna_static.py     ← Bayesian static autotuner (Baseline 2)
│   │   └── van_icp_wrapper.py   ← VAN-ICP GPU wrapper (Baseline 3)
│   │
│   ├── profiling/
│   │   ├── nvml_logger.py       ← NVML energy logger (A100-aware)
│   │   ├── roofline.py          ← Roofline model plotter
│   │   └── nsight_parser.py     ← Nsight Compute CSV → arithmetic intensity
│   │
│   ├── evaluation/
│   │   ├── kitti_loader.py      ← KITTI Velodyne .bin loader
│   │   ├── benchmark.py         ← Full benchmark runner
│   │   └── pareto.py            ← Pareto frontier computation + plots
│   │
│   └── transfer/
│       └── arch_transfer.py     ← A100 → RTX 5080 transfer study
│
├── configs/
│   ├── search_space.yaml        ← 432-action space definition
│   ├── bandit_config.yaml       ← LinUCB α, reward weights, training settings
│   └── experiment_config.yaml   ← Dataset paths, Optuna settings, metrics
│
├── experiments/
│   ├── phase_a_data/            ← Synthetic cloud generation + fingerprint logs
│   ├── phase_b_optuna/          ← Optuna study DB + landscape plots
│   ├── phase_c_bandit/          ← Bandit checkpoints + training logs
│   └── phase_d_eval/            ← Final evaluation outputs
│
├── results/
│   ├── figures/                 ← All paper figures (PDF + PNG, always committed)
│   ├── tables/                  ← LaTeX tables (auto-generated)
│   └── csvs/                    ← Raw benchmark data (always committed)
│
├── paper/
│   ├── main.tex                 ← Paper draft (IEEE double-column format)
│   └── refs.bib                 ← BibTeX references
│
└── scripts/
    ├── setup.sh                 ← One-command: build image + verify GPU
    ├── run_all.sh               ← Full pipeline (--phase A|B|C|D|ALL)
    └── sync_results.sh          ← Pull results from LEAP2 cluster via rsync
```

---

## Implementation Phases

| Phase | Goal | Status |
|:---|:---|:---:|
| **A** · Data Backbone | Working data pipeline, fingerprint extractor, all baselines | 🟡 In Progress |
| **B** · Kernel + Search | Template CUDA kernel, Optuna landscape mapping, roofline | ⬜ Pending |
| **C** · Bandit Training | LinUCB policy training on A100, Pareto frontier data | ⬜ Pending |
| **D** · Evaluation + Paper | Full benchmarks, transfer study, paper draft | ⬜ Pending |

### Phase A Checklist
```
[x] Create GitHub repo, initial README, .gitignore
[~] Write Dockerfile (written; needs build+verify)
[~] Implement fingerprint.cu — GPU stub written; Phase B completes
[~] Implement fingerprint_cpu.py — implemented; needs benchmark run
[~] Implement kitti_loader.py — implemented; needs KITTI data to test
[ ] Generate synthetic adversarial clouds
[ ] Implement PCL CPU ICP baseline (pcl_icp.cpp written; needs compile)
[ ] Verify fingerprint latency < 0.5ms on 9800X3D
[ ] Phase A commit
```

---

## Action Space

The bandit chooses from **432 discrete kernel configurations**:

| Parameter | Values | Notes |
|:---|:---|:---|
| `cluster_size` | 1, 2, 4, 8 | Max 8 (portable Blackwell cluster limit) |
| `block_dim_x` | 128, 256 | Threads per block |
| `voxel_tile_log2` | 2, 3, 4 | DSMEM tile size (all 32-byte aligned) |
| `precision` | FP16, FP8, FP4 | Bandit learns per-geometry |
| `voxel_size` | 0.1m, 0.25m, 0.5m | Spatial resolution |
| `max_iters` | 20, 50 | ICP iteration limit |

Total: 4 × 2 × 3 × 3 × 3 × 2 = **432 actions**

---

## Evaluation Metrics

### Registration Quality
- **RTE** — Relative Translation Error (m), from KITTI ground truth
- **RRE** — Relative Rotation Error (°)
- **Convergence Rate** — % of runs converging within `max_iters`

### Performance
- **Latency** — `cudaEvent_t` wall-clock, 100-run median (ms)
- **Throughput** — frames per second

### Energy *(A100 LEAP2 only)*
- **Energy per frame** — `pynvml.nvmlDeviceGetTotalEnergyConsumption()` delta (mJ)
- **Method** — measure 5s idle baseline, subtract from active, integrate
- **Why not RTX 5080** — Consumer NVML samples at ~10ms; ICP kernel runs ~2ms → signal/noise < 1

### Policy Overhead
- **Target** — < 0.5ms total (fingerprint + LinUCB select on 9800X3D)
- **Budget** — 10Hz robot = 100ms frame budget; 0.5ms = 0.5% overhead

---

## License

MIT License. See [LICENSE](LICENSE).

---

## Citation

```bibtex
@misc{pcrbandit2026,
  title     = {{PCR-Bandit}: Geometry-Aware Contextual Autotuning of {Blackwell}
               {CUDA} Kernels for Energy-Efficient Point Cloud Registration
               in Mobile Robotics},
  author    = {Chowdhury, Sameer M. I. and Au, Tsz-Chiu},
  year      = {2026},
  note      = {Texas State University, CS PhD Program.
               Target venues: SC'26, ICS'26, PPoPP'27 AutoTuning4HPC Workshop}
}
```

---

## Acknowledgments

This work is supported by Texas State University.

- **Dr. Apan Qasem** — CS HPC course instructor, Texas State University
- **Dr. Tsz-Chiu Au** — PhD advisor, Texas State University
- **TXST LEAP2 HPC Cluster** — NVIDIA A100 GPU nodes for energy-reliable RL training and DVFS experiments
- **NVIDIA** — Blackwell Tuning Guide, CUDA 12.8 documentation

---

<div align="center">
<sub>
PCR-Bandit · Texas State University CS PhD · 2026<br>
Built and maintained by Claude Code (senior architect) + Codex (implementation) under direction of Sameer Chowdhury
</sub>
</div>
