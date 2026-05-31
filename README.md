# A Study of Geometry-Aware Adaptive Kernel Configuration for LiDAR Perception on Blackwell GPUs

![Status](https://img.shields.io/badge/status-initialization-lightgrey)
![Hardware](https://img.shields.io/badge/GPU-RTX%205080%20GB203-green)
![CUDA](https://img.shields.io/badge/CUDA-12.8-blue)

An empirical study of whether LiDAR point cloud geometry predicts the best CUDA kernel configuration for ICP on NVIDIA Blackwell GPUs.

## Abstract

LiDAR-based perception is a core workload in autonomous robots and vehicles. Point cloud registration algorithms such as ICP have variable computational cost depending on scene geometry: sparse open spaces process cheaply, while dense cluttered scenes are more expensive. GPU libraries usually use static kernel configurations tuned for average-case inputs. This study measures how Blackwell primitives such as Distributed Shared Memory, FP4/FP8 Tensor Core paths, and cluster launch configuration behave on spatial workloads, then investigates whether an 8-dimensional geometric fingerprint can guide a lightweight online policy.

The project is organized around four research questions: Blackwell hardware characterization for LiDAR ICP, learnability of the performance landscape, online LinUCB policy behavior, and an exploratory visual-context correlation study.

## Key Findings

- RQ1: Pending. Phase B will report latency, p95, bandwidth utilization, L2 hit rate, GPU energy, precision behavior, roofline position, and power-cap Pareto curves.
- RQ2: Pending. Phase C will report whether geometric fingerprints predict optimal configuration better than the 1/108 random baseline.
- RQ3: Pending. Phase D will report LinUCB latency, regret, overhead, and quality guard metrics on held-out KITTI sequences 07-10.
- RQ4: Pending. Phase E will report whether CLIP visual context correlates with geometric features enough to justify follow-up work.

## Main Results

Empirical results have not been produced yet. Tables are kept in the final schema so every script writes compatible rows.

| Method | Latency (ms) | p95 (ms) | GPU energy (mJ) | BW util (%) | FLOP util (%) | FPS @ 200W | RTE (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PCL CPU ICP | - | - | - | - | - | - | - |
| VAN-ICP | - | - | - | - | - | - | - |
| Static Optuna | - | - | - | - | - | - | - |
| Random policy | - | - | - | - | - | - | - |
| LinUCB-geo | - | - | - | - | - | - | - |

## Figures

- Performance landscape: `results/figures/performance_landscape.pdf` after Phase B.
- Roofline model: `results/figures/roofline.pdf` after Phase B.
- Power-cap Pareto: `results/figures/pareto_power.pdf` after Phase B.
- Fingerprint distributions: `results/figures/fingerprint_distributions.pdf` after Phase A.

## Quick Start

Requirements: Docker, NVIDIA Container Toolkit, NVIDIA driver 565 or newer, and CUDA 12.8-compatible hardware.

```bash
docker build -t blackwell-study:latest .

docker run --gpus all --rm blackwell-study:latest nvidia-smi

docker run --gpus all --rm -it \
  -v $(pwd):/workspace \
  -v /path/to/kitti:/data/kitti:ro \
  -v /path/to/nuscenes:/data/nuscenes:ro \
  -v /sys/class/powercap:/sys/class/powercap:ro \
  --name blackwell-study-dev \
  blackwell-study:latest bash
```

Inside the container:

```bash
cmake -B build -GNinja -DCMAKE_CUDA_ARCHITECTURES=100
ninja -C build

bash scripts/run_all.sh A
```

## Datasets

KITTI Odometry is required for the course-scope study. Download Velodyne scans, left color images, and poses for sequences 00-10 from the KITTI Odometry site. Mount the dataset read-only at `/data/kitti`.

```bash
python scripts/download_kitti.py --sequences 00 01 02 03 04 05 06 07 08 09 10
```

nuScenes mini and 3DMatch are paper-extension workloads. They are scaffolded but not required for the course deliverable.

```bash
python scripts/download_nuscenes.py --version v1.0-mini
python scripts/download_3dmatch.py
```

Raw `.bin`, `.pcd`, `.ply`, checkpoints, and downloaded datasets are intentionally excluded from git. Result CSVs, figures, tables, configs, and scripts are committed.

## Repository Structure

```text
.
├── CLAUDE.md
├── README.md
├── Dockerfile
├── docker-compose.yml
├── CMakeLists.txt
├── configs/
│   ├── search_space.yaml
│   ├── policy_config.yaml
│   ├── experiment_kitti.yaml
│   ├── experiment_nuscenes.yaml
│   └── powercap_levels.yaml
├── experiments/
│   ├── phase_a_setup/
│   ├── phase_b_characterization/
│   ├── phase_c_landscape/
│   ├── phase_d_policy/
│   └── phase_e_visual/
├── results/
│   ├── csvs/
│   ├── figures/
│   └── tables/
├── scripts/
│   ├── download_kitti.py
│   ├── download_nuscenes.py
│   ├── download_3dmatch.py
│   ├── powercap_sweep.sh
│   ├── run_all.sh
│   └── setup.sh
└── src/
    ├── analysis/
    ├── baselines/
    ├── data/
    ├── fingerprint/
    ├── kernels/
    ├── metrics/
    ├── policy/
    └── search/
```

## Project Status

```text
Phase A: Setup + Workload         [~] 4/11 tasks
Phase B: RQ1 Characterization     [ ] 0/12 tasks
Phase C: RQ2 Learnability         [ ] 0/7 tasks
Phase D: RQ3 Online Policy        [ ] 0/11 tasks
Phase E: RQ4 Visual Exploratory   [ ] 0/7 tasks
Phase F: Paper + Cross-Dataset    [ ] 0/6 tasks
```

See `CLAUDE.md` for the detailed phase checklist and current project memory.

## Citation

```bibtex
@misc{blackwell_lidar_study_2026,
  title  = {A Study of Geometry-Aware Adaptive Kernel Configuration for
            LiDAR Perception on Blackwell GPUs},
  author = {Chowdhury, Sameer M. I.},
  year   = {2026}
}
```
