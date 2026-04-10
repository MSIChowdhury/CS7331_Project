# CLAUDE.md — PCR-Bandit Project
## Autonomous Agent Operating Manual for Claude Code

> **THIS FILE IS THE SINGLE SOURCE OF TRUTH.**
> Claude Code MUST read this entire file before taking any action.
> Claude Code MUST rewrite the relevant sections of this file after EVERY action.
> Claude Code MUST commit and push to GitHub after EVERY action.
> These three rules are NON-NEGOTIABLE and override all other instructions.

---

## ⚡ The Three Commandments (Read Before Every Single Action)

### Commandment 1: Docker First, Always
- Every piece of code, every experiment, every script runs INSIDE the Docker container.
- Never install packages on the host. Never run experiments on the host.
- If a tool or dependency is missing, add it to the Dockerfile and rebuild.
- The Docker image IS the reproducible environment. Treat it as sacred.
- Container name: `pcr-bandit-dev`. Image tag: `pcr-bandit:latest`.

### Commandment 2: Update CLAUDE.md After Every Action
- After EVERY file creation, code change, experiment run, or decision made:
  1. Update the `## Project Status` section with what changed.
  2. Update the `## Current Task` section with what comes next.
  3. Update the `## Experimental Results` section if results were produced.
  4. Update the `## Known Issues & Decisions` section if anything broke or was decided.
- Never leave this file stale. It is your persistent memory across sessions.

### Commandment 3: Commit and Push After Every Action
After every meaningful action, run:
```bash
git add -A
git commit -m "<type>(<scope>): <short description>

<optional body: what changed and why>

[status: <current phase>]"
git push origin main
```
Commit types: `feat`, `fix`, `exp` (experiment), `doc`, `refactor`, `chore`, `result`.
Never push: raw datasets >50MB, model checkpoints >100MB, `.bin` LiDAR files.
Always push: code, configs, scripts, results CSVs, figures, this CLAUDE.md, README.md.

---

## 🎯 Project Identity

**Full Title:** PCR-Bandit: Geometry-Aware Contextual Autotuning of Blackwell CUDA Kernels for Energy-Efficient Point Cloud Registration in Mobile Robotics

**One-Sentence Hypothesis:**
A lightweight contextual bandit that reads a geometric fingerprint of each incoming LiDAR point cloud and selects the optimal joint configuration of Blackwell-specific CUDA kernel parameters (cluster size, thread block dimensions, shared memory layout, mixed precision) and DVFS settings can navigate the latency-energy Pareto frontier for point cloud registration, enabling real-time operation under mobile robot energy budgets.

**Home Institution:** Texas State University — CS PhD Program
**Advisor:** Dr. Tsz-Chiu Au
**Course:** CS HPC (Dr. Apan Qasem)
**Target Venues (in priority order):**
1. SC'26 (Supercomputing) — HPC systems angle
2. ICS'26 (International Conference on Supercomputing) — HPC angle
3. PPoPP'27 AutoTuning4HPC Workshop — perfect topical fit
4. ICRA'26 / RA-L — if robotics framing is strengthened
5. IEEE TPDS — journal fallback

**GitHub Repo:** `https://github.com/[USERNAME]/pcr-bandit`
*(Update this URL once repo is created)*

---

## 📁 Repository Structure

```
pcr-bandit/
├── CLAUDE.md                    ← THIS FILE — always update
├── README.md                    ← Always update, publication-quality
├── Dockerfile                   ← The ONE environment definition
├── docker-compose.yml           ← For convenience
├── .gitignore                   ← Strict: no large binaries
│
├── src/
│   ├── kernels/                 ← CUDA source files
│   │   ├── voxel_icp.cu         ← Cluster-aware voxel ICP kernel
│   │   ├── voxel_icp.cuh        ← Header
│   │   ├── fingerprint.cu       ← Geometric fingerprint extractor
│   │   └── precision_icp.cuh    ← FP4/FP8/FP16 templated variants
│   ├── autotuner/
│   │   ├── bandit.py            ← LinUCB contextual bandit
│   │   ├── search_space.py      ← Action space definition
│   │   ├── fingerprint_cpu.py   ← CPU-side fingerprint (9800X3D)
│   │   └── reward.py            ← Multi-objective reward: latency + energy
│   ├── baselines/
│   │   ├── pcl_icp.cpp          ← PCL CPU baseline
│   │   ├── optuna_static.py     ← Bayesian static autotuner baseline
│   │   └── van_icp_wrapper.py   ← VAN-ICP GPU baseline wrapper
│   ├── profiling/
│   │   ├── nvml_logger.py       ← Energy logging via NVML
│   │   ├── roofline.py          ← Roofline model generator
│   │   └── nsight_parser.py     ← Parse Nsight Compute CSV outputs
│   ├── evaluation/
│   │   ├── kitti_loader.py      ← KITTI Odometry dataset loader
│   │   ├── benchmark.py         ← Full benchmark runner
│   │   └── pareto.py            ← Pareto frontier computation & plotting
│   └── transfer/
│       └── arch_transfer.py     ← RTX 5080 → A100 transfer study
│
├── configs/
│   ├── search_space.yaml        ← Kernel parameter action space
│   ├── bandit_config.yaml       ← LinUCB hyperparameters
│   └── experiment_config.yaml   ← Dataset paths, run settings
│
├── experiments/
│   ├── phase_a_data/            ← Data generation scripts & outputs
│   ├── phase_b_optuna/          ← Optuna search logs
│   ├── phase_c_bandit/          ← Bandit training logs
│   └── phase_d_eval/            ← Final evaluation results
│
├── results/
│   ├── figures/                 ← All paper figures (PDF + PNG)
│   ├── tables/                  ← LaTeX tables (auto-generated)
│   └── csvs/                    ← Raw result data
│
├── paper/
│   ├── main.tex                 ← Paper draft (IEEE format)
│   ├── refs.bib
│   └── figures/                 ← Symlink to results/figures
│
└── scripts/
    ├── setup.sh                 ← One-command environment setup
    ├── run_all.sh               ← Full pipeline in one command
    └── sync_results.sh          ← Pull results from LEAP2 cluster
```

---

## 🐳 Docker Environment

### Dockerfile Target Spec
```dockerfile
# Base: NVIDIA CUDA 12.8 with Blackwell SM_100 support
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

# Python 3.11, PyTorch 2.x, CUDA toolkit
# Key packages: open3d, python-pcl, optuna, scikit-learn,
#               pynvml, matplotlib, pandas, scipy, onnxruntime
# Build tools: cmake, ninja, nvcc targeting sm_86 (RTX5080=sm_100 with fallback)
```

### Docker Commands (use these, never raw python/cmake on host)
```bash
# Build image
docker build -t pcr-bandit:latest .

# Run interactive dev session (with GPU passthrough)
docker run --gpus all --rm -it \
  -v $(pwd):/workspace \
  -v /path/to/kitti:/data/kitti:ro \
  --name pcr-bandit-dev \
  pcr-bandit:latest bash

# Run a specific script
docker run --gpus all --rm \
  -v $(pwd):/workspace \
  -v /path/to/kitti:/data/kitti:ro \
  pcr-bandit:latest python /workspace/src/evaluation/benchmark.py

# Check GPU visibility inside container
docker run --gpus all --rm pcr-bandit:latest nvidia-smi
```

### Critical: Compute Capability Targets
- RTX 5080 (GB203): `sm_100` — requires CUDA 12.8+
- LEAP2 A100 (GA100): `sm_80`
- CMake must compile for BOTH: `-gencode arch=compute_80,code=sm_80 -gencode arch=compute_100,code=sm_100`
- This enables the architecture transfer study without recompiling.

---

## 🔬 Technical Architecture

### The Core Innovation (What Makes This Novel)

**Problem:** ICP/PCR performance varies wildly with point cloud geometry (sparse vs. dense, uniform vs. clustered). Standard libraries use static "one-size-fits-all" kernel configs. Prior autotuning work uses either: (a) offline Bayesian search (not adaptive to runtime geometry), or (b) RL for the *registration quality* (not for *hardware configuration*).

**Our Approach:** A contextual bandit that maps `geometric_fingerprint(P) → kernel_config` at runtime, choosing jointly over:
- CUDA cluster size (1–8 blocks, Blackwell-portable max)
- Thread block dimensions
- Precision tier (FP16 / FP8 / FP4) — learned, not assumed
- Shared memory layout (voxel grid tile size)
- DVFS setting (core + memory clock pair, if on LEAP2)

**Key Architectural Decisions & Why:**

| Decision | What We Do | Why NOT the Alternative |
|---|---|---|
| Spatial DS | Cluster-aware voxel grid in DSMEM | kd-tree is pointer-chasing: incompatible with DSMEM coalescing requirements |
| RL Algorithm | LinUCB contextual bandit | PPO needs trajectories; action space is small/discrete (~500–2000 configs); bandit has formal regret bounds |
| Precision | Agent *chooses* FP4/FP8/FP16 per call | FP8 on GB203 is empirically slower than Hopper; static FP8 assumption will fail |
| Energy Measurement | Train on LEAP2 A100 (NVML reliable); profile on 5080 | Consumer RTX NVML samples at ~10ms; ICP kernel runs in ~2ms; noise-dominated |
| DVFS | Co-optimize on LEAP2; freeze on 5080 | Consumer GPU DVFS has limited discrete levels vs. datacenter cards |
| V-Cache Role | CPU fingerprint extraction only (irregular spatial queries) | Octree/fingerprint computation IS cache-bound irregular access — this is the right workload |

### The Voxel Grid + DSMEM Architecture (Critical Fix from Evaluation)

**Why this works:** Partition 3D space into a regular voxel grid. Each thread block cluster owns a spatial partition. Queries to neighboring voxels become DSMEM reads (low latency, coalesced) rather than global memory fetches.

```
Traditional kd-tree ICP:          Cluster-Aware Voxel ICP:
  Thread → random pointer chase      Thread Block Cluster → owns 3D partition
  → L2 miss → DRAM fetch             → Neighbor voxel in DSMEM of sibling block
  → serialized, irregular            → Coalesced 32-byte aligned DSMEM access
```

DSMEM access patterns MUST be coalesced and 32-byte aligned. Design all voxel tile sizes as multiples of 32 bytes. This is the key Blackwell-specific insight.

### The Geometric Fingerprint (RL State)

Computed CPU-side on the 9800X3D using its 3D V-Cache (beneficial for irregular spatial queries):

```python
fingerprint = {
    "density_mean": float,       # mean points per unit volume
    "density_std": float,        # density variance (uneven = harder)
    "local_entropy": float,      # spatial entropy via voxel occupancy
    "centroid_distribution": [float x 3],  # normalized centroid spread
    "point_count": int,          # total N
    "cluster_ratio": float,      # ratio of dense clusters to sparse regions
    "bbox_volume": float,        # scene scale
}
# → 8-dim feature vector, normalized → input to LinUCB
```

Fingerprint computation budget: < 0.5ms on 9800X3D (measure and report this).

### LinUCB Contextual Bandit

```python
# For each incoming point cloud:
# 1. Extract fingerprint x ∈ R^8
# 2. LinUCB selects action a* = argmax_a (θ_a^T x + α * sqrt(x^T A_a^{-1} x))
# 3. Execute kernel with config a*
# 4. Observe reward r = -(α_w * latency_ms + β_w * energy_mJ)
# 5. Update A_a, b_a

# α controls exploration-exploitation
# α_w, β_w are the user-set Sprint/Limp-Home weights
```

This has O(d²) per update (d=8), runs in microseconds, provably sublinear regret.

---

## 🗺️ Implementation Phases

### Phase A: Data Backbone & Fingerprint Extraction
**Goal:** Working data pipeline + fingerprint extractor + all baselines running.

Tasks:
1. `[ ]` Create GitHub repo, initial README, .gitignore
2. `[ ]` Write Dockerfile targeting CUDA 12.8 + sm_100 + sm_80
3. `[ ]` Implement `fingerprint.cu` — GPU-accelerated fingerprint for large clouds
4. `[ ]` Implement `fingerprint_cpu.py` — CPU version (9800X3D)
5. `[ ]` Implement `kitti_loader.py` — load KITTI Velodyne .bin sequences
6. `[ ]` Generate synthetic adversarial clouds: sparse, dense, bimodal, noisy
7. `[ ]` Implement PCL CPU ICP baseline
8. `[ ]` Verify fingerprint latency < 0.5ms on CPU
9. `[ ]` Commit: Phase A complete

**Deliverable:** All data pipelines working inside Docker. Fingerprint extraction benchmarked.

### Phase B: Kernel Implementation & Search Space Mapping
**Goal:** Template CUDA voxel-ICP kernel + Optuna search mapping the performance landscape.

Tasks:
1. `[ ]` Implement `voxel_icp.cu` — cluster-aware voxel grid with DSMEM
2. `[ ]` Implement `precision_icp.cuh` — FP16/FP8/FP4 templated variants
3. `[ ]` Define `search_space.yaml` — all tunable parameters and their ranges
4. `[ ]` Run 200-trial Optuna search on RTX 5080 (latency only) — map performance cliff
5. `[ ]` Run 200-trial Optuna search on LEAP2 A100 (latency + energy) — map energy sweet spot
6. `[ ]` Generate roofline model on both architectures with Nsight Compute
7. `[ ]` Characterize FP4/FP8/FP16 performance on RTX 5080 — this is a finding
8. `[ ]` Commit: Phase B complete

**Deliverable:** Performance landscape plots. Roofline models. FP8 characterization figure.

### Phase C: Bandit Training & Policy Learning
**Goal:** Trained LinUCB policy that generalizes across point cloud geometries.

Tasks:
1. `[ ]` Implement `bandit.py` — LinUCB with per-action feature tracking
2. `[ ]` Implement `reward.py` — multi-objective reward with α_w/β_w weight sweeping
3. `[ ]` Implement `nvml_logger.py` — energy logging wrapper
4. `[ ]` Train bandit on LEAP2 A100 (energy-reliable environment)
5. `[ ]` Evaluate policy overhead — must be < 0.5ms on 9800X3D
6. `[ ]` Export policy to C++ header via simple lookup table (ONNX is overkill for LinUCB)
7. `[ ]` Sweep α_w/β_w to trace full Pareto frontier
8. `[ ]` Commit: Phase C complete

**Deliverable:** Trained policy. Policy overhead analysis. Pareto frontier data.

### Phase D: Evaluation, Baselines, Transfer Study
**Goal:** Full comparison table + architecture transfer + paper-ready results.

Tasks:
1. `[ ]` Run on KITTI Odometry sequences 00–10
2. `[ ]` Benchmark vs. PCL CPU ICP (baseline 1)
3. `[ ]` Benchmark vs. static Optuna-tuned config (baseline 2 — best static config)
4. `[ ]` Benchmark vs. VAN-ICP (baseline 3 — closest GPU competitor)
5. `[ ]` Zero-shot transfer: policy trained on A100, run on RTX 5080 — measure degradation
6. `[ ]` Transfer study: fine-tune on 5080 with 50 episodes — measure recovery
7. `[ ]` Robot simulation: integrate into ROS2 node, measure real-time capability at 10Hz
8. `[ ]` Generate all paper figures (Pareto plot, speedup table, roofline, fingerprint correlation)
9. `[ ]` Write paper draft in `paper/main.tex`
10. `[ ]` Commit: Phase D complete

**Deliverable:** Full results. Paper draft. All figures publication-ready.

---

## 📊 Project Status

**Current Phase:** PHASE A — Scaffolding Complete
**Last Updated:** 2026-04-09
**Last Action:** Full publication-quality README.md written per CLAUDE.md guidelines (title/badges,
  abstract, results table, ASCII architecture, tech innovation table, fingerprint table, hardware
  targets, Quick Start, repo structure, phase checklist, action space table, metrics, citation,
  acknowledgments). Architecture SVG created at results/figures/architecture.svg.
**Next Action:** Build Docker image → verify GPU access → run fingerprint_cpu.py benchmark
  → verify <0.5ms latency budget on 9800X3D

### Phase Completion Tracker
```
Phase A: Data Backbone         [~] 1/9  tasks complete
  [x] 1. Create GitHub repo, initial README, .gitignore — scaffolding committed
  [ ] 2. Write Dockerfile — WRITTEN, needs build+verify inside Docker
  [ ] 3. Implement fingerprint.cu — STUB written, needs Phase B CUDA build
  [ ] 4. Implement fingerprint_cpu.py — IMPLEMENTED, needs benchmark run
  [ ] 5. Implement kitti_loader.py — IMPLEMENTED, needs data to test
  [ ] 6. Generate synthetic adversarial clouds — not yet implemented
  [ ] 7. Implement PCL CPU ICP baseline — pcl_icp.cpp stub written
  [ ] 8. Verify fingerprint latency < 0.5ms — needs Docker + benchmark run
  [ ] 9. Commit: Phase A complete

Phase B: Kernel + Search       [ ] 0/8  tasks complete
Phase C: Bandit Training       [ ] 0/8  tasks complete
Phase D: Evaluation + Paper    [ ] 0/10 tasks complete
```

### Environment Status
```
Docker image built:       [ ] No  ← NEXT: docker build -t pcr-bandit:latest .
CUDA 12.8 verified:       [ ] No
RTX 5080 visible:         [ ] No
KITTI data mounted:       [ ] No
LEAP2 access configured:  [ ] No
GitHub repo created:      [ ] No  ← Update GitHub Repo URL in Project Identity section
```

### Files Created in This Session
```
Dockerfile                           ← CUDA 12.8, sm_80+sm_100, Python 3.11
docker-compose.yml                   ← Dev convenience wrapper
CMakeLists.txt                       ← cmake dual-arch build (sm_80 + sm_100)
README.md                            ← Publication-quality, all sections present
.gitignore                           ← Project-specific rules appended
scripts/setup.sh                     ← One-command setup + GPU verify
scripts/run_all.sh                   ← Full pipeline runner (phase flag)
scripts/sync_results.sh              ← LEAP2 → local rsync
configs/search_space.yaml            ← 432-action space defined
configs/bandit_config.yaml           ← LinUCB hyperparameters
configs/experiment_config.yaml       ← Dataset paths + run settings
src/kernels/voxel_icp.cu             ← Cluster-aware ICP stub (FP16/FP8/FP4)
src/kernels/voxel_icp.cuh            ← Header with all structs
src/kernels/fingerprint.cu           ← GPU fingerprint extractor stub
src/kernels/precision_icp.cuh        ← FP16/FP8/FP4 templated types
src/autotuner/fingerprint_cpu.py     ← CPU fingerprint (V-Cache optimized) + benchmark
src/autotuner/bandit.py              ← LinUCB (select, update, export C++ header)
src/autotuner/search_space.py        ← 432 KernelConfig actions
src/autotuner/reward.py              ← Multi-objective reward + Pareto sweep
src/evaluation/kitti_loader.py       ← KITTI .bin loader + consecutive-pair iterator
src/evaluation/benchmark.py          ← Full benchmark runner
src/evaluation/pareto.py             ← Pareto frontier computation + matplotlib plot
src/profiling/nvml_logger.py         ← NVML energy logger (A100-aware)
src/profiling/roofline.py            ← Roofline model plotter
src/profiling/nsight_parser.py       ← Nsight Compute CSV parser
src/baselines/pcl_icp.cpp            ← PCL CPU ICP baseline
src/baselines/optuna_static.py       ← Optuna static autotuner (Phase B)
src/baselines/van_icp_wrapper.py     ← VAN-ICP baseline wrapper
src/transfer/arch_transfer.py        ← A100 → RTX 5080 transfer study
```

---

## 📈 Experimental Results

*(Claude Code fills this section as experiments complete)*

### Fingerprint Extraction Latency
| Platform | Method | Latency (ms) | Status |
|---|---|---|---|
| 9800X3D (CPU) | Python naive | — | Not run |
| 9800X3D (CPU) | V-Cache optimized | — | Not run |
| RTX 5080 (GPU) | CUDA kernel | — | Not run |

**Target:** < 0.5ms on CPU to stay within robot perception budget.

### FP4/FP8/FP16 Characterization on RTX 5080 (Phase B Finding)
| Precision | Throughput (GFLOPS) | vs FP16 | Notes |
|---|---|---|---|
| FP16 | — | baseline | — |
| FP8 | — | — | Expected: may underperform vs. Hopper |
| FP4 | — | — | New on Blackwell consumer silicon |

### Optuna Search Results — Performance Landscape
*(Populate after Phase B)*

### Bandit Policy Performance (Phase C)
*(Populate after Phase C)*

### Final Benchmark Table (Phase D)
| Method | Latency (ms) ↓ | Energy (mJ) ↓ | Pareto Rank | Notes |
|---|---|---|---|---|
| PCL CPU ICP | — | — | — | Baseline |
| VAN-ICP | — | — | — | GPU baseline |
| Static Optuna | — | — | — | Best fixed config |
| **PCR-Bandit (Ours)** | — | — | — | — |

### Architecture Transfer Study (Phase D)
| Policy Trained On | Tested On | Pareto Gap vs. Oracle | Notes |
|---|---|---|---|
| A100 | A100 | 0% | Oracle |
| A100 | RTX 5080 | — | Zero-shot transfer |
| A100 + 50ep fine-tune | RTX 5080 | — | Fine-tuned |

---

## ⚠️ Known Issues & Decisions

### Open Issues
*(Claude Code adds here whenever something breaks or is unclear)*

### Closed Decisions
| Decision | Choice | Rationale |
|---|---|---|
| RL Algorithm | LinUCB contextual bandit | Action space ~500–2000 discrete configs; bandit has formal regret bounds; PPO needs trajectories and is overkill |
| Spatial Data Structure | Cluster-aware voxel grid (DSMEM) | kd-tree is pointer-chasing — incompatible with 32-byte coalesced DSMEM access required for performance |
| Precision Strategy | Agent *learns* per-invocation precision | FP8 on GB203/RTX5080 is empirically unstable (see Dissecting Blackwell, arXiv 2507.10789); cannot assume FP8 always wins |
| Energy Measurement | Train on LEAP2 A100; profile on 5080 | Consumer RTX NVML samples at ~10ms; ICP runs ~2ms; signal is noise-dominated on consumer GPU |
| DSMEM Access Pattern | 32-byte aligned, coalesced voxel tiles | Per Blackwell Tuning Guide: non-unit stride in DSMEM must be avoided |
| Cluster Size Limit | Max 8 (portable) on RTX 5080 | CUDA spec: max portable cluster size is 8; B200 supports 16 but we're on GB203 |
| Policy Overhead Budget | Must be < 0.5ms (10Hz robot = 100ms budget) | Real-time constraint for mobile robotics |

---

## 📚 Key References to Cite

*(Claude Code must never fabricate references. Add new relevant papers here as found.)*

```bibtex
@article{van_icp_2025,
  title={Accelerating Nearest Neighbor Search in 3D Point Cloud Registration on GPUs},
  journal={ACM TACO},
  year={2025},
  note={VAN-ICP: 2.7x-13.4x speedup over PCL via voxelization → our baseline 3}
}

@inproceedings{cud_ars_2023,
  title={Accurate Global Point Cloud Registration Using GPU-Based Parallel Angular Radon Spectrum},
  journal={MDPI Sensors},
  year={2023}
}

@article{dvfs_autotuning_2022,
  title={Going green: optimizing GPUs for energy efficiency through model-steered auto-tuning},
  note={Kernel Tuner + DVFS — MUST differentiate: they do offline static tuning, we do online adaptive}
}

@article{blackwell_microbench_2025,
  title={Dissecting the NVIDIA Blackwell Architecture with Microbenchmarks},
  year={2025},
  note={arXiv 2507.10789 — cite for FP8 instability finding on GB203; confirms our precision-learning motivation}
}

@article{dl_pcr_survey_2025,
  title={Deep Learning-Based Point Cloud Registration: A Comprehensive Survey and Taxonomy},
  year={2025},
  note={arXiv 2404.13830 — cite to distinguish RL-for-registration from RL-for-kernel-config}
}

@article{rl_dvfs_edge_2024,
  title={Energy-Efficient Computation with DVFS using Deep Reinforcement Learning for Multi-Task Systems in Edge Computing},
  year={2024},
  note={arXiv 2409.19434 — RL+DVFS on Jetson; our differentiation: GPU kernel-level, not OS-level}
}

@manual{blackwell_tuning_guide,
  title={NVIDIA Blackwell Tuning Guide},
  organization={NVIDIA},
  note={DSMEM coalescing requirements; cluster size limits; shared memory per SM = 228KB on cc10.0}
}
```

---

## 🛠️ Coding Standards

### CUDA Kernels
```cuda
// All kernels must:
// 1. Be templated on precision: template<typename T>
// 2. Accept cluster size as template param: template<int CLUSTER_SIZE>
// 3. Include a static_assert verifying CLUSTER_SIZE <= 8 (portable Blackwell limit)
// 4. Use __cluster_dims__ attribute for cluster launch
// 5. Assert 32-byte alignment for all DSMEM tile sizes
// 6. Have a companion Python wrapper that measures latency + energy

// Example cluster launch pattern:
cudaLaunchConfig_t config = {0};
config.gridDim = grid;
config.blockDim = block;
cudaLaunchAttribute attr;
attr.id = cudaLaunchAttributeClusterDimension;
attr.val.clusterDim.x = CLUSTER_SIZE;
config.attrs = &attr;
config.numAttrs = 1;
cudaLaunchKernelEx(&config, voxel_icp_kernel<T, CLUSTER_SIZE>, ...);
```

### Python
- Use type hints everywhere.
- Dataclasses for configs, never raw dicts passed around.
- All experiment results saved to `results/csvs/` immediately as they are produced — never lost.
- Every script accepts `--config <path>` and `--output-dir <path>` arguments.
- Log with Python `logging` module, not print statements.

### Git Commit Message Format
```
feat(kernels): add FP8 templated voxel ICP kernel

Implements cluster-aware voxel grid ICP with FP8 precision path.
Cluster size up to 8 (portable Blackwell limit).
DSMEM tile sizes are 32-byte aligned.

[status: phase-b-in-progress]
```

---

## 🔄 Claude Code Workflow Loop

This is the exact loop Claude Code must follow for EVERY action:

```
1. READ this CLAUDE.md fully.
2. Check current phase + next action from "Project Status".
3. Execute the next task (always inside Docker).
4. If something breaks: document in "Known Issues", decide fix, document decision.
5. UPDATE this CLAUDE.md:
   - Update "Project Status" section
   - Update "Current Phase" and "Last Action" and "Next Action"
   - Update "Experimental Results" if results were produced
   - Update checklist (mark completed tasks with [x])
6. UPDATE README.md (see README guidelines below).
7. git add -A && git commit -m "..." && git push origin main
8. Report to Sameer what was done, what's next, and any decisions that need his input.
```

### When to Pause and Ask Sameer
Always pause and ask before:
- Deleting any data or results
- Changing the research hypothesis or scope
- Choosing between two approximately equal technical approaches
- Spending > 6 hours of compute on a single experiment
- Submitting or publishing anything

Never pause for: routine coding, standard debugging, updating documentation, committing, running experiments within the defined Phase scope.

---

## 📝 README.md Guidelines

The README.md must always look like a top-venue GitHub repo. It must contain:

1. **Title, badges** (build status, paper link when available, license)
2. **One-paragraph abstract** — always current with actual results
3. **Results figure** — the Pareto frontier plot (or placeholder) — update with real results as produced
4. **Comparison table** — always current with latest benchmark numbers
5. **Architecture diagram** — system overview (create as SVG in `results/figures/architecture.svg`)
6. **Quick Start** — `docker build` + `docker run` one-liner to reproduce key result
7. **Citation** — BibTeX entry (even before paper is published, use arXiv format)
8. **Project Status** — progress bar or checklist matching this CLAUDE.md
9. **Acknowledgments** — Dr. Apan Qasem (HPC course), Dr. Tsz-Chiu Au (advisor), TXST LEAP2

Update README.md after every phase completion and every significant result.

---

## 🖥️ Hardware Reference

### Primary Development Machine
```
GPU:    NVIDIA GeForce RTX 5080 (GB203, Blackwell, sm_100)
        16GB GDDR7, 228KB shared mem/SM, 5th-gen Tensor Cores (FP4/FP8/FP16)
        Max portable cluster size: 8
        IMPORTANT: Consumer GPU — NVML power sampling ~10ms resolution
CPU:    AMD Ryzen 9 9800X3D (3D V-Cache — use for fingerprint extraction)
RAM:    [Update when known]
OS:     Ubuntu [Update when known]
CUDA:   12.8+ required for sm_100 support
Driver: 565+ required for Blackwell
```

### TXST LEAP2 Cluster
```
GPU:    NVIDIA A100 (GA100, Ampere, sm_80)
        NVML power: millijoule resolution, reliable for RL training
        DVFS: Full control via NVML (unlike consumer RTX)
        USE THIS for: energy measurement, DVFS optimization, RL training
Access: [Update with SSH config / SLURM details when set up]
```

### CUDA Target Architecture Flags
```cmake
-gencode arch=compute_80,code=sm_80   # LEAP2 A100
-gencode arch=compute_100,code=sm_100  # RTX 5080 (requires CUDA 12.8+)
# Both must be in every Makefile/CMakeLists.txt
```

---

## 📦 Dataset Management

### KITTI Odometry (Primary Benchmark)
- **Download:** `http://www.cvlibs.net/datasets/kitti/eval_odometry.php`
- **What to download:** Velodyne laser data (sequences 00–10) — `.bin` files
- **Size:** ~22GB total — DO NOT commit to git
- **Mount path in Docker:** `/data/kitti/` (read-only volume mount)
- **Sequences to use:**
  - Training/bandit learning: 00–06
  - Evaluation: 07–10 (held out)

### Synthetic Adversarial Clouds
- **Generated by:** `src/experiments/phase_a_data/synthetic_gen.py`
- **Types:** sparse, dense, bimodal, noisy, partially occluded
- **Size:** ~500MB — DO NOT commit to git; store in `experiments/phase_a_data/`
- **Parameters:** documented in `configs/experiment_config.yaml`

### .gitignore Rules for Data
```gitignore
# Large data — never commit
*.bin
*.pcd
data/
experiments/phase_a_data/clouds/
experiments/phase_b_optuna/checkpoints/
# Results — always commit
results/csvs/*.csv
results/figures/*.pdf
results/figures/*.png
results/tables/*.tex
```

---

## 🔬 Evaluation Metrics (Exactly How We Measure Everything)

### Registration Quality
- **RTE** (Relative Translation Error): meters — from KITTI ground truth poses
- **RRE** (Relative Rotation Error): degrees
- **Convergence Rate:** % of runs converging within 50 iterations

### Performance
- **Latency:** wall-clock kernel time via `cudaEvent_t` timestamps, 100-run median
- **Throughput:** frames/second

### Energy (on LEAP2 A100 only — reliable)
- **Energy per frame:** millijoules, measured via `pynvml.nvmlDeviceGetTotalEnergyConsumption()`
- **Method:** measure baseline idle power for 5s, subtract from active; integrate over kernel
- **DO NOT** report energy from RTX 5080 (10ms sampling noise >> 2ms kernel runtime)

### Policy Overhead
- **Latency:** fingerprint extraction time + LinUCB inference time
- **Measured on:** 9800X3D CPU (the robot's compute node)
- **Target:** < 0.5ms total

### Pareto Frontier
- Sweep `α_w` from 0 (energy only) to 1 (latency only) in 0.1 increments
- For each weight, report the optimal bandit config
- Plot as 2D Pareto curve: x=latency, y=energy, one point per weight setting
- Include baselines on same plot for direct comparison

---

## 🚦 Pre-Submission Checklist

Before submitting to any venue, verify ALL of the following:

```
[ ] All experiments run inside Docker container documented in Dockerfile
[ ] Dockerfile is in repo and image builds from scratch with: docker build -t pcr-bandit:latest .
[ ] KITTI download instructions in README (we cannot distribute, only script the download)
[ ] Every result in the paper can be reproduced with: bash scripts/run_all.sh
[ ] FP8 instability finding on RTX 5080 documented and cited (arXiv 2507.10789)
[ ] DSMEM coalescing requirement justified in paper text
[ ] Cluster size ≤ 8 constraint stated and justified
[ ] Policy overhead measured and reported (must be < 0.5ms)
[ ] Energy results ONLY from A100 LEAP2 — clearly stated in paper
[ ] Comparison table includes all three baselines (PCL, static Optuna, VAN-ICP)
[ ] Transfer study included (A100 policy → RTX 5080)
[ ] Roofline models in paper for both architectures
[ ] All references verified to exist (no hallucinated citations)
[ ] DR. APAN QASEM acknowledged in acknowledgments
[ ] DR. TSZ-CHIU AU acknowledged in acknowledgments
[ ] TXST LEAP2 acknowledged in acknowledgments
```

---

---

## 🤝 Collaboration Notes (Claude + Codex)

**Claude's Role (Senior Engineer / Architect):**
- Designs and owns the overall system architecture
- Writes all scaffolding, CUDA kernel structure, Python module APIs
- Makes technical decisions and documents them in Known Issues & Decisions
- Reviews and integrates Codex's implementations
- Updates this CLAUDE.md after every action

**Codex's Role (Implementation Engineer):**
- Implements specific functions within the established module APIs
- Fills in TODOs marked in source files
- Runs experiments and records results in Experimental Results section
- Updates CLAUDE.md with experiment results and task completions
- Follows all Coding Standards in this file

**Shared Protocol:**
- Both agents MUST read this entire CLAUDE.md before taking any action
- Both agents MUST update the Project Status section after every action
- Both agents MUST commit and push after every meaningful action
- If Codex makes an architectural decision, it MUST document it here

---

*CLAUDE.md last updated: 2026-04-09*
*Phase: PHASE A — Scaffolding + README complete, awaiting Docker build*
*Next action: docker build -t pcr-bandit:latest . → verify GPU → run fingerprint benchmark*
