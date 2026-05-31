# CLAUDE.md — Blackwell LiDAR Perception Study
## Autonomous Agent Operating Manual for Claude Code

> **THIS FILE IS THE SINGLE SOURCE OF TRUTH.**
> Read this entire file before taking any action.
> Rewrite the relevant sections after EVERY action.
> Commit and push to GitHub after EVERY action.
> These three rules are NON-NEGOTIABLE and override everything else.

---

## ⚡ The Three Commandments

### Commandment 1: Docker First, Always
- Every piece of code, every experiment, every script runs INSIDE the Docker container.
- Never install packages on the host. Never run experiments on the host.
- If a dependency is missing, add it to the Dockerfile and rebuild.
- Container name: `blackwell-study-dev`. Image tag: `blackwell-study:latest`.

### Commandment 2: Update CLAUDE.md After Every Action
After every file creation, code change, or experiment run, update:
- `## Project Status` — what changed and timestamp
- `## Study Findings` — fill in every finding as results arrive
- `## Known Issues & Decisions` — log every decision and every breakage

### Commandment 3: Commit and Push After Every Action
```bash
git add -A
git commit -m "<type>(<scope>): <short description>

[status: <current phase>]"
git push origin main
```
Types: `feat`, `fix`, `exp`, `doc`, `refactor`, `chore`, `result`
Never push: raw datasets, `.bin`/`.pcd` files, checkpoints >100MB
Always push: all code, configs, scripts, CSVs, figures, CLAUDE.md, README.md

---

## 🎯 Project Identity

**Title:**
A Study of Geometry-Aware Adaptive Kernel Configuration for
LiDAR Perception on Blackwell GPUs

**What This Is:**
An empirical study, not a system paper. We measure, characterize, and
analyze. We do not claim to have built something universally better than
existing autotuners. We claim to have measured something that was not
previously measured and to report what we found — including negative
results, failure modes, and open questions.

**Motivation (one paragraph for every document):**
LiDAR-based perception is a core workload in autonomous robots and vehicles.
Point cloud registration algorithms like ICP have variable computational cost
depending on scene geometry — sparse open spaces process cheaply, dense
cluttered scenes are expensive. GPU libraries use static kernel configurations
tuned for average-case inputs. NVIDIA's Blackwell architecture introduces
hardware primitives (Distributed Shared Memory, FP4 Tensor Cores, cluster
launch control) that have never been characterized for spatial workloads.
This study investigates whether and how these primitives can be exploited
adaptively, conditioned on the geometric properties of each incoming scan.

**The Four Research Questions:**
This study is organized around four questions, each motivating the next.

```
RQ1: How do Blackwell's new hardware primitives behave on spatial
     workloads? What is the performance and energy landscape of LiDAR
     ICP across the full kernel configuration space on GB203?

RQ2: Is that landscape structured enough to be predictive? Does point
     cloud geometry correlate with optimal kernel configuration in a
     way that can be learned from data?

RQ3: Can a lightweight online policy exploit that structure at runtime
     to reduce latency and energy without offline profiling overhead?

RQ4 (Exploratory): Does visual scene context from an onboard camera
     provide additional predictive signal beyond geometric features alone?
     [This is an open question — answered empirically, not assumed.]
```

**Institution:** Texas State University — CS PhD
**Hardware:** RTX 5080 (GB203, Blackwell, sm_100) + Ryzen 9 9800X3D.
Single machine. No cluster.

**Scope Boundary:**
```
IN SCOPE (course deliverable):
  RQ1 — full hardware characterization
  RQ2 — performance landscape + learnability analysis
  RQ3 — LinUCB online policy, geometry context only
  RQ4 — correlation study only (no full system needed)

OUT OF SCOPE (paper extension, post-course):
  Full CLIP-conditioned bandit system
  Robotics simulation experiments
  Cross-dataset generalization (nuScenes, 3DMatch)
  Real or simulated robot deployment
```

**Target Venues:**
```
Course deliverable → HPC course report + presentation
Paper (primary)   → SC'26 workshop / PPoPP'27 AutoTuning4HPC / ICS'26
Paper (secondary) → RA-L (if robotics framing strengthened post-course)
```

**GitHub:** `https://github.com/MSIChowdhury/CS7331_Project`
*(Current remote; rename later if the repository is moved to `blackwell-lidar-study`.)*

---

## 📋 Study Structure → Paper Structure

Every phase of implementation maps directly to a paper section.
Never lose sight of this mapping.

```
Phase A → §2 Characterization Methodology + §3 Datasets and Workload
Phase B → §4 RQ1: Blackwell Characterization for Spatial Workloads
Phase C → §5 RQ2: Performance Landscape and Learnability
Phase D → §6 RQ3: Online Adaptive Configuration Policy
Phase E → §7 RQ4 (Exploratory): Visual Context as Additional Signal
Phase F → §8 Discussion: Findings, Limits, and Open Questions
```

**Language rule for the entire project:**
Write "we find that..." not "we achieve..."
Write "we observe..." not "we propose..."
Write "our results suggest..." not "our system outperforms..."
Write "under condition X, configuration Y reduces latency by Z%"
not "our method is Z% faster."

This language discipline is enforced throughout all code comments,
result CSVs, figure captions, and the paper itself.

---

## 📦 Datasets

### Selection Rationale
Datasets are chosen as representative LiDAR workloads for the study,
not as robotics benchmarks. They provide diverse point cloud geometries
— varying density, entropy, scene structure — that stress-test the
relationship between geometry and kernel performance.

---

### Dataset 1: KITTI Odometry (Primary Workload)
**Role in study:** Primary source of point cloud workloads for all
hardware characterization and policy experiments. Ground truth poses
used only to verify registration quality has not degraded.

**Access:** Free, non-commercial license.
`http://www.cvlibs.net/datasets/kitti/eval_odometry.php`

**Download:**
```bash
# Sequences 00–10, Velodyne scans + left color images + poses
python scripts/download_kitti.py --sequences 00 01 02 03 04 05 06 07 08 09 10
# ~22GB total
```

**Split:**
- Characterization + policy training: sequences 00–06
- Held-out evaluation: sequences 07–10

**LiDAR:** Velodyne HDL-64E, ~120K points/scan
**Camera:** Used only for RQ4 exploratory study (CLIP embeddings)

---

### Dataset 2: nuScenes (Secondary — Cross-Sensor Workload)
**Role in study:** Tests whether findings from RQ1 and RQ2 generalize
to a different LiDAR sensor (32-beam vs 64-beam). This is a hardware
generalization question, not a robotics question. If the performance
landscape structure holds across sensors, the findings are more general.

**Access:** CC BY-NC-SA 4.0. No registration wall.
`https://www.nuscenes.org/nuscenes`

**Download:**
```bash
python scripts/download_nuscenes.py --version v1.0-mini   # 4GB, dev/debug
python scripts/download_nuscenes.py --version v1.0-test   # use first 50 scenes
```

**LiDAR:** Velodyne HDL-32E, ~35K points/scan
**Note:** Lower density than KITTI → tests FP4 regime more heavily.
Included in paper as generalization evidence for RQ1/RQ2 findings.
Out of scope for course deliverable — include if time permits in Phase F.

---

### Dataset 3: 3DMatch (Tertiary — Indoor Domain)
**Role in study:** Most different geometry from KITTI (indoor RGB-D,
small scale, high density). Used only to test whether the
geometric fingerprint → optimal config relationship found in RQ2
holds in a completely different domain. Purely a study finding.

**Access:** Fully open. `https://3dmatch.cs.princeton.edu/`
```bash
python scripts/download_3dmatch.py  # ~1.5GB
```

**Scope:** Out of scope for course deliverable. Post-course paper only.

---

### Dataset Summary

| Dataset | Study role | Course scope | Size | LiDAR |
|---|---|---|---|---|
| KITTI 00–06 | RQ1/RQ2/RQ3 train | ✅ Required | ~12GB | 64-beam |
| KITTI 07–10 | RQ3 eval | ✅ Required | ~10GB | 64-beam |
| nuScenes mini | RQ1 generalization | ⚠️ If time permits | ~4GB | 32-beam |
| 3DMatch | RQ2 domain transfer | ❌ Post-course | ~1.5GB | RGB-D |

---

## 📁 Repository Structure

```
blackwell-lidar-study/
├── CLAUDE.md                          ← THIS FILE
├── README.md                          ← Always publication-quality
├── Dockerfile
├── docker-compose.yml
├── .gitignore
│
├── src/
│   ├── kernels/
│   │   ├── voxel_icp.cu               ← Cluster-aware voxel ICP (DSMEM)
│   │   ├── voxel_icp.cuh
│   │   ├── kdtree_icp.cu              ← kd-tree ICP (ablation baseline K0)
│   │   ├── voxel_nodsm_icp.cu         ← Voxel, no DSMEM (ablation K1/K2)
│   │   └── precision_icp.cuh          ← FP16/FP8/FP4 templated variants
│   │
│   ├── fingerprint/
│   │   ├── geometric.py               ← 8-dim geometric fingerprint (CPU)
│   │   └── visual.py                  ← CLIP embeddings (RQ4 only)
│   │
│   ├── policy/
│   │   ├── random_policy.py           ← Random baseline
│   │   ├── static_policy.py           ← Best static config (Optuna result)
│   │   ├── egreedy_policy.py          ← ε-greedy baseline
│   │   ├── linucb_policy.py           ← LinUCB (proposed)
│   │   └── neural_bandit.py           ← NeuralUCB (upper bound)
│   │
│   ├── search/
│   │   ├── search_space.py            ← 108 configurations enumerated
│   │   └── optuna_search.py           ← Bayesian offline search
│   │
│   ├── metrics/
│   │   ├── latency.py                 ← cudaEvent_t, warmup, median+p95
│   │   ├── memory.py                  ← Peak alloc, BW utilization, L2 hit
│   │   ├── energy.py                  ← All 4 software-only methods
│   │   └── registration_quality.py   ← RTE, RRE, ATE, recall
│   │
│   ├── data/
│   │   ├── kitti_loader.py
│   │   ├── nuscenes_loader.py
│   │   └── threedmatch_loader.py
│   │
│   ├── baselines/
│   │   ├── pcl_icp.cpp
│   │   └── van_icp_wrapper.py
│   │
│   └── analysis/
│       ├── landscape.py               ← Performance landscape analysis
│       ├── learnability.py            ← RQ2: is landscape learnable?
│       ├── transition.py              ← Scene transition analysis
│       └── plots.py                   ← All figure generation
│
├── configs/
│   ├── search_space.yaml
│   ├── policy_config.yaml
│   ├── experiment_kitti.yaml
│   ├── experiment_nuscenes.yaml
│   └── powercap_levels.yaml
│
├── experiments/
│   ├── phase_a_setup/
│   ├── phase_b_characterization/      ← RQ1: all hardware results
│   ├── phase_c_landscape/             ← RQ2: learnability analysis
│   ├── phase_d_policy/                ← RQ3: online policy evaluation
│   └── phase_e_visual/                ← RQ4: exploratory visual context
│
├── results/
│   ├── figures/
│   ├── tables/
│   └── csvs/
│
├── paper/
│   ├── main.tex
│   └── refs.bib
│
└── scripts/
    ├── download_kitti.py
    ├── download_nuscenes.py
    ├── download_3dmatch.py
    ├── setup.sh
    ├── run_all.sh
    └── powercap_sweep.sh              ← HOST only, sudo nvidia-smi -pl
```

---

## 🐳 Docker Environment

```dockerfile
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04
# Python 3.11
# PyTorch 2.x + torchvision
# transformers          ← CLIP for RQ4 only
# open3d, python-pcl, PCL 1.12
# nuscenes-devkit
# optuna, scikit-learn, scipy, numpy, pandas
# pynvml                ← NVML energy + memory
# matplotlib, seaborn, umap-learn
# cmake, ninja
# NOTE: ncu (Nsight Compute) — install separately or use host binary
```

```bash
# Build
docker build -t blackwell-study:latest .

# Dev session
docker run --gpus all --rm -it \
  -v $(pwd):/workspace \
  -v /your/kitti:/data/kitti:ro \
  -v /your/nuscenes:/data/nuscenes:ro \
  -v /sys/class/powercap:/sys/class/powercap:ro \
  --name blackwell-study-dev \
  blackwell-study:latest bash
```

```cmake
set(CMAKE_CUDA_ARCHITECTURES "100")  # RTX 5080 = GB203 = sm_100
# CUDA 12.8+ required
```

---

## 🏗️ Kernel Architecture

### Why the Standard Approach Fails on Blackwell

kd-tree nearest-neighbor search is the standard for ICP. It uses
pointer-chasing with irregular memory access — fundamentally incompatible
with Blackwell's Distributed Shared Memory, which requires coalesced
32-byte aligned access to deliver any benefit. Applying DSMEM to a
kd-tree kernel would produce zero improvement and a misleading benchmark.

This is not a weakness of the study — it is a finding. The study
documents why the naive port fails and what architectural change is
required to exploit DSMEM correctly.

### Cluster-Aware Voxel ICP (The Study's Configurable Kernel)

Replace kd-tree with a voxel grid. Each thread block cluster owns a
3D spatial partition. Neighbor voxel queries become DSMEM reads within
the cluster — coalesced, 32-byte aligned, architecturally sound.

```cuda
template<typename T, int CLUSTER_SIZE, int TILE_SIZE>
__global__ void __cluster_dims__(CLUSTER_SIZE, 1, 1)
voxel_icp_kernel(const T* __restrict__ src, ...) {
    // RULE: CLUSTER_SIZE <= 8 (portable GB203 Blackwell limit)
    static_assert(CLUSTER_SIZE <= 8,
        "Exceeds portable cluster limit for GB203");
    // RULE: DSMEM tiles must be 32-byte aligned
    static_assert(sizeof(T) * TILE_SIZE % 32 == 0,
        "DSMEM tile alignment violated");
    // T in {__half (FP16), __nv_fp8_e4m3 (FP8), __nv_fp4_e2m1 (FP4)}
}
```

### The 108-Configuration Action Space

```yaml
# configs/search_space.yaml
cluster_size:    [1, 2, 4, 8]          # 4 options — Blackwell cluster sizes
thread_block:    [128, 256, 512]       # 3 options — occupancy tradeoff
precision:       [fp16, fp8, fp4]      # 3 options — Tensor Core tiers
tile_size:       [16, 32, 64]          # 3 options — DSMEM tile size
# Total: 4 × 3 × 3 × 3 = 108 configurations
```

Each configuration is a point in the performance space.
RQ1 maps this space. RQ2 asks if it is structured. RQ3 navigates it.

---

## 📏 Metrics (All Required, No Exceptions)

### Latency

```python
# src/metrics/latency.py
# ALWAYS: warmup 10 runs, measure 100 runs, report MEDIAN + P95
# NEVER: wall clock, torch.cuda.synchronize() alone, mean
# P95 matters: tail latency determines real-time safety guarantees

def measure_latency(kernel_fn, inputs, n_warmup=10, n_measure=100):
    for inp in inputs[:n_warmup]: kernel_fn(inp)
    torch.cuda.synchronize()
    times = []
    for inp in inputs[:n_measure]:
        start = torch.cuda.Event(enable_timing=True)
        end   = torch.cuda.Event(enable_timing=True)
        start.record(); kernel_fn(inp); end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return {
        "median_ms": float(np.median(times)),
        "p95_ms":    float(np.percentile(times, 95)),
        "std_ms":    float(np.std(times)),
        "fps":       1000.0 / float(np.median(times)),
    }
```

### Memory

Three distinct metrics — never conflate them:

```python
# src/metrics/memory.py

# 1. Peak GPU allocation (MB) — does it fit?
torch.cuda.reset_peak_memory_stats()
kernel_fn(input)
torch.cuda.synchronize()
peak_mb = torch.cuda.max_memory_allocated() / 1024**2

# 2. Memory bandwidth utilization (%) — where on the roofline?
# ICP traffic: (3 + 8*3) * sizeof(T) bytes/point (read) + 6*4 (write)
bytes_per_point = (3 + 24) * bytes_per_elem + 24
achieved_bw = (bytes_per_point * n_points) / (latency_s * 1e9)  # GB/s
bw_util_pct = achieved_bw / 960.0 * 100  # RTX 5080 peak ~960 GB/s

# 3. L2 cache hit rate (%) — does DSMEM actually reduce global pressure?
# Measured via ncu (Nsight Compute CLI), once per kernel variant
# ncu --metrics l2cache_read_hit_rate --csv kernel_binary
# This is the direct proof that cluster-aware voxel design works.
# If K3 L2 hit rate > K0 hit rate → DSMEM contribution is proven.
```

### Energy (4 Software-Only Methods)

```python
# src/metrics/energy.py

# METHOD 1: NVML monotonic counter (GPU energy, PRIMARY)
# nvmlDeviceGetTotalEnergyConsumption — hardware counter, NOT polling-limited
# Reliable over N >= 100 frames aggregate. Always idle-subtract.
# Reports: gpu_energy_per_frame_mj

# METHOD 2: AMD RAPL /sys interface (CPU energy, PRIMARY)
# /sys/class/powercap/amd_energy/energy_pkg — hardware RAPL counter
# Microsecond resolution. Mounted into Docker read-only.
# Reports: cpu_energy_per_frame_uj (fingerprint extraction)

# METHOD 3: Power-cap Pareto sweep (efficiency frontier)
# scripts/powercap_sweep.sh — HOST only, sudo nvidia-smi -pl
# Levels: [150, 200, 250, 300, 350, 400]W
# Reports: fps_per_watt at each power level → Pareto curve figure

# METHOD 4: FLOP efficiency (roofline metric)
# RTX 5080 peaks: FP16=112T, FP8=224T, FP4=448T FLOPS
# ICP FLOPs: ~42 per point per iteration
# Reports: flop_utilization_pct, roofline_bound (compute or memory)

# RULE: Energy is NEVER used in the policy reward.
# Energy is a REPORTED metric only. Reward = -latency_ms.
# Reason: NVML aggregate needs N=200 frames per measurement —
# too slow for per-frame bandit updates.
```

### Registration Quality

```python
# src/metrics/registration_quality.py
# RTE  — Relative Translation Error (m): per-frame accuracy
# RRE  — Relative Rotation Error (°): per-frame accuracy
# ATE  — Absolute Trajectory Error (m): accumulated drift
# Recall — % pairs with RTE < 0.3m AND RRE < 15° (3DMatch standard)
# Convergence rate — % runs converging within max_iterations
# PURPOSE: verify that faster configs do not degrade accuracy unacceptably
# These are guard metrics, not primary metrics. Primary = latency + energy.
```

---

## 🔬 Ablation Studies

Six groups. Each isolates one design decision in the study.
Each maps to a specific research question.

### Group 1: Kernel Architecture (RQ1)
*Isolates: does DSMEM cluster-aware design actually help?*

| ID | Kernel | Spatial DS | DSMEM | Clustering |
|---|---|---|---|---|
| K0 | kd-tree ICP | kd-tree | ✗ | ✗ |
| K1 | voxel, no cluster | voxel | ✗ | ✗ |
| K2 | cluster, no DSMEM | voxel | ✗ | ✓ |
| K3 | **voxel + DSMEM (study kernel)** | voxel | ✓ | ✓ |

Key metric: L2 cache hit rate (K3 vs K0 proves DSMEM contribution).
Key figure: throughput vs. point cloud size, all four variants.

### Group 2: Precision Tier (RQ1)
*Isolates: does FP8 behave as expected on GB203?*
*This is where the hardware finding lives.*

| ID | Precision | Expected behavior |
|---|---|---|
| P0 | Fixed FP16 | Stable baseline |
| P1 | Fixed FP8 | Hypothesis: unstable on GB203 (arXiv 2507.10789) |
| P2 | Fixed FP4 | New on Blackwell — characterize |
| P3 | **Bandit-learned** | Does learning beat any fixed tier? |

Key finding: report exactly where FP8 underperforms FP16 and why.
Key figure: precision vs. throughput across 5 point cloud sizes.
This is a standalone hardware contribution regardless of other results.

### Group 3: Context Signal (RQ2 + RQ3)
*Isolates: does geometric context help the policy?*

| ID | Context | Dim |
|---|---|---|
| C0 | None (random) | — |
| C1 | Geometric fingerprint | 8 |
| C2 | CLIP visual (RQ4 only) | 16 |
| C3 | **Geometric + CLIP (RQ4 only)** | 16 |

C0 and C1 are in scope for the course.
C2 and C3 are RQ4 exploratory — post-course paper extension.

### Group 4: Policy Algorithm (RQ3)
*Isolates: is LinUCB the right choice for this action space?*

| ID | Algorithm | Regret bound | Overhead |
|---|---|---|---|
| A0 | Random | O(T) | ~0ms |
| A1 | ε-greedy | O(√T) | ~0ms |
| A2 | **LinUCB (proposed)** | O(d√T log T) | ~0.1ms |
| A3 | NeuralUCB | O(√T) | ~2ms |

Key result: LinUCB is Pareto-optimal — near-best regret, negligible overhead.
Report formal regret bound as theoretical grounding. This is HPC-appropriate.

### Group 5: Fingerprint Dimensionality (RQ2)
*Isolates: which geometric features are actually predictive?*

| ID | Features included | Dim |
|---|---|---|
| F0 | density_mean only | 1 |
| F1 | density_mean + std | 2 |
| F2 | + local_entropy | 3 |
| F3 | + centroid_spread | 4 |
| F4 | + cluster_ratio + bbox_volume | 6 |
| F5 | **all 8 dims (proposed)** | 8 |

Key finding: which dimensions contribute most to predicting optimal config?
This is a feature importance analysis — directly relevant to RQ2.
Key figure: policy performance (latency reduction %) vs. fingerprint subset.

### Group 6: Context Projection Dimension (RQ3)
*Isolates: how much capacity does the LinUCB context need?*

| ID | Dim | LinUCB update O() |
|---|---|---|
| D0 | 4 | O(16) |
| D1 | 8 | O(64) |
| D2 | **16 (proposed)** | O(256) |
| D3 | 24 | O(576) |
| D4 | 32 | O(1024) |

Key finding: performance plateaus around 16-dim.
Confirms minimal overhead is sufficient — important for HPC deployment.

---

## 🗺️ Implementation Phases

---

### Phase A — Setup and Workload Characterization
**Maps to:** §2 Methodology + §3 Workload Description
**Course importance:** Foundation. Must be complete before anything else.

- `[ ]` Create GitHub repo, README, .gitignore, LICENSE
- `[ ]` Write Dockerfile (CUDA 12.8, all deps)
- `[ ]` Build image; verify RTX 5080 in `nvidia-smi` inside container
- `[ ]` Probe RAPL path on host; record in Known Issues below
- `[ ]` Implement `kitti_loader.py` — (RGB, .bin, gt_pose) synchronized
- `[ ]` Implement `geometric.py` — 8-dim fingerprint, CPU-side
- `[ ]` Implement `latency.py`, `memory.py`, `energy.py` metric collectors
- `[ ]` Verify NVML monotonic counter working: run 200-frame test, check non-zero delta
- `[ ]` Benchmark fingerprint extraction latency (target < 0.5ms on 9800X3D)
- `[ ]` Characterize workload diversity: plot fingerprint distributions
         across KITTI sequences 00–06. Show geometric variance across sequences.
         Save: `results/csvs/workload_characterization.csv`
         Figure: `results/figures/fingerprint_distributions.pdf`
         *This is §3 of the paper: "the workload has sufficient geometric
         diversity to make adaptive configuration meaningful."*
- `[ ]` Commit: Phase A complete

---

### Phase B — RQ1: Blackwell Hardware Characterization
**Maps to:** §4 of the paper
**Course importance:** HIGHEST. This is the core HPC contribution.
Dr. Qasem evaluates this phase most heavily. It must be rigorous and deep.

- `[ ]` Implement `voxel_icp.cu` — cluster-aware DSMEM kernel (K3)
         Templated: T × CLUSTER_SIZE × TILE_SIZE
         static_assert: CLUSTER_SIZE ≤ 8, tile 32-byte aligned
- `[ ]` Implement `kdtree_icp.cu` (K0), voxel-no-cluster (K1), cluster-no-DSMEM (K2)
- `[ ]` Implement `precision_icp.cuh` — FP16/FP8/FP4 paths
- `[ ]` Implement `search_space.py` — enumerate all 108 configs
- `[ ]` Implement PCL CPU ICP and VAN-ICP baselines
- `[ ]` **Ablation Group 1 (Kernel Architecture): K0 vs K1 vs K2 vs K3**
         Metrics: latency, p95, peak_mem, bw_util, gpu_energy
         5 point cloud sizes: 10K, 50K, 100K, 250K, 500K points
         Save: `experiments/phase_b_characterization/kernel_arch.csv`
- `[ ]` **L2 cache hit rate via ncu: K0 vs K3**
         This proves DSMEM contribution directly.
         Save: `experiments/phase_b_characterization/cache_profiling.csv`
- `[ ]` **Ablation Group 2 (Precision Tier): P0 vs P1 vs P2**
         Same 5 cloud sizes. Report throughput + convergence rate per tier.
         Save: `results/csvs/precision_characterization.csv`
         Figure: `results/figures/precision_heatmap.pdf`
         *Finding to report: exactly where and why FP8 underperforms on GB203*
- `[ ]` **Full 108-config Optuna search** on KITTI seq 00–04
         200 trials, metric = median latency
         Save: `experiments/phase_b_characterization/optuna_trials.csv`
         Figure: `results/figures/performance_landscape.pdf`
         *This is the "Performance Cliff" and "Energy Sweet Spot" map*
- `[ ]` **Roofline model** via Nsight Compute for K3 at each precision tier
         Figure: `results/figures/roofline.pdf`
         *Shows whether kernel is compute-bound or memory-bound per config*
- `[ ]` **Power-cap sweep** — run `scripts/powercap_sweep.sh` on HOST
         Levels: 150, 200, 250, 300, 350, 400W on best Optuna config
         Save: `experiments/phase_b_characterization/powercap_<W>W.csv`
         Figure: `results/figures/pareto_power.pdf`
- `[ ]` Write up RQ1 findings in `paper/sections/rq1.tex`
         *Language: "We find that..." "We observe..." "Our results show..."*
- `[ ]` Commit: Phase B complete

**Expected RQ1 findings to document:**
- FP8 underperforms FP16 for point clouds below N_threshold points
  (find the exact threshold empirically)
- DSMEM delivers X% L2 hit rate improvement over kd-tree (report exact number)
- Performance landscape is non-monotone — no single config dominates all geometries
- The "knee" of the power-cap curve is at approximately Yw watts

---

### Phase C — RQ2: Performance Landscape Learnability
**Maps to:** §5 of the paper
**Course importance:** HIGH. Connects Phase B findings to the adaptive policy.

- `[ ]` **Compute oracle labels** for KITTI seq 00–06:
         For each frame, run all 108 configs, record optimal config.
         This creates the ground truth for learnability analysis.
         Save: `experiments/phase_c_landscape/oracle_labels.csv`
         *Computationally expensive — schedule overnight (~4–6 hours)*
- `[ ]` **Learnability analysis:**
         Q: Can geometric fingerprint predict optimal config?
         Method: train linear classifier (fingerprint → optimal config).
         Report top-1 and top-3 accuracy vs. random baseline.
         Save: `experiments/phase_c_landscape/learnability.csv`
         Figure: `results/figures/learnability.pdf`
         *If accuracy >> random: landscape is learnable → RQ3 is motivated*
         *If accuracy ≈ random: landscape is too noisy → report this honestly*
- `[ ]` **Fingerprint importance analysis (Ablation Group 5):**
         Which fingerprint dimensions are most predictive?
         Method: train classifier with each subset F0–F5, compare accuracy.
         Save: `experiments/phase_c_landscape/fingerprint_importance.csv`
         Figure: `results/figures/fingerprint_importance.pdf`
- `[ ]` **Scene transition analysis:**
         Find frames where optimal config changes (large fingerprint delta).
         Quantify: how often does optimal config change per sequence?
         How correlated is config change with geometric complexity change?
         Figure: `results/figures/config_transitions.pdf`
         *Motivates online policy — if configs were stable, static would suffice*
- `[ ]` Write up RQ2 findings in `paper/sections/rq2.tex`
- `[ ]` Commit: Phase C complete

**Expected RQ2 findings to document:**
- Geometric fingerprint predicts optimal config with X% top-1 accuracy
  (vs Y% random baseline over 108 classes)
- Density and entropy dimensions are most predictive (or whichever are)
- Optimal config changes on average every Z frames — static config
  is suboptimal for W% of frames in typical sequences

---

### Phase D — RQ3: Online Adaptive Configuration Policy
**Maps to:** §6 of the paper
**Course importance:** HIGH. This is the system built on top of the characterization.

- `[ ]` Implement `linucb_policy.py` — LinUCB, d=8 (geometry context only)
         Per action a: A_a (8×8), b_a (8,)
         Select: argmax_a [θ_a^T x + α√(x^T A_a^{-1} x)]
         Update: A_a += xx^T; b_a += r*x; r = -latency_ms
- `[ ]` Implement `random_policy.py`, `egreedy_policy.py`, `static_policy.py`
- `[ ]` Implement `neural_bandit.py` — NeuralUCB (upper bound reference)
- `[ ]` **Ablation Group 3 (Context Signal): C0 vs C1**
         C0 = random, C1 = geometric fingerprint only
         Train on KITTI 00–06, eval on 07–10
         Save: `experiments/phase_d_policy/ablation_context.csv`
         Figure: learning curves (cumulative regret vs. frames 1–200)
- `[ ]` **Ablation Group 4 (Policy Algorithm): A0 vs A1 vs A2 vs A3**
         All policies with C1 context (geometry only)
         Measure: latency reduction %, policy overhead ms, regret @100 frames
         Save: `experiments/phase_d_policy/ablation_policy.csv`
- `[ ]` **Ablation Group 6 (Context Dimension): D0–D4**
         LinUCB with varying projection dimensions
         Save: `experiments/phase_d_policy/ablation_dim.csv`
- `[ ]` **Main policy evaluation** (KITTI seq 07–10, held-out):
         Methods: PCL, VAN-ICP, Static Optuna, Random, LinUCB-geo
         All metrics: latency, p95, fps, peak_mem, bw_util, gpu_energy,
                      cpu_energy, flop_util, fps@200W, RTE, RRE
         Save: `results/csvs/main_results_kitti.csv`
         Table: `results/tables/main_table.tex`
- `[ ]` **Policy overhead analysis:**
         Fingerprint extraction + LinUCB select + update
         Must report: total overhead < 5ms (verify, do not assume)
         Save: `results/csvs/policy_overhead.csv`
- `[ ]` Write up RQ3 findings in `paper/sections/rq3.tex`
- `[ ]` Commit: Phase D complete

**This is the course deliverable completion point.**
Phases E and F are paper extensions beyond the course scope.

---

### Phase E — RQ4 (Exploratory): Visual Context Signal
**Maps to:** §7 of the paper (exploratory section)
**Course importance:** BONUS. Include if Phase B/C/D are complete and time permits.
**Scope:** Correlation study ONLY. No full CLIP-conditioned bandit system needed.

- `[ ]` Implement `visual.py` — frozen CLIP ViT-B/32 embeddings
- `[ ]` **Correlation study** (KITTI seq 00–06):
         For each frame: CLIP embedding + geometric fingerprint
         Compute Pearson r + mutual information per fingerprint dim
         UMAP: do visual clusters align with geometric clusters?
         Save: `results/csvs/visual_correlation.csv`
         Figure: `results/figures/umap_visual_geometric.pdf`
- `[ ]` **Ablation Group 3 extended: C2 and C3**
         Train CLIP-only (C2) and joint (C3) bandits
         Compare to C1 (geometry only) on KITTI 07–10
         Save: `experiments/phase_e_visual/ablation_context_full.csv`
- `[ ]` **Ablation Group 5 (CLIP Model Size): V0–V3**
         ResNet-50, ViT-B/32, ViT-B/16, ViT-L/14
         Correlation vs. latency scatter — find the efficiency knee
         Save: `experiments/phase_e_visual/clip_model_ablation.csv`
         Figure: `results/figures/clip_model_tradeoff.pdf`
- `[ ]` Write up RQ4 as exploratory findings — *"We additionally
         investigate whether visual context provides signal beyond
         geometric features alone. We find that..."*
         This section explicitly frames results as preliminary,
         motivates future work, and does not overclaim.
- `[ ]` Commit: Phase E complete

---

### Phase F — Discussion, Paper Write-Up, Cross-Dataset
**Maps to:** §8 Discussion + full paper assembly
**Course importance:** Course report written after Phase D. Paper after Phase F.

- `[ ]` nuScenes evaluation (if time permits):
         Apply best policy from RQ3 zero-shot to nuScenes 32-beam scans
         Report: does performance landscape structure hold cross-sensor?
         Save: `results/csvs/generalization_nuscenes.csv`
- `[ ]` Write full `paper/main.tex` — 8 pages, IEEE two-column
         Structure: §1 Intro → §2 Background → §3 Workload →
                    §4 RQ1 → §5 RQ2 → §6 RQ3 → §7 RQ4 → §8 Discussion
- `[ ]` Polish all figures: consistent fonts, colors, axis labels
- `[ ]` Generate all LaTeX tables with auto-generation scripts
- `[ ]` Update README with final results
- `[ ]` Commit: Phase F complete

---

## 📊 Project Status

**Current Phase:** PHASE A — repository pivot/scaffolding in progress
**Last Updated:** 2026-05-31 00:32:43 CDT
**Last Action:** Repository restructured from the old PCR-Bandit layout to the
                 Blackwell LiDAR study layout. README, Dockerfile, Compose,
                 CMake, configs, scripts, source modules, kernel ablation
                 stubs, and result architecture figure now match this manual.
**Next Action:** Build `blackwell-study:latest` inside Docker, verify RTX 5080
                 visibility, probe RAPL path, and run Phase A smoke commands.

### Phase Checklist
```
Phase A: Setup + Workload         [~] 4/11 tasks  ← Scaffolding updated; build not verified
Phase B: RQ1 Characterization     [ ] 0/12 tasks  ← Most important for course
Phase C: RQ2 Learnability         [ ] 0/7  tasks  ← HPC analysis
Phase D: RQ3 Online Policy        [ ] 0/11 tasks  ← Course deliverable ends here
Phase E: RQ4 Visual (Exploratory) [ ] 0/7  tasks  ← Bonus / paper extension
Phase F: Paper + Cross-Dataset    [ ] 0/6  tasks  ← Post-course
```

### Environment Status
```
GitHub repo created:               [x] Yes — git@github.com:MSIChowdhury/CS7331_Project.git
Docker image built:                [ ] No
CUDA 12.8 verified:                [ ] No
RTX 5080 visible in Docker:        [ ] No
KITTI mounted and loader working:  [ ] No
RAPL path found:                   [ ] No  ← record exact path here
NVML energy counter verified:      [ ] No
ncu (Nsight Compute) available:    [ ] No
powercap_sweep.sh tested on host:  [ ] No
```

---

## 📈 Study Findings

*(Claude Code fills every cell as experiments complete.
Use language: "We find that...", "We observe...", "Results show..."
Never: "Our method achieves...", "We outperform...")*

### Phase A: Workload Characterization

| Sequence | Mean density | Entropy range | Cluster ratio | Geometric diversity |
|---|---|---|---|---|
| KITTI 00 | — | — | — | — |
| KITTI 01 | — | — | — | — |
| KITTI 07 | — | — | — | — |
| **Finding** | — | — | — | — |

### Phase B: RQ1 — Blackwell Characterization

**Kernel Architecture (Ablation Group 1)**

| Variant | Latency (ms)↓ | BW Util (%)↑ | L2 Hit (%)↑ | GPU mJ↓ |
|---|---|---|---|---|
| K0: kd-tree | — | — | — | — |
| K1: voxel, no cluster | — | — | — | — |
| K2: cluster, no DSMEM | — | — | — | — |
| **K3: voxel + DSMEM** | — | — | — | — |
| **Finding** | | | | |

**Precision Characterization (Ablation Group 2)**

| Precision | 10K pts (ms) | 100K pts (ms) | 500K pts (ms) | Finding |
|---|---|---|---|---|
| FP16 | — | — | — | Stable baseline |
| FP8 | — | — | — | Unstable below N=? |
| FP4 | — | — | — | — |

**Power-Cap Pareto**

| Power (W) | FPS | FPS/Watt | Finding |
|---|---|---|---|
| 150 | — | — | — |
| 200 | — | — | Drone budget |
| 300 | — | — | — |
| 400 | — | — | Max TDP |

### Phase C: RQ2 — Learnability

| Fingerprint subset | Classifier accuracy | vs. random (1/108=0.93%) | Finding |
|---|---|---|---|
| F0: density_mean | — | — | — |
| F2: + entropy | — | — | — |
| F5: all 8 dims | — | — | — |

**RQ2 Gate:** If top-1 accuracy < 5% (5× random) → landscape may not be
learnable → report this finding honestly and explain why RQ3 still has value
(top-3 or top-5 accuracy may be sufficient for meaningful latency reduction).

### Phase D: RQ3 — Online Policy

**Policy Algorithm Ablation (Group 4)**

| Algorithm | Latency (ms)↓ | Overhead (ms) | Regret @100 frames |
|---|---|---|---|
| A0: Random | — | ~0 | — |
| A1: ε-greedy | — | ~0 | — |
| **A2: LinUCB** | — | — | — |
| A3: NeuralUCB | — | — | — |

**Main Results (KITTI seq 07–10)**

| Method | Lat↓ | p95↓ | GPU mJ↓ | BW%↑ | FLOP%↑ | FPS@200W↑ | RTE(m)↓ |
|---|---|---|---|---|---|---|---|
| PCL CPU ICP | — | — | — | — | — | — | — |
| VAN-ICP | — | — | — | — | — | — | — |
| Static Optuna | — | — | — | — | — | — | — |
| **LinUCB-geo** | — | — | — | — | — | — | — |

### Phase E: RQ4 — Visual Context (Exploratory)

| Fingerprint Dim | Pearson r (best CLIP component) | MI | Finding |
|---|---|---|---|
| density_mean | — | — | — |
| local_entropy | — | — | — |
| cluster_ratio | — | — | — |

**Gate:** If max r < 0.3 across all dims → visual prior not predictive
on this dataset → report as negative finding. Still publishable as
"we investigated X and found it does not hold under conditions Y."

---

## ⚠️ Known Issues & Decisions

### Open Issues
- [ ] RAPL path not yet probed — record exact path after first Docker run
- [ ] ncu binary location — check if available in Docker or needs host binary
- [ ] Docker image `blackwell-study:latest` is not built yet; static checks only
      were run after the repository pivot.

### Closed Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Project framing | Study, not system | More honest, easier to defend, stronger for HPC course and characterization venues |
| Primary deliverable | Phases A–D (course) | RQ1 + RQ2 + RQ3 complete without CLIP; RQ4 is bonus |
| RQ4 scope | Correlation study only | Full CLIP bandit is a post-course paper extension |
| Robotics simulation | Removed | Out of scope for HPC study; reintroduce for RA-L paper version |
| Energy in reward | Not used | NVML needs N=200 frames per update; too slow for online bandit |
| Kernel design | Cluster-aware voxel (DSMEM) | kd-tree is pointer-chasing, incompatible with 32-byte DSMEM coalescing |
| Precision | Bandit learns it | FP8 unstable on GB203 (arXiv 2507.10789) — do not assume |
| Cluster limit | Max 8 | Portable GB203 limit — document this constraint clearly |
| Policy reward | -latency_ms median 5 runs | Fast, reliable, directly measured |
| Bandit algorithm | LinUCB | 108 discrete actions; formal regret bound; O(d²) updates |
| Context (course) | Geometric fingerprint (8-dim) | No CLIP dependency for course deliverable |
| Datasets (course) | KITTI only | nuScenes + 3DMatch are paper extensions |
| KITTI split | Train 00–06 / Test 07–10 | Standard convention; zero leakage |
| Language discipline | "We find/observe/show" | Study language throughout — enforced in code comments, CSVs, paper |
| Repository layout | New Blackwell study structure | Removed old PCR-Bandit, LEAP2 transfer, and 432-action assumptions from tracked files |

---

## 📚 Verified References

```bibtex
@article{blackwell_microbench_2025,
  note={arXiv:2507.10789 — FP8 instability on GB203.
        Cite for RQ1 precision findings. Do not assume FP8 always wins.}
}
@manual{blackwell_tuning_guide,
  title={NVIDIA Blackwell Tuning Guide}, organization={NVIDIA},
  note={DSMEM 32-byte alignment. Cluster limits. 228KB shared mem/SM.}
}
@article{van_icp_2025,
  title={Accelerating Nearest Neighbor Search in 3D Point Cloud Registration on GPUs},
  journal={ACM TACO}, year={2025},
  note={VAN-ICP GPU baseline. 2.7–13.4x over PCL.}
}
@article{dvfs_autotuning_green,
  title={Going green: optimizing GPUs for energy efficiency
         through model-steered auto-tuning},
  note={Kernel Tuner + DVFS. Differentiation: static offline vs. our online.}
}
@inproceedings{geiger2012kitti,
  title={Are we ready for Autonomous Driving?
         The KITTI Vision Benchmark Suite},
  author={Geiger et al.}, booktitle={CVPR}, year={2012}
}
@inproceedings{caesar2020nuscenes,
  title={nuScenes: A Multimodal Dataset for Autonomous Driving},
  author={Caesar et al.}, booktitle={CVPR}, year={2020}
}
@inproceedings{zeng20173dmatch,
  title={3DMatch: Learning Local Geometric Descriptors
         from RGB-D Reconstructions},
  author={Zeng et al.}, booktitle={CVPR}, year={2017}
}
@inproceedings{radford2021clip,
  title={Learning Transferable Visual Models
         From Natural Language Supervision},
  author={Radford et al.}, booktitle={ICML}, year={2021},
  note={RQ4 only. Frozen ViT-B/32 for visual context.}
}
```

---

## 🛠️ Coding Standards

```cuda
// CUDA rules:
// 1. Template: template<typename T, int CLUSTER_SIZE, int TILE_SIZE>
// 2. static_assert(CLUSTER_SIZE <= 8)
// 3. static_assert(sizeof(T) * TILE_SIZE % 32 == 0)
// 4. cudaEvent_t for ALL timing — never wall clock
// 5. Warmup 10 runs. Measure 100 runs. Report MEDIAN + P95.
// 6. Comments use study language:
//    "This configuration reduces L2 pressure by..."
//    NOT "This is faster because..."
```

```python
# Python rules:
# 1. --config and --output-dir args on every script
# 2. logging module, not print
# 3. Save to results/csvs/ immediately — never lose a result
# 4. Type hints + dataclasses for all configs
# 5. Energy/memory methods degrade gracefully if unavailable
# 6. Every result row includes: method, dataset, sequence,
#    n_points, config_id, and all metric values
# 7. Study language in all log messages and CSV column names:
#    "observed_latency_ms" not "achieved_latency_ms"
#    "measured_energy_mj" not "our_energy_mj"
```

---

## 🔄 Agent Workflow Loop

```
1. Read this CLAUDE.md fully.
2. Identify next task from Phase Checklist.
3. Execute inside Docker.
4. Document findings in Study Findings tables using study language.
5. If broken: document in Known Issues, record decision.
6. Update CLAUDE.md: timestamp + Status + Findings + Decisions.
7. Update README.md.
8. git add -A && git commit -m "..." && git push origin main
9. Report to Sameer: what was found, what is next, decisions needed.
```

**Pause and ask Sameer before:**
- RQ2 learnability gate (accuracy < 5× random — discuss whether to continue)
- RQ4 correlation gate (r < 0.3 on all dims — discuss framing as negative result)
- Any experiment > 4 hours unattended (oracle labeling will be long — schedule it)
- Changing scope boundaries between course and paper phases
- Any submission action

**Never pause for:** routine coding, debugging, committing, profiling runs.

---

## 📝 README Guidelines

Required sections at all times:
1. Title + subtitle ("An empirical study of...") + badges
2. Abstract — study framing, four RQs, key findings (update with real numbers)
3. Key findings summary — bullet points, one per RQ, updated as results arrive
4. Main results table — always current
5. Performance landscape figure (placeholder → real after Phase B)
6. Roofline model figure (placeholder → real after Phase B)
7. Quick Start (exact Docker commands)
8. Dataset download instructions
9. Project Status — phase checklist
10. BibTeX

---

## 🖥️ Hardware Reference

```
GPU:  RTX 5080 (GB203, Blackwell, sm_100)
      16GB GDDR7 | ~960 GB/s BW | 228KB shared mem/SM
      FP4: 448T | FP8: 224T | FP16: 112T FLOPS (theoretical)
      Max portable cluster size: 8
      CUDA 12.8+ | Driver 565+

CPU:  Ryzen 9 9800X3D (3D V-Cache)
      RAPL via /sys/class/powercap/amd_energy/ (record exact path)
      V-Cache: beneficial for fingerprint extraction (irregular access)
```

---

## ✅ Course Deliverable Checklist (Phases A–D)

```
Setup
[ ] Docker builds from scratch
[ ] RTX 5080 verified in container
[ ] KITTI sequences 00–10 mounted and loader tested
[ ] RAPL path verified and recorded

RQ1 (Phase B) — most important
[ ] All 4 kernel variants implemented (K0–K3)
[ ] FP16/FP8/FP4 precision characterization complete
[ ] 108-config Optuna search complete
[ ] L2 cache hit rate measured (K0 vs K3)
[ ] Roofline model generated
[ ] Power-cap Pareto sweep complete
[ ] Performance landscape figure generated
[ ] RQ1 findings written up

RQ2 (Phase C)
[ ] Oracle labels computed for KITTI 00–06
[ ] Learnability analysis complete (classifier accuracy)
[ ] Fingerprint importance analysis complete
[ ] RQ2 findings written up

RQ3 (Phase D)
[ ] LinUCB policy implemented and evaluated
[ ] All 4 policy algorithm variants compared
[ ] Main results table complete (all metrics)
[ ] Policy overhead verified < 5ms
[ ] RQ3 findings written up

Metrics (all required)
[ ] Latency: median + p95 via cudaEvent_t
[ ] Memory: peak_alloc + BW utilization
[ ] L2 hit rate via ncu
[ ] GPU energy: NVML aggregate (N=200, idle-subtracted)
[ ] CPU energy: RAPL per-call
[ ] Power-cap Pareto: 6 watt levels
[ ] FLOP efficiency: utilization% + roofline bound

Paper/Report
[ ] Study language used throughout (we find/observe/show)
[ ] FP8 finding cited (arXiv 2507.10789)
[ ] DSMEM alignment justified in text
[ ] Cluster size ≤ 8 stated and justified
[ ] All findings reported including negative/null results
```

---

*Last updated: 2026-05-31 00:32:43 CDT*
*Phase: PHASE A — repository pivot/scaffolding in progress*
*Next: Build `blackwell-study:latest` → verify RTX 5080 + probe RAPL path → run Phase A smoke commands*
