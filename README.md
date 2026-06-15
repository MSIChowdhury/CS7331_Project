# APOLLO: Adaptive Policy for On-the-fly Layer-Level Optimization

![Status](https://img.shields.io/badge/status-initialization-lightgrey)
![Hardware](https://img.shields.io/badge/GPU-RTX%205080%20GB203-green)
![CUDA](https://img.shields.io/badge/CUDA-12.8-blue)

APOLLO is a characterization study and precision-tuning framework for FP4/FP8 CNN object detection on NVIDIA Blackwell GPUs.

## Abstract

This project studies how FP4 and FP8 precision affect modern CNN-based object detectors on Blackwell GB203 hardware. The course-scope work characterizes detection quality, latency, energy, and sensitivity behavior across YOLOv9-C, YOLOv10-M, YOLOv11-M, and Gold-YOLO-L. The paper-scope APOLLO framework uses the resulting findings to motivate multi-metric constraints, hardware-in-the-loop measurement, and history-conditioned tuning.

## The Three Findings

1. **Metric alignment:** mAP can understate recall and specificity degradation under FP4. Phase B tests whether recall or specificity drops exceed `1.5x` the mAP delta across layer types in at least two networks.
2. **FLOPs proxy failure:** FLOPs-predicted speedup may not explain measured Blackwell FP4 speedup. Phase B tests whether a linear FLOPs-to-speedup model has `R2 < 0.65`.
3. **Inter-layer interactions:** Quantizing one layer may change neighboring-layer sensitivity. Phase B tests whether at least `20%` of measured residual/fusion pairs shift by more than `15%`.

## Main Results

Results have not been produced yet. Every experiment writes rows using the shared `ResultRow` schema in `src/common.py`.

| Method | Network | mAP drop | Recall drop | Specificity drop | FPS gain | Energy drop |
|---|---|---:|---:|---:|---:|---:|
| TensorRT AMP | YOLOv9-C | - | - | - | - | - |
| Greedy-MM | YOLOv9-C | - | - | - | - | - |
| TensorRT AMP | YOLOv11-M | - | - | - | - | - |
| Greedy-MM | YOLOv11-M | - | - | - | - | - |

## Figures

- Sensitivity heatmap: `results/figures/sensitivity_heatmap.pdf`
- Metric alignment: `results/figures/finding1_metric_alignment.pdf`
- FLOPs proxy analysis: `results/figures/finding2_flops_proxy.pdf`
- Interaction heatmap: `results/figures/finding3_interactions.pdf`
- Power Pareto: `results/figures/pareto_power.pdf`

## System Architecture

APOLLO tunes precision as a sequential decision process. It starts from FP16, proposes a layer/precision candidate, measures real detection and hardware metrics on the RTX 5080, checks multi-metric constraints, accepts or rolls back the assignment, then uses the growing history to score the next candidate.

## Quick Start

Requirements: Docker, NVIDIA Container Toolkit, NVIDIA driver 565 or newer, CUDA 12.8-compatible Blackwell hardware, and dataset mounts.

```bash
docker build -t apollo:latest .

docker run --gpus all --rm apollo:latest nvidia-smi

docker run --gpus all --rm -it \
  -v $(pwd):/workspace \
  -v /path/to/coco:/data/coco:ro \
  -v /path/to/objects365:/data/objects365:ro \
  -v /path/to/kitti:/data/kitti:ro \
  -v /sys/class/powercap:/sys/class/powercap:ro \
  --name apollo-dev \
  apollo:latest bash
```

Inside the container:

```bash
bash scripts/run_study.sh \
  --config configs/experiment_config.yaml \
  --output-dir experiments
```

## Datasets

COCO 2017 is the primary dataset for Phase A-C. Mount it at `/data/coco` with `val2017/`, optional `test2017/`, and `annotations/`.

```bash
bash scripts/download_coco.sh --root /data/coco --dry-run
```

Objects365 validation and KITTI object detection are paper-extension datasets for generalization experiments.

```bash
bash scripts/download_objects365.sh --root /data/objects365 --dry-run
bash scripts/download_kitti.sh --root /data/kitti --dry-run
```

Network weights are expected under `/workspace/weights` unless changed in `configs/experiment_config.yaml`.

```bash
bash scripts/download_weights.sh --root weights --dry-run
```

## Repository Structure

```text
src/study/       Characterization study code
src/apollo/      APOLLO policy, history encoder, tuner, and training loop
src/metrics/     Detection, specificity, miss-rate, hardware, sensitivity metrics
src/networks/    YOLOv9-C, YOLOv10-M, YOLOv11-M, Gold-YOLO-L loaders
src/precision/   Precision assignment, calibration, and restore helpers
src/baselines/   Greedy, TensorRT AMP, and random baselines
src/data/        COCO, Objects365, and KITTI detection loaders
```

## Project Status

```text
Phase A: Setup + Baselines           [~] 2/11 tasks <- Start here
Phase B: Characterization Study      [ ] 0/16 tasks <- Core course work
Phase C: Greedy Tuner                [ ] 0/8 tasks  <- Course deliverable ends
Phase D: APOLLO Framework            [ ] 0/10 tasks <- Paper, post-course
Phase E: Full Evaluation             [ ] 0/8 tasks  <- Paper
Phase F: Paper Assembly              [ ] 0/7 tasks  <- Paper
```

See `CLAUDE.md` for the full operating manual, phase checklist, study findings table, and known decisions.

## Citation

```bibtex
@misc{apollo_precision_2026,
  title  = {APOLLO: Adaptive Policy for On-the-fly Layer-Level Optimization},
  author = {Chowdhury, Sameer M. I.},
  year   = {2026}
}
```

## License

License pending. Do not redistribute datasets or model weights through this repository.
