# Bottleneck Migration Under Backbone Quantization in LiDAR 3D Object Detection on Blackwell GPUs

CS7331 (High-Performance Computing) final project, Texas State University, Fall 2026.
MD Sameer Iqbal Chowdhury; instructor Dr. Apan Qasem.

**[Report (PDF)](report/report.pdf)** · **[Slides (PDF)](slides/BMQ_talk.pdf)** ·
**[Where every number comes from](ARTIFACT.md)** · **[Dated prediction log](STATUS.md#decisions-log)**

## The question

Blackwell GPUs multiply 4-bit (FP4) numbers about 3× faster than 16-bit (FP16) ones. Does a 4-bit backbone make a
LiDAR 3D detector faster, and does the slowest stage of the frame move somewhere else? We timed four detectors stage by
stage on one RTX 5080: PointPillars and SECOND on KITTI, PointPillars on nuScenes, and the DSVT transformer on KITTI.

## What we found

**One rule:** before an FP4 layer can multiply, each input value must be converted to 4 bits, and each converted value
is then reused once per output channel. Conversion pays off only on layers wide enough to reuse it. We derive the
break-even width from a roofline-style model, `t = c + max(bytes/B, flops/P)`:

$$N_\infty = \frac{b}{2B\,(1/P_{16} - 1/P_4)}$$

i.e. bytes to convert one value ÷ time each 4-bit multiply saves. It predicts 355 output channels; we measured
**436–859**. Of 1,399 layers in all 43 LiDAR detectors in OpenPCDet, **96% have at most 256 output channels**.

![FP4 speedup over FP16 against layer width: real LiDAR layers sit left of the break-even width](results/figures/fp4_breakeven_by_width.png)

| Question | Answer |
|---|---|
| **Q1.** Does a 4-bit backbone make the frame faster, and does the bottleneck move? | No. FP4 made every detector 9–24% slower, and no precision (BF16, FP8, INT8, FP4) moved the bottleneck. |
| **Q2.** What limits the speedup, and can we remove it? | The conversion toll. Our packed FP4 convolution reads packed inputs in place instead of packing a 9× im2col copy (11.5 MB instead of 2.9 GB on the largest DSVT layer), and FP4 then wins by 1.6–15.5%. But the same code in plain FP16 gets 54–87% of that gain, and TensorRT INT8 is fastest on all four detectors (2.3–19.8%) while staying within 0.34 accuracy points. |
| **Q3.** Can adjusting settings every frame save more time? | Barely. With nothing migrating, even a hindsight oracle gains at most 1.3% of a frame; our rule-based and tabular Q-learning controllers spent more time deciding than they saved (0 unsafe actions in 25 runs). |

**Takeaway:** for LiDAR detectors on this GPU, use INT8. 4-bit pays off only on much wider layers, like those in
language models. The report's last section lists the limits and the predictions that failed; every test was written down
before measuring, with its date, in the [Decisions Log](STATUS.md#decisions-log).

## Repository map

| Path | What it holds |
|---|---|
| [`report/`](report/) | The report: `report.tex`, `references.bib`, compiled `report.pdf` |
| [`slides/`](slides/) | The 10-minute talk with backup slides (PDF) |
| [`src/pipeline/`](src/pipeline/) | OpenPCDet wrappers, precision backends, and the packed FP4 convolution (`native/nvfp4_implicit.cu`) |
| [`src/autotuner/`](src/autotuner/) | Rule-based and tabular Q-learning controllers (Q3) |
| [`scripts/`](scripts/) | Data preparation, measurement drivers, break-even model, figure and table renderers |
| [`experiments/`](experiments/) | Raw measurements and scorers, one dated folder per run; see its [index](experiments/README.md) |
| [`results/`](results/) | Figures (`figures/`, with `captions.yaml`), tables (`tables/`) and summary CSVs (`csvs/`) |
| [`tests/`](tests/) | Regression and protocol tests |
| [`ARTIFACT.md`](ARTIFACT.md) | Report section → data files and scoring code |
| [`STATUS.md`](STATUS.md) | Lab notebook: phase checklist, findings, and the dated Decisions Log |
| [`METHODOLOGY.md`](METHODOLOGY.md), [`PRECISION_CONTRACT.md`](PRECISION_CONTRACT.md), [`FIGURES.md`](FIGURES.md) | Study design, the rules every precision tier had to pass, and the committed figure list |
| [`docs/HISTORY.md`](docs/HISTORY.md) | The earlier README, kept for the record |

## Reproducing

**Hardware.** One NVIDIA RTX 5080 (Blackwell, sm_120). All numbers in the report come from this single GPU.

**Software.** Everything runs in Docker; nothing is installed on the host.

```bash
docker build -t bmq:latest .                     # CPU-side tools, OpenPCDet, TensorRT
docker build --build-arg BMQ_NVRTC_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -t bmq:sparse-int8 .   # GPU runs
docker run --gpus all --rm -it -v "$PWD":/workspace \
  -v /path/to/kitti:/data/kitti:ro -v /path/to/nuscenes:/data/nuscenes:ro \
  bmq:sparse-int8 bash
```

**Data and weights are not in the repository.** Download KITTI and nuScenes from their official sites and the
pretrained OpenPCDet checkpoints from the OpenPCDet model zoo; the
[pilot README](experiments/phase_0_pilot/README.md) gives the exact setup and environment checks. The frame IDs used
for every role are in `experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json` and
`experiments/phase_a_setup/2026-10-04-nuscenes-prepared/data_manifest.json`. Our fine-tuned packed-FP4 weights are
included, with SHA-256 sums in [`ARTIFACT.md`](ARTIFACT.md).

**Regenerating results.** Figures and tables are rebuilt from the committed measurements without a GPU, e.g. inside
`bmq:latest`:

```bash
python -m scripts.render_final_results      # report tables from the scored sessions
python -m scripts.render_fp4_breakeven      # the break-even figure above
python -m scripts.render_roofline           # kernel roofline
```

Re-measuring needs the GPU image, the datasets and the checkpoints; each experiment folder has its run script and
scorer, listed by report section in [`ARTIFACT.md`](ARTIFACT.md). Build the report with
`docker run --rm -v "$PWD":/w -w /w/report texlive/texlive:latest latexmk -lualatex report.tex`.

## License

Code: [MIT](LICENSE). KITTI, nuScenes, OpenPCDet and CUTLASS keep their own licenses.
