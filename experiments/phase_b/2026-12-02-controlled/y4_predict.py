"""Y4 (registered 2026-12-02): the repaired X6 width model carried to other GeForce Blackwell GPUs, a prediction only
(no other GPU is available to us). CPU. Parameters fitted on the RTX 5080 (x6_prediction.json) are scaled by spec-sheet
ratios from NVIDIA's RTX Blackwell GPU architecture whitepaper (Appendix A-D, Tables 3-6; dense rates, i.e. the value
before the slash, footnote 2 marking the sparse one):
  bandwidth (GEMMs and packer)  x  memory bandwidth ratio
  FP16 GEMM peak                x  "Peak FP16 Tensor TFLOPS with FP32 Accumulate" ratio
  FP4 GEMM peak                 x  "Peak FP4 Tensor TFLOPS with FP32 Accumulate" ratio
  packer per-element cost tau   /  (SMs x boost clock) ratio
  fixed per-call costs c        unchanged
Writes y4_prediction.json: predicted crossover N per GPU, packer path and (M, K).
  python experiments/phase_b/2026-12-02-controlled/y4_predict.py"""
import json
import math
from pathlib import Path
from scripts import fp4_breakeven_model as bm

HERE = Path(__file__).parent
X6 = HERE.parent / "2026-11-25-best-baselines" / "x6_prediction.json"
SPECS = {  # memory GB/s, FP16 tensor dense (FP32 acc), FP4 tensor dense, SMs, boost MHz
    "RTX 5090": (1792, 209.5, 1676, 170, 2407),
    "RTX 5080": (960, 112.6, 900.4, 84, 2617),
    "RTX 5070 Ti": (896, 87.9, 703, 70, 2452),
    "RTX 5070": (672, 61.7, 493.9, 48, 2512),
}
PACK_BYTES = {"fp32": 4.5625, "fp16": 2.5625}


def scaled(p, gpu):
    bw, f16, f4, sm, mhz = SPECS[gpu]
    b0, h0, q0, s0, m0 = SPECS["RTX 5080"]
    r_bw, r_sm = bw / b0, sm * mhz / (s0 * m0)
    out = {k: list(v) for k, v in p.items()}
    out["fp16_mm"][1] += math.log(r_bw); out["fp16_mm"][2] += math.log(f16 / h0)
    out["fp4_gemm"][1] += math.log(r_bw); out["fp4_gemm"][2] += math.log(f4 / q0)
    out["pack"][1] += math.log(r_bw); out["pack"][2] -= math.log(r_sm)
    return out


def speedup(p, m, n, k, path):
    c, bandwidth, tau = (math.exp(x) for x in p["pack"])
    pack = c + m * k * (PACK_BYTES[path] / bandwidth + tau)
    return bm.model(p["fp16_mm"], "fp16_mm", m, n, k) / (pack + bm.model(p["fp4_gemm"], "fp4_gemm", m, n, k))


def main():
    base = json.loads(X6.read_text())["parameters_log"]
    dense, out = range(64, 8193, 64), {}
    for gpu in SPECS:
        p = scaled(base, gpu)
        out[gpu] = {path: {f"{m},{k}": bm.breakeven_n([(n, speedup(p, m, n, k, path)) for n in dense])
                           for m in (16384, 65536) for k in (512, 2048)} for path in PACK_BYTES}
        print(gpu, {path: [round(v) for v in d.values()] for path, d in out[gpu].items()})
    # self-check: the RTX 5080 row reproduces X6's own registered prediction
    ref = json.loads(X6.read_text())["predicted_breakeven_n"]
    assert all(abs(out["RTX 5080"][p][mk] - v) < 1e-6 for p in ref for mk, v in ref[p].items())
    (HERE / "y4_prediction.json").write_text(json.dumps({"specs": SPECS, "spec_source": __doc__.split("\n")[2:5],
                                                         "predicted_breakeven_n": out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
