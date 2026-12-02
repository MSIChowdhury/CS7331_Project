"""Y1a gate (registered 2026-12-02, STATUS): packed INT8 chains reproduce the X2b fake-quant student. bmq:sparse-int8.
  synthetic: random shapes (stride 1/2, pad 0/1, M not a tile multiple), each conv vs dequantized F.conv2d.
  real: 3 sweep frames per config, every chain of the matched FP16 family with X2b weights/scales:
    per conv (teacher forcing, same INT8 input) >= 99.9% of INT8 output codes equal requantizing the FP32 reference;
    chain output vs int8_qat.Chains8.student relative MSE < 1e-4.
  python experiments/phase_b/2026-12-02-controlled/y1_check.py --output DIR"""
import argparse
import importlib.util
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu
from src.pipeline import implicit_conv as ic
from src.pipeline import int8_implicit as i8

BEST = Path(__file__).parent.parent / "2026-11-25-best-baselines"


def mod(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def ref_conv(act, n, h, w, c, wq, ws, b, a, s, p):
    x = act.float().reshape(n, h, w, c).permute(0, 3, 1, 2) * a
    wt = (wq.float() * ws[:, None]).reshape(wq.shape[0], 3, 3, c).permute(0, 3, 1, 2)
    return torch.relu(F.conv2d(x, wt, b, stride=s, padding=p))


def synthetic():
    ext, g, rows = i8.load(), torch.Generator(device="cuda").manual_seed(7331), []
    for n, h, w, c, cout, s, p in [(1, 37, 53, 64, 64, 1, 1), (1, 64, 64, 128, 128, 2, 1), (2, 31, 29, 192, 256, 1, 0),
                                   (1, 100, 88, 256, 64, 1, 1), (1, 17, 300, 64, 384, 2, 0)]:
        x = torch.randn(n, c, h, w, device="cuda", generator=g)
        wt = torch.randn(cout, c, 3, 3, device="cuda", generator=g) * 0.05
        b = torch.randn(cout, device="cuda", generator=g) * 0.1
        a, a_out = float(x.abs().max()) / 127, 0.05
        act = ext.quantize_nchw(x.contiguous(), a)
        qref = (x / a).round().clamp(-127, 127).permute(0, 2, 3, 1).reshape(-1, c).to(torch.int8)
        wq, ws = i8.pack_weight(wt)
        out, oq = ext.conv(act, wq, ws, b, ic.geometry(n, h, w, c, cout, 3, 3, s, s, p, p), a, True, a_out, True)
        ref = ref_conv(act, n, h, w, c, wq, ws, b, a, s, p)
        rq = (ref / a_out).round().clamp(-127, 127).permute(0, 2, 3, 1).reshape(-1, cout).to(torch.int8)
        rows.append({"shape": [n, h, w, c, cout, s, p], "quantize_equal": bool(torch.equal(act, qref)),
                     "rel_err": float((out - ref).norm() / ref.norm()), "codes_equal": float((oq == rq).float().mean())})
        print(rows[-1], flush=True)
    return rows, all(r["quantize_equal"] and r["rel_err"] < 1e-5 and r["codes_equal"] >= 0.999 for r in rows)


def real(frames):
    e2e = mod(Path(__file__).parent.parent / "2026-11-22-implicit-conv" / "e2e.py", "e2e")
    q8 = mod(BEST / "int8_qat.py", "int8_qat")
    from src.pipeline import trt_chain
    ext, report, ok = i8.load(), {}, True
    for config in fe.CONFIGS:
        spec, entry, root, fp4, sweep = fe.setup(config); fp4.remove_diagnostics(); del fp4
        h = e2e.best_harness(spec, entry, root)
        scales, weights = e2e.int8_finetuned(config)
        fu.configure(None, True, True); trt_chain.install(h.model, "fp16")  # chain specs for Chains8
        chains = q8.Chains8(h.model, scales)
        chains.load_state({i: [{"w": w, "b": b} for w, b in row] for i, row in weights.items()})
        ic.remove(h.model); i8.install(h.model, scales, weights)
        rows = []
        for frame in sweep[:frames]:
            x0 = q8.qat.block_input(h, h.load_frame(frame)).cuda()
            with torch.no_grad():
                student, x, layers, outs = chains.student(x0), x0, [], []
                for b, block in enumerate(h.model.backbone_2d.blocks):
                    if not hasattr(block, "_bmq_i8"):
                        continue
                    n, c, hh, ww = x.shape
                    act = ext.quantize_nchw(x.float().contiguous(), block._bmq_i8[0]["a"])
                    for j, l in enumerate(block._bmq_i8):  # teacher forcing: same INT8 input to kernel and reference
                        last = j == len(block._bmq_i8) - 1
                        nxt = 0.0 if last else block._bmq_i8[j + 1]["a"]
                        g = ic.geometry(n, hh, ww, c, l["cout"], 3, 3, l["stride"], l["stride"], l["pad"], l["pad"])
                        out, oq = ext.conv(act, l["wq"], l["ws"], l["b"], g, l["a"], True, nxt, True)
                        ref = ref_conv(act, n, hh, ww, c, l["wq"], l["ws"], l["b"], l["a"], l["stride"], l["pad"])
                        row = {"block": b, "layer": j, "rel_err": float((out - ref).norm() / ref.norm().clamp_min(1e-12))}
                        if not last:
                            rq = (ref / nxt).round().clamp(-127, 127).permute(0, 2, 3, 1).reshape(-1, l["cout"]).to(torch.int8)
                            row["codes_equal"] = float((oq == rq).float().mean())
                            act = oq
                        layers.append(row)
                        hh, ww, c = out.shape[2], out.shape[3], l["cout"]
                    x = block(x); outs.append(x)
            rel = [float(((o - s) ** 2).mean() / (s ** 2).mean().clamp_min(1e-12)) for o, s in zip(outs, student)]
            good = all(r.get("codes_equal", 1.0) >= 0.999 for r in layers) and max(rel) < 1e-4
            ok &= good
            rows.append({"frame": frame, "chain_rel_mse_vs_student": rel, "layers": layers, "passed": good})
            print(config, frame, good, [round(r, 8) for r in rel], min(r.get("codes_equal", 1) for r in layers), flush=True)
        report[config] = rows
        ic.remove(h.model); fu.configure(None); h.remove_diagnostics(); del h; torch.cuda.empty_cache()
    return report, ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True); p.add_argument("--frames", type=int, default=3)
    p.add_argument("--synthetic-only", action="store_true")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    syn, syn_ok = synthetic()
    rep, real_ok = ({}, True) if args.synthetic_only else real(args.frames)
    out = {"synthetic": syn, "synthetic_passed": syn_ok, "real": rep, "real_passed": real_ok, "passed": syn_ok and real_ok}
    (args.output / "check.json").write_text(json.dumps(out, indent=1) + "\n")
    print("passed", out["passed"], flush=True)


if __name__ == "__main__":
    main()
