"""X4 (STATUS 2026-12-07, pre-registered): CUTLASS 4.9 sm_120 NVFP4 conv with the ported FP4-output epilogue
(sm120_fp4out_fprop.py), chained over every eligible backbone chain of a2-cutlass/shapes.json: each layer writes NVFP4
values and E4M3 scales that the next layer reads as its input; the last layer writes FP16 (the block output).
Per layer the tile is A2's fastest (a4-headless/a2/cutlass.json). Synthetic operands as in A2.
Gate, per layer, before timing (store_d=True run):
  (a) D (FP16, bias + ReLU) matches an FP32 conv of the dequantized input and filter (upstream tolerance atol 0.1,
      rtol 0.01, on D / its max), and
  (b) the FP4 codes and E4M3 scales equal a torch NVFP4 quantization of that D on >= 99.9% of elements and scales.
Timing (store_d=False): the whole chain, 10 warmups + 100 CUDA-event-timed calls, median (as y1_bench / Y1b), plus the
measured layer-0 packing pass of the FP32 block input (a4-headless/a2/pack.json pack_ms[0]).
bmq:cutlass49.  python x4_chain.py OUT.json [--configs ...]"""
import argparse, json, os, statistics, sys
from pathlib import Path
import torch
import torch.nn.functional as F
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda
import importlib.util

HERE = Path(__file__).parent
ROOT = HERE.parent.parent / "2026-12-03-iiswc"
spec = importlib.util.spec_from_file_location("fp4out", HERE / "sm120_fp4out_fprop.py")
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
H = sys.modules[P.create_cute_tensor.__module__]
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
VEC = 16


def decode_fp4(storage, shape):
    b = storage.view(torch.uint8).reshape(-1)
    lo, hi = (b & 15).long(), (b >> 4).long()
    codes = torch.stack([lo, hi], -1).reshape(-1)  # element 2i in the low nibble (checked by self_test)
    mag = E2M1.to(codes.device)[codes & 7]
    return torch.where(codes >= 8, -mag, mag).reshape(shape), codes.reshape(shape)


def quant_ref(d, inv_g):
    """torch NVFP4 quantization of d [M, K] as the epilogue does it: E4M3 scale = amax/6*inv_g, E2M1 round-to-nearest-even."""
    g = d.float().reshape(d.shape[0], -1, VEC)
    sf = (g.abs().amax(-1) / 6 * inv_g).to(torch.float8_e4m3fn)
    scale = inv_g / sf.float()
    scale = torch.where(torch.isfinite(scale), scale, torch.zeros_like(scale))
    x = (g * scale[..., None]).clamp(-6, 6)
    grid = E2M1.to(x.device)
    idx = (x.abs()[..., None] - grid).abs().argmin(-1)  # nearest; ties go to the lower code, even E2M1 codes
    tie = ((x.abs()[..., None] - grid).abs() == (x.abs()[..., None] - grid).abs().min(-1, keepdim=True).values).sum(-1) > 1
    idx = torch.where(tie & (idx % 2 == 1), idx + 1, idx)
    codes = idx + 8 * ((x < 0) & (idx > 0)).long()
    return codes.reshape(d.shape[0], -1), sf


def self_test():
    """Nibble order of the FP4 storage: element 0 in the low nibble."""
    ref = [0.5, 6.0, -1.0, 3.0] * 8  # 32 values: the convert copies whole vectors
    src = torch.tensor(ref, device="cuda").float().reshape(1, 1, 1, 1, 32)
    t, st = H.create_cute_tensor(src, cutlass.Float4E2M1FN, leading_dim=4)
    vals, _ = decode_fp4(st, (32,))
    assert vals.tolist() == ref, vals.tolist()


COMPILED = {}


def compiled(fp4_out, store_d, tile, a, b, sfa, sfb, d, bias, q, sfo):
    key = (fp4_out, store_d, tile)
    if key not in COMPILED:
        conv = P.Sm120BlockScaledDenseImplicitGemmFpropKernel(cutlass.Float32, VEC, tile, fp4_out=fp4_out, store_d=store_d)
        mac = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
        COMPILED[key] = cute.compile(conv, a, b, sfa, sfb, d, bias, None, cutlass.Float32(1.0), q, sfo, cutlass.Float32(1.0),
                                     0.0, *H.trace_conv_scalars(), mac, cuda.CUstream(torch.cuda.current_stream().cuda_stream),
                                     H.EPILOGUE_ACTIVATIONS["relu"]["device"])
    return COMPILED[key]


def build_chain(layers, tiles):
    """Operands for every layer; layer i's FP4 output storage is layer i+1's input."""
    L = []
    l0 = layers[0]
    x0 = torch.randn(1, 1, l0["h"], l0["w"], l0["c"], device="cuda").clamp(-6, 6)
    a, a_st = H.create_cute_tensor(x0, cutlass.Float4E2M1FN, leading_dim=4)
    sfa_ref, sfa, sfa_st = H.create_scale_factor_tensor_unswizzled(1, l0["h"] * l0["w"], l0["c"], VEC, cutlass.Float8E4M3FN)
    for i, l in enumerate(layers):
        tile = tiles[i]
        _, P_, Q_ = P.compute_zpq((1, l["h"], l["w"]), (1, 3, 3), (1, l["stride"], l["stride"]), (0, l["pad"], l["pad"]),
                                  (0, l["pad"], l["pad"]), (1, 1, 1))
        w = torch.randn(l["k"], 1, 3, 3, l["c"], device="cuda").clamp(-6, 6)
        b, b_st = H.create_cute_tensor(w, cutlass.Float4E2M1FN, leading_dim=4)
        span = H.sfb_per_position_channels(l["c"], tile[2], VEC)
        sfb_ref, sfb, sfb_st = H.create_scale_factor_tensor_swizzled(1, l["k"], span * 9, VEC, cutlass.Float8E4M3FN)
        bias_st = torch.randn(l["k"], device="cuda") * 0.1
        bias = from_dlpack(bias_st, assumed_align=16).mark_layout_dynamic(leading_dim=0)
        d, d_st = H.create_cute_tensor(torch.zeros(1, 1, P_, Q_, l["k"], device="cuda"), cutlass.Float16, leading_dim=4)
        last = i == len(layers) - 1
        if last:
            q = sfo = nxt = None
        else:
            q, q_st = H.create_cute_tensor(torch.zeros(1, 1, P_, Q_, l["k"], device="cuda"), cutlass.Float4E2M1FN, leading_dim=4)
            _, sfo, sfo_st = H.create_scale_factor_tensor_unswizzled(1, P_ * Q_, l["k"], VEC, cutlass.Float8E4M3FN)
            nxt = (q_st, sfo_st)
        L.append(dict(l=l, tile=tile, a=a, a_st=a_st, sfa=sfa, sfa_st=sfa_st, b=b, w=w, b_st=b_st, sfb=sfb, sfb_ref=sfb_ref,
                      span=span, bias=bias, bias_st=bias_st, d=d, d_st=d_st, q=q, sfo=sfo, nxt=nxt, PQ=(P_, Q_), last=last,
                      rt=H.rt_conv_scalars(upper_pad=(0, l["pad"], l["pad"]), lower_pad=(0, l["pad"], l["pad"]),
                                           stride=(1, l["stride"], l["stride"]), dil=(1, 1, 1))))
        if not last:
            a, a_st, sfa, sfa_st = q, q_st, sfo, sfo_st
    return L


def dequant_input(e):
    l = e["l"]
    vals, _ = decode_fp4(e["a_st"], (l["h"] * l["w"], l["c"]))
    sf = e["sfa_st"].view(torch.float8_e4m3fn).float().reshape(l["h"] * l["w"], l["c"] // VEC)
    return (vals.reshape(-1, l["c"] // VEC, VEC) * sf[..., None]).reshape(1, l["h"], l["w"], l["c"])


def dequant_filter(e):
    l = e["l"]
    wv, _ = decode_fp4(e["b_st"], (l["k"], 9, l["c"]))
    sfb = e["sfb_ref"].squeeze(-1).reshape(l["k"], 9, e["span"])[..., : l["c"]].cuda()
    return (wv * sfb).reshape(l["k"], 3, 3, l["c"])


def run_layer(e, store_d, alpha, inv_g, stream):
    fp4 = not e["last"]
    fn = compiled(fp4, store_d or e["last"], e["tile"], e["a"], e["b"], e["sfa"], e["sfb"], e["d"], e["bias"], e["q"], e["sfo"])
    fn(e["a"], e["b"], e["sfa"], e["sfb"], e["d"], e["bias"], None, cutlass.Float32(alpha), e["q"], e["sfo"],
       cutlass.Float32(inv_g), *e["rt"], stream)


def main():
    p = argparse.ArgumentParser(); p.add_argument("out", type=Path); p.add_argument("--configs", nargs="+")
    args = p.parse_args()
    self_test()
    shapes = json.loads((ROOT / "a2-cutlass/shapes.json").read_text())
    a2 = json.loads((ROOT / "a4-headless/a2/cutlass.json").read_text())["configs"]
    pack = json.loads((ROOT / "a4-headless/a2/pack.json").read_text())
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    out = {}
    for config, chains in shapes.items():
        if args.configs and config not in args.configs:
            continue
        rows = []
        for ch in chains:
            tiles = [eval(r["tile"]) for r in a2[config] if r["block"] == ch["block"]]
            L = build_chain(ch["layers"], tiles)
            # gate run: every layer with D stored, global scales from this run's D (calibration, outside timing)
            alphas, inv_gs, gate = [1.0] * len(L), [1.0] * len(L), []
            for i, e in enumerate(L):
                l, (P_, Q_) = e["l"], e["PQ"]
                xin, wf = dequant_input(e), dequant_filter(e)
                ref = F.conv2d(xin.permute(0, 3, 1, 2), wf.permute(0, 3, 1, 2), stride=l["stride"], padding=l["pad"])
                # synthetic operands overflow FP16; alpha (a runtime scalar, which would also carry the previous layer's
                # global scale) normalizes the accumulator so max |D| is about 8
                alphas[i] = 8.0 / max(float(ref.abs().max()), 1e-12)
                run_layer(e, True, alphas[i], 1.0, stream); torch.cuda.synchronize()
                dmax = float(e["d_st"].float().abs().max())
                inv_gs[i] = 6 * 448 / max(dmax, 1e-12)  # scale so the largest block uses the top of E4M3
                run_layer(e, True, alphas[i], inv_gs[i], stream); torch.cuda.synchronize()
                ref = torch.relu(alphas[i] * ref + e["bias_st"][None, :, None, None]).permute(0, 2, 3, 1).reshape(-1, l["k"])
                d = e["d_st"].float().reshape(-1, l["k"])
                scale = max(float(ref.abs().max()), 1e-12)
                d_ok = bool(torch.allclose(d / scale, ref / scale, atol=0.1, rtol=1e-2))
                row = {"layer": i, "d_matches_reference": d_ok, "d_rel_l2": float((d - ref).norm() / ref.norm().clamp_min(1e-12))}
                if not e["last"]:
                    q_st, sfo_st = e["nxt"]
                    _, codes = decode_fp4(q_st, (P_ * Q_, l["k"]))
                    rcodes, rsf = quant_ref(e["d_st"].reshape(-1, l["k"]), inv_gs[i])
                    sf_eq = float((sfo_st.view(torch.uint8).reshape(-1) == rsf.view(torch.uint8).reshape(-1)).float().mean())
                    q_eq = float((codes.reshape(-1) == rcodes.reshape(-1)).float().mean())
                    row.update(fp4_codes_equal=q_eq, scales_equal=sf_eq, nonzero_codes=float(((codes & 7) > 0).float().mean()),
                               d_nonzero=float((d != 0).float().mean()))
                gate.append(row)
            ok = all(r.get("nonzero_codes", 1) > 0.1 for r in gate) and all(r["d_matches_reference"] and r.get("fp4_codes_equal", 1) >= 0.999 and r.get("scales_equal", 1) >= 0.999
                     for r in gate)
            # timing run: FP4 handoff only, D not stored except the last layer
            def chain():
                for i, e in enumerate(L):
                    run_layer(e, False, alphas[i], inv_gs[i], stream)
            for _ in range(10):
                chain()
            ts = []
            for _ in range(100):
                s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s0.record(); chain(); s1.record(); s1.synchronize(); ts.append(s0.elapsed_time(s1))
            conv_ms = statistics.median(ts)
            first_pack = pack[f"{config}/{ch['block']}"]["pack_ms"][0]
            rows.append({"block": ch["block"], "tiles": [str(t) for t in tiles], "gate": gate, "gate_passed": ok,
                         "chain_conv_ms": conv_ms, "first_pack_ms": first_pack, "chain_ms": conv_ms + first_pack})
            print(config, ch["block"], "gate", ok, "chain", round(conv_ms, 4), "+pack", round(first_pack, 4), flush=True)
        out[config] = {"chains": rows, "total_ms": sum(r["chain_ms"] for r in rows), "gate_passed": all(r["gate_passed"] for r in rows)}
        args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
