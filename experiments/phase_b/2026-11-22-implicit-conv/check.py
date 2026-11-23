"""A correctness gate (before any timing). bmq:sparse-int8, GPU.
1. quantize_rows: packed bytes identical to the pinned packer (fast_lowering's pack), dequantized values identical to
   its FP32 reference. 2. quantize_nchw == quantize_rows on the NHWC view. 3. implicit conv vs an FP32 reference built
   from the same packed operands (dequantize -> F.conv2d -> BF16 round -> bias -> ReLU): FP32 NCHW output within one
   BF16 ulp, and the packed output equal to quantize_rows of the kernel's own FP32 output (same values, same bytes).
  python experiments/phase_b/2026-11-22-implicit-conv/check.py"""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from src.pipeline import fast_lowering as fl
from src.pipeline.implicit_conv import dequantize, geometry, load

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(7331)
ext, pinned = load(), fl.load_cached_fp4()
report = {}

# 1. byte identity with the pinned packer
x = torch.randn(256, 576, device="cuda") * torch.rand(256, 1, device="cuda") * 5
x[3] = 0  # an all-zero row
g = float(x.abs().max()) / (6 * 448)
bits, scales = ext.quantize_rows(x, g)
packed, _, restored = pinned.pack(x, 256, 16, True, g, True)
report["bytes_identical_to_pinned"] = bool(torch.equal(bits.flatten(), packed))
report["values_identical_to_pinned_reference"] = bool(torch.equal(dequantize(bits, scales, g), restored))

# 2. NCHW path
xn = torch.randn(2, 128, 9, 11, device="cuda")
b1, s1 = ext.quantize_nchw(xn, 0.01, torch.empty(0, device="cuda"))
b2, s2 = ext.quantize_rows(xn.permute(0, 2, 3, 1).reshape(-1, 128).contiguous(), 0.01)
report["nchw_equals_rows"] = bool(torch.equal(b1, b2) and torch.equal(s1, s2))
inv = torch.rand(128, device="cuda") + 0.1  # A4 equalization vector
b3, s3 = ext.quantize_nchw(xn, 0.01, inv)
b4, s4 = ext.quantize_rows((xn * inv[None, :, None, None]).permute(0, 2, 3, 1).reshape(-1, 128).contiguous(), 0.01)
report["nchw_equalized_equals_rows"] = bool(torch.equal(b3, b4) and torch.equal(s3, s4))

# 3. conv vs reference
cases = [(1, 30, 26, 64, 64, 1, 1), (1, 31, 27, 64, 128, 2, 1), (2, 17, 13, 128, 128, 1, 1), (1, 20, 18, 256, 256, 1, 1),
         (1, 34, 30, 128, 256, 2, 1), (1, 25, 21, 64, 64, 1, 0)]
report["conv"] = []
for n, h, w, c, cout, s, p in cases:
    x = torch.relu(torch.randn(n, c, h, w, device="cuda"))
    wt = torch.randn(cout, c, 3, 3, device="cuda") * 0.05
    bias = torch.randn(cout, device="cuda") * 0.1
    ag, wg = float(x.abs().max()) / 2688, float(wt.abs().max()) / 2688
    ab, asc = ext.quantize_nchw(x.contiguous(), ag, torch.empty(0, device="cuda"))
    wb, wsc = ext.quantize_rows(wt.permute(0, 2, 3, 1).reshape(cout, -1).contiguous(), wg)
    out, ob, osc = ext.conv(ab, asc, wb, wsc, bias, geometry(n, h, w, c, cout, 3, 3, s, s, p, p), ag * wg, True, 0.02, True, torch.empty(0, device="cuda"))
    xa = dequantize(ab, asc, ag).reshape(n, h, w, c).permute(0, 3, 1, 2)
    wa = dequantize(wb, wsc, wg).reshape(cout, 3, 3, c).permute(0, 3, 1, 2)
    ref = torch.relu(F.conv2d(xa, wa, stride=s, padding=p).bfloat16().float() + bias[None, :, None, None])
    ulp = (ref.abs() * 2 ** -7).clamp_min(1e-6)
    bad = ((out - ref).abs() > ulp).float().mean().item()
    rb, rs = ext.quantize_rows(out.permute(0, 2, 3, 1).reshape(-1, cout).contiguous(), 0.02)
    oinv = torch.rand(cout, device="cuda") + 0.1
    out2, ob2, osc2 = ext.conv(ab, asc, wb, wsc, bias, geometry(n, h, w, c, cout, 3, 3, s, s, p, p), ag * wg, True, 0.02, True, oinv)
    rb2, rs2 = ext.quantize_rows((out2 * oinv[None, :, None, None]).permute(0, 2, 3, 1).reshape(-1, cout).contiguous(), 0.02)
    row = {"case": [n, h, w, c, cout, s, p], "shape_ok": list(out.shape) == list(ref.shape),
           "fraction_beyond_one_bf16_ulp": bad, "max_abs_diff": float((out - ref).abs().max()),
           "packed_output_identical": bool(torch.equal(ob, rb) and torch.equal(osc, rs)),
           "equalized_packed_output_identical": bool(torch.equal(out2, out) and torch.equal(ob2, rb2) and torch.equal(osc2, rs2))}
    report["conv"].append(row)
    print(row, flush=True)
report["passed"] = (report["bytes_identical_to_pinned"] and report["values_identical_to_pinned_reference"]
                    and report["nchw_equals_rows"] and all(r["shape_ok"] and r["fraction_beyond_one_bf16_ulp"] < 1e-3
                                                          and r["packed_output_identical"] and r["equalized_packed_output_identical"] for r in report["conv"])
                    and report["nchw_equalized_equals_rows"])
print(json.dumps({k: v for k, v in report.items() if k != "conv"}), flush=True)
Path(__file__).with_name("check.json").write_text(json.dumps(report, indent=2) + "\n")
