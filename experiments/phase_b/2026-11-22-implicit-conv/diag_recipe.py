"""Why implicit FP4 loses accuracy (PP KITTI Car AP_R11 71.35 vs pinned FP4 76.38): per conv of the PP KITTI blocks on
one real sweep frame, relative error vs the FP32 conv of the same folded weights for
  pinned   (c, kh, kw) K order: im2col rows quantized by the pinned packer (16 consecutive K = one channel's taps)
  implicit (kh, kw, c) K order: each pixel's 16 consecutive channels quantized once (this kernel's recipe)
both from the same FP32 activations and with the same global scales. Also checks pack_weight's permutation by
dequantizing nothing: the FP32 weight permuted to (kh, kw, c) and back must equal the original.
  python experiments/phase_b/2026-11-22-implicit-conv/diag_recipe.py"""
import torch
import torch.nn.functional as F
from scripts import fused_e2e as fe
from src.pipeline import fast_lowering as fl, fused_lowering as fu
from src.pipeline import implicit_conv as ic

torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
pinned = fl.load_cached_fp4(); ext = ic.load()
spec, entry, root, h, frames = fe.setup("pointpillars_kitti")
fu.configure_f3("fp4")
inputs = {}
hooks = [b.register_forward_pre_hook(lambda m, a, i=i: inputs.__setitem__(i, a[0].detach().clone()))
         for i, b in enumerate(h.model.backbone_2d.blocks)]
with torch.inference_mode():
    h.run(h.load_frame(frames[0])); torch.cuda.synchronize()
    for hk in hooks: hk.remove()
    rel = lambda a, b: float((a - b).norm() / b.norm())
    for i, block in enumerate(h.model.backbone_2d.blocks):
        x = inputs[i].float()
        for j, (conv, s, p) in enumerate(ic.chain_spec(block)):
            op = conv.op; cin = op.k // 9
            w = op.weight[:op.n, :op.k]
            wk = w.reshape(op.n, cin, 3, 3)
            perm = wk.permute(0, 2, 3, 1).reshape(op.n, -1).reshape(op.n, 3, 3, cin).permute(0, 3, 1, 2)
            assert torch.equal(perm, wk), "pack_weight permutation is not invertible as assumed"
            ref = F.conv2d(x, wk, stride=s, padding=p)
            # pinned recipe: im2col (c, kh, kw) rows, packer reference values
            cols = F.unfold(x, 3, padding=p, stride=s)[0].t().contiguous()            # [L, cin*9]
            _, _, qa = pinned.pack(cols, cols.shape[0], 16, True, op.activation_global, True)
            _, _, qw = pinned.pack(w.contiguous(), 128, op.n, False, op.weight_global, True)
            ho, wo = ref.shape[2:]
            y_pinned = (qa @ qw.t()).t().reshape(1, op.n, ho, wo)
            # implicit recipe
            ab, asc = ext.quantize_nchw(x.contiguous(), op.activation_global, torch.empty(0, device="cuda"))
            xa = ic.dequantize(ab, asc, op.activation_global).reshape(1, x.shape[2], x.shape[3], cin).permute(0, 3, 1, 2)
            wb, wsc = ic.pack_weight(op, cin, 3, 3)
            wa = ic.dequantize(wb, wsc, op.weight_global).reshape(op.n, 3, 3, cin).permute(0, 3, 1, 2)
            y_implicit = F.conv2d(xa, wa, stride=s, padding=p)
            y_act_only = F.conv2d(xa, wk, stride=s, padding=p)
            y_w_only = F.conv2d(x, wa, stride=s, padding=p)
            nz = x != 0
            qa_img = F.fold(qa.t()[None], x.shape[2:], 3, padding=p, stride=s) if False else None
            zero_imp = float(((xa == 0) & nz).sum() / nz.sum())
            zero_pin = float(((qa == 0) & (cols != 0)).sum() / (cols != 0).sum())
            print(f"      mean ref {float(ref.mean()):+.4f} pinned {float(y_pinned.mean()):+.4f} implicit "
                  f"{float(y_implicit.mean()):+.4f} | nonzero activations zeroed: pinned {zero_pin:.3f} implicit {zero_imp:.3f}")
            print(f"block {i} conv {j} cin {cin:3d}: rel err pinned {rel(y_pinned, ref):.4f}  implicit "
                  f"{rel(y_implicit, ref):.4f}  (activations only {rel(y_act_only, ref):.4f}, weights only "
                  f"{rel(y_w_only, ref):.4f})", flush=True)
            x = torch.relu(ref + op.bias[None, :, None, None])  # continue with the FP32 chain
