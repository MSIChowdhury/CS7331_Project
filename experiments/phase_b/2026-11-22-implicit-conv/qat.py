"""A7 (registered 2026-11-23): distillation QAT of the implicit FP4 conv chains. bmq:sparse-int8, GPU.
Start from A4 (equalized). Trainable: every chain conv's equalized weight and bias. Frozen: global scales (ag, wg),
equalization (inv_s), everything outside backbone_2d blocks; kernels unchanged. Forward = the deployed recipe
(the extension's own packers + dequantize, BF16 rounding, bias, ReLU) with straight-through gradients. Teacher = the
same blocks in FP32 with the folded weights, on the same block-0 input captured from the FP4 pipeline. Loss = sum over
blocks of relative MSE of the block output. Data: training-split frames outside every BMQ role (seed 7331).
lr from the registered grid, picked by loss on the 50 A6 controller_train frames (no validation data).
  python experiments/phase_b/2026-11-22-implicit-conv/qat.py --config C [--steps N --frames N --lrs ...]
Writes qat/<config>/{chain.pt,summary.json}; e2e.py accuracy --qat deploys chain.pt."""
import argparse
import importlib.util
import json
import math
import random
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from scripts import fused_e2e as fe
from src.pipeline import fused_lowering as fu
from src.pipeline import implicit_conv as ic

HERE = Path(__file__).parent
spec_ = importlib.util.spec_from_file_location("e2e", HERE / "e2e.py")
e2e = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(e2e)


class Stop(Exception):
    pass


def block_input(h, raw):
    """backbone_2d input (spatial_features) of the FP4 pipeline; stops the forward there."""
    seen = {}

    def pre(module, args):
        seen["x"] = args[0]["spatial_features"].float().clone()
        raise Stop
    hook = h.model.backbone_2d.register_forward_pre_hook(pre)
    try:
        with torch.inference_mode():
            h.run(raw)
    except Stop:
        pass
    finally:
        hook.remove()
    return seen["x"].clone()  # normal (non-inference) tensor


def frames_for(config, h, spec, entry):
    """(train ids, loader, selection ids, loader): the locally present training split minus the 50 A6 selection
    frames and every held-out role. KITTI has only 300 training frames on disk (all BMQ roles but the val-split ones)."""
    if spec["dataset"] == "nuscenes":
        roles = json.loads(Path(entry["precision"]["fp4"]["data_manifest"]).read_text())["roles"]
        held = set(roles["full_validation"]) | set(roles["controller_validation"]) | set(roles["controller_test"])
        sel = roles["controller_train"][:50]
        h.wrapper._load_training_points(sel[0])  # builds the train-info reader
        pool = sorted(t for t in h.wrapper.calibration_indices if t not in held | set(sel))
        return pool, h.wrapper._load_training_points, sel, h.wrapper.load_training_frame
    roles = json.loads(fe.KITTI.read_text())["roles"]
    held = set(roles["full_validation"]) | set(roles["controller_validation"]) | set(roles["controller_test"])
    sel = [f for f in roles["controller_train"] if f not in held | set(roles["calibration"])][:50]
    train = set(Path("/opt/OpenPCDet/data/kitti/ImageSets/train.txt").read_text().split())
    pool = sorted(f for f in train - held - set(sel) if (Path("data/kitti/training/velodyne") / f"{f}.bin").exists())
    return pool, h.load_frame, sel, h.load_frame


class Chains:
    """Student (fake-quantized implicit recipe) and teacher (FP32) over the backbone_2d chains."""

    def __init__(self, h):
        self.ext, self.layers = ic.load(), []
        for b, block in enumerate(h.model.backbone_2d.blocks):
            spec = ic.chain_spec(block)
            assert spec is not None and hasattr(block, "_bmq_chain"), f"block {b} not an installed implicit chain"
            row = []
            for (conv, s, p), layer in zip(spec, block._bmq_chain):
                op = conv.op
                w = op.weight[:op.n, :op.k].detach().clone().float().reshape(op.n, op.k // 9, 3, 3)
                bias = (op.bias.detach().clone().float() if op.bias is not None else torch.zeros(op.n, device=w.device))
                inv = layer["inv_s"].clone()
                row.append({"stride": s, "pad": p, "ag": layer["ag"], "wg": layer["wg"], "inv_s": inv,
                            "w_t": w, "b_t": bias.clone(),
                            "w": torch.nn.Parameter((w / inv[None, :, None, None]).contiguous()),
                            "b": torch.nn.Parameter(layer["bias"].detach().clone().float() if layer["bias"].numel() else bias)})
            self.layers.append(row)

    def params(self):
        return [t for row in self.layers for l in row for t in (l["w"], l["b"])]

    def _qx(self, x, l):
        xs = x * l["inv_s"][None, :, None, None]
        with torch.no_grad():
            n, c, hh, ww = x.shape
            bits, sc = self.ext.quantize_nchw(x.detach().contiguous(), l["ag"], l["inv_s"])
            q = ic.dequantize(bits, sc, l["ag"]).reshape(n, hh, ww, c).permute(0, 3, 1, 2)
        return xs + (q - xs).detach()

    def _qw(self, l):
        w = l["w"]
        with torch.no_grad():
            cout, cin = w.shape[:2]
            bits, sc = self.ext.quantize_rows(w.detach().permute(0, 2, 3, 1).reshape(cout, -1).contiguous(), l["wg"])
            q = ic.dequantize(bits, sc, l["wg"]).reshape(cout, 3, 3, cin).permute(0, 3, 1, 2)
        return w + (q - w).detach()

    def student(self, x):
        outs = []
        for row in self.layers:
            for l in row:
                y = F.conv2d(self._qx(x, l), self._qw(l), stride=l["stride"], padding=l["pad"])
                y = y + (y.bfloat16().float() - y).detach()
                x = torch.relu(y + l["b"][None, :, None, None])
            outs.append(x)
        return outs

    @torch.no_grad()
    def teacher(self, x):
        outs = []
        for row in self.layers:
            for l in row:
                x = torch.relu(F.conv2d(x, l["w_t"], l["b_t"], stride=l["stride"], padding=l["pad"]))
            outs.append(x)
        return outs

    def loss(self, x):
        return sum(((s - t) ** 2).mean() / (t ** 2).mean().clamp_min(1e-12) for s, t in zip(self.student(x), self.teacher(x)))

    def state(self):
        return [[{"w": l["w"].detach().clone(), "b": l["b"].detach().clone()} for l in row] for row in self.layers]

    def load_state(self, state):
        with torch.no_grad():
            for row, srow in zip(self.layers, state):
                for l, s in zip(row, srow):
                    l["w"].copy_(s["w"]); l["b"].copy_(s["b"])


def deploy(model, state):
    """Pack trained weights into the installed implicit chains (same wg, so same kernels and scales)."""
    ext = ic.load()
    for block, srow in zip(model.backbone_2d.blocks, state):
        for layer, s in zip(block._bmq_chain, srow):
            w = s["w"].to(layer["inv_s"].device).float()
            layer["w"] = ext.quantize_rows(w.permute(0, 2, 3, 1).reshape(w.shape[0], -1).contiguous(), layer["wg"])
            layer["bias"] = s["b"].to(w.device).float().contiguous()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", choices=fe.CONFIGS, required=True)
    p.add_argument("--frames", type=int, default=1000); p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lrs", type=float, nargs="+", default=[3e-5, 1e-4, 3e-4])  # registered grid
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--seed", type=int, default=7331, help="X4 (2026-11-25): fine-tuning seed; 7331 reproduces A7")
    args = p.parse_args()
    out = args.output or HERE / ("qat" if args.seed == 7331 else f"qat-seed{args.seed}") / args.config
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    spec, entry, root, h, _ = fe.setup(args.config)
    fu.configure_f3("fp4"); e2e.install(args.config, h, entry, True)  # A4 chains installed (builds _bmq_chain)
    pool, load, sel_ids, sel_load = frames_for(args.config, h, spec, entry)
    train = random.Random(args.seed).sample(pool, min(args.frames, len(pool)))
    started = time.monotonic()
    print(f"{args.config}: pool {len(pool)}, train {len(train)}, selection {len(sel_ids)}", flush=True)
    sel = [block_input(h, sel_load(f)).cpu() for f in sel_ids]  # block input does not depend on the chain weights
    print(f"captured selection inputs in {time.monotonic() - started:.0f} s, shape {tuple(sel[0].shape)}", flush=True)
    chains = Chains(h)
    init = chains.state()

    def evaluate():
        with torch.no_grad():
            return float(sum(float(chains.loss(x.cuda())) for x in sel) / len(sel))
    summary = {"config": args.config, "seed": args.seed, "train_frames": len(train), "selection_frames": len(sel_ids), "steps": args.steps,
               "init_selection_loss": evaluate(), "runs": {}}
    print("init selection loss", summary["init_selection_loss"], flush=True)
    best = None
    for lr in args.lrs:
        chains.load_state(init)
        opt = torch.optim.Adam(chains.params(), lr=lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * i / args.steps)))
        order, t0, curve = random.Random(lr.hex() if args.seed == 7331 else f"{args.seed}-{lr.hex()}").choices(train, k=args.steps), time.monotonic(), []
        for i, f in enumerate(order):  # online capture: 1000 full-size inputs do not fit in memory
            loss = chains.loss(block_input(h, load(f)))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            curve.append(float(loss))
            if (i + 1) % 250 == 0:
                print(f"lr {lr:g} step {i + 1}: train loss (last 250) {sum(curve[-250:]) / 250:.4f}", flush=True)
        run = {"selection_loss": evaluate(), "seconds": time.monotonic() - t0,
               "train_loss_first_250": sum(curve[:250]) / 250, "train_loss_last_250": sum(curve[-250:]) / 250}
        summary["runs"][f"{lr:g}"] = run
        print(f"lr {lr:g}", json.dumps(run), flush=True)
        if best is None or run["selection_loss"] < best[0]:
            best = (run["selection_loss"], lr, chains.state())
    summary["picked_lr"] = best[1]; summary["seconds"] = time.monotonic() - started
    # self-check: the deployed kernels reproduce the trained recipe (teacher loss of kernel output ~ of student)
    chains.load_state(best[2]); deploy(h.model, best[2])
    kernel, student = [], []
    with torch.no_grad():
        for x in sel[:5]:
            x = x.cuda(); t = chains.teacher(x); y = x
            outs = []
            for block in h.model.backbone_2d.blocks:
                y = block(y); outs.append(y)
            rel = lambda a: float(sum(((s - r) ** 2).mean() / (r ** 2).mean() for s, r in zip(a, t)))
            kernel.append(rel(outs)); student.append(rel(chains.student(x)))
    summary["deploy_check"] = {"kernel_loss": sum(kernel) / 5, "student_loss": sum(student) / 5}
    assert summary["deploy_check"]["kernel_loss"] < 1.1 * summary["deploy_check"]["student_loss"] + 1e-3, summary["deploy_check"]
    torch.save({"lr": best[1], "state": [[{k: v.cpu() for k, v in l.items()} for l in row] for row in best[2]]}, out / "chain.pt")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
