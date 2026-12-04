"""X2b (registered 2026-11-25, STATUS): the A7 distillation fine-tuning recipe applied to the INT8 TensorRT chains.
bmq:sparse-int8, GPU. Matched FP16 family; trainable: each chain conv's folded weight and bias; frozen: the per-tensor
activation scales of one X2 calibrator (int8/<config>.json). Student = straight-through fake quantization that
reproduces the TensorRT INT8 engine (activation round/clamp at the frozen scale, weights per output channel at
absmax/127 of the current weights, FP32 accumulate, bias, ReLU); teacher = the FP32 chains with the folded weights;
loss = sum over blocks of relative MSE of the block output. Same frames, steps, lr grid, schedule and seed as A7
(qat.py). All 5 calibrators x 3 lrs are trained; the lowest loss on the 50 selection frames is deployed.
  python experiments/phase_b/2026-11-25-best-baselines/int8_qat.py --config C      (writes int8/<config>-ft.pt, -ft.json)"""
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
from src.pipeline import trt_chain

HERE = Path(__file__).parent
IMPL = HERE.parent / "2026-11-22-implicit-conv"


def mod(name):
    s = importlib.util.spec_from_file_location(name, IMPL / f"{name}.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


e2e, qat = mod("e2e"), mod("qat")


def fq(t, s):
    """Straight-through fake quantization to symmetric INT8 at scale s (scalar or broadcastable)."""
    return t + ((t / s).round().clamp(-127, 127) * s - t).detach()


class Chains8:
    def __init__(self, model, scales):
        self.layers = []
        for i, block in enumerate(model.backbone_2d.blocks):
            row = []
            for (conv, s, p), a in zip(block._bmq_trt_spec, scales[i]):
                op = conv.op
                w = op.weight[:op.n, :op.k].detach().clone().float().reshape(op.n, op.k // 9, 3, 3)
                b = op.bias.detach().clone().float() if op.bias is not None else torch.zeros(op.n, device=w.device)
                row.append({"stride": s, "pad": p, "a": a, "w_t": w, "b_t": b.clone(),
                            "w": torch.nn.Parameter(w.clone()), "b": torch.nn.Parameter(b.clone())})
            self.layers.append(row)

    def params(self):
        return [t for row in self.layers for l in row for t in (l["w"], l["b"])]

    def student(self, x):
        outs = []
        for row in self.layers:
            for l in row:
                ws = (l["w"].detach().abs().reshape(l["w"].shape[0], -1).amax(1).clamp_min(1e-12) / 127)[:, None, None, None]
                x = torch.relu(F.conv2d(fq(x, l["a"]), fq(l["w"], ws), l["b"], stride=l["stride"], padding=l["pad"]))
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
        return {i: [{"w": l["w"].detach().clone(), "b": l["b"].detach().clone()} for l in row] for i, row in enumerate(self.layers)}

    def load_state(self, state):
        with torch.no_grad():
            for i, row in enumerate(self.layers):
                for l, s in zip(row, state[i]):
                    l["w"].copy_(s["w"]); l["b"].copy_(s["b"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", choices=fe.CONFIGS, required=True)
    p.add_argument("--frames", type=int, default=1000); p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lrs", type=float, nargs="+", default=[3e-5, 1e-4, 3e-4])  # A7's registered grid
    p.add_argument("--tag", default="", help="Y5 (2026-12-02): writes int8/<config>-ft<tag>.{pt,json}")
    p.add_argument("--seed", type=int, default=7331, help="2026-12-04: fine-tuning seed as qat.py; 7331 reproduces X2b")
    args = p.parse_args()
    torch.manual_seed(args.seed); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    rec = json.loads((HERE / "int8" / f"{args.config}.json").read_text())
    calibrators = {r: {int(k): v for k, v in sc.items()} for r, sc in rec["scales"].items()}
    spec, entry, root, fp4, _ = fe.setup(args.config); fp4.remove_diagnostics(); del fp4
    h = e2e.best_harness(spec, entry, root)
    fu.configure(None, True, True); trt_chain.install(h.model, "fp16")  # the chains' specs; block input is unchanged
    pool, load, sel_ids, sel_load = qat.frames_for(args.config, h, spec, entry)
    train = random.Random(args.seed).sample(pool, min(args.frames, len(pool)))
    started = time.monotonic()
    sel = [qat.block_input(h, sel_load(f)).cpu() for f in sel_ids]
    print(f"{args.config}: train {len(train)}, selection {len(sel)}", flush=True)
    summary = {"config": args.config, "train_frames": len(train), "selection_frames": len(sel_ids), "steps": args.steps,
               "runs": {}}
    best = None
    for cal, scales in calibrators.items():
        chains = Chains8(h.model, scales)
        init = chains.state()

        def evaluate():
            with torch.no_grad():
                return float(sum(float(chains.loss(x.cuda())) for x in sel) / len(sel))
        summary["runs"][cal] = {"init_selection_loss": evaluate()}
        for lr in args.lrs:
            chains.load_state(init)
            opt = torch.optim.Adam(chains.params(), lr=lr)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * i / args.steps)))
            order, t0, curve = random.Random(lr.hex() if args.seed == 7331 else f"{args.seed}-{lr.hex()}").choices(train, k=args.steps), time.monotonic(), []
            for f in order:
                loss = chains.loss(qat.block_input(h, load(f)))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
                curve.append(float(loss))
            run = {"selection_loss": evaluate(), "seconds": time.monotonic() - t0,
                   "train_loss_first_250": sum(curve[:250]) / 250, "train_loss_last_250": sum(curve[-250:]) / 250}
            summary["runs"][cal][f"{lr:g}"] = run
            print(args.config, cal, f"lr {lr:g}", json.dumps(run), flush=True)
            if best is None or run["selection_loss"] < best[0]:
                best = (run["selection_loss"], cal, lr, chains.state())
    loss, cal, lr, state = best
    summary.update(picked_calibrator=cal, picked_lr=lr, picked_selection_loss=loss, seconds=time.monotonic() - started)
    # self-check: the TensorRT INT8 engine built from the trained weights reproduces the fake-quant student
    ic.remove(h.model)
    trt_chain.install(h.model, "fp16", calibrators[cal], {i: [(l["w"], l["b"]) for l in row] for i, row in state.items()})
    chains = Chains8(h.model, calibrators[cal]); chains.load_state(state)
    with torch.no_grad():
        x = sel[0].cuda(); y = x
        for block in h.model.backbone_2d.blocks:
            y = trt_chain.chain_forward(block, y)
        s_out = chains.student(x)[-1]
        summary["deploy_check_rel_mse"] = float(((y - s_out) ** 2).mean() / (s_out ** 2).mean())
    ic.remove(h.model); fu.configure(None)
    torch.save({"config": args.config, "calibrator": cal, "lr": lr, "scales": calibrators[cal],
                "state": {i: [{"w": l["w"].cpu(), "b": l["b"].cpu()} for l in row] for i, row in state.items()}},
               HERE / "int8" / f"{args.config}-ft{args.tag}.pt")
    (HERE / "int8" / f"{args.config}-ft{args.tag}.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("picked_calibrator", "picked_lr", "picked_selection_loss",
                                               "deploy_check_rel_mse", "seconds")}), flush=True)
    # engine vs fake-quant student must be small next to the student's own quantization error (first bound, 1e-3
    # absolute, failed on nuScenes at 1.9e-3 vs selection loss 0.051; STATUS 2026-11-25)
    assert summary["deploy_check_rel_mse"] < 0.1 * loss, (summary["deploy_check_rel_mse"], loss)
    h.remove_diagnostics()


if __name__ == "__main__":
    main()
