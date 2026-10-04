"""Check native CUTLASS FP4 on a real DSVT FFN projection; no pipeline timing claims."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import traceback

import torch
from src.data.kitti_manifest import frame_paths, sha256, verify_files
from src.pipeline.dsvt import DSVTKitti
from src.pipeline.native_fp4 import CUTLASS_COMMIT, load_extension, projection, source_identity


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--extension-cache",type=Path)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    cache=args.output/"cache";cache.mkdir(parents=True)
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"kind":"native_fp4_projection_setup",
        "pipeline":"dsvt","dataset":"kitti","status":"running","frames":[],
        "study_results":False,"latency":"not benchmarked","accuracy":"not evaluated",
        "cutlass_commit":CUTLASS_COMMIT,"implementation_sha256":source_identity(),
        "precision_scope":"One captured FFN linear1 projection, not the complete DSVT backbone",
        "recipe":"E2M1 operands, positive E4M3 block scales of 16, global scale fixed at 1, FP32 accumulation/BF16 GEMM output and FP32 bias.",
        "runtime_cost_boundary":"Callable includes FP32 boundary casts, contiguous packing, dynamic A/W quantization, native GEMM, output conversion and bias. No costs are hidden; this setup reports no latency."}
    try:
        manifest_path=Path("experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json")
        manifest=json.loads(manifest_path.read_text())
        ids=manifest["roles"]["calibration"][:3]
        required={p for frame in ids for p in frame_paths(frame)}
        files=[p for p in manifest["files"] if p["path"] in required]
        integrity=verify_files(Path("data/kitti"),files)
        if len(files)!=12 or integrity["status"]!="passed":raise ValueError("Calibration data integrity failed")
        torch.set_num_threads(1);torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        extension_cache=args.extension_cache or cache/"extension"
        extension=load_extension(extension_cache)
        wrapper=DSVTKitti(Path("data/kitti").resolve(),"fp32")
        name,layer=next((n,m) for n,m in wrapper.model.backbone_3d.named_modules()
                        if isinstance(m,torch.nn.Linear) and n.endswith("linear1"))
        record.update(manifest_sha256=sha256(manifest_path),checkpoint_sha256=sha256(wrapper.checkpoint),
            layer=name,input_integrity=integrity,gpu=torch.cuda.get_device_name(),
            capability=list(torch.cuda.get_device_capability()),weight_shape=list(layer.weight.shape),
            captured_weight_sha256=hashlib.sha256(layer.weight.detach().cpu().numpy().tobytes()).hexdigest())
        captured={}
        def capture(module,inputs,output):
            captured.update(input=inputs[0].detach().clone(),output=output.detach().clone())
        handle=layer.register_forward_hook(capture)
        with torch.inference_mode():
            for frame in ids:
                wrapper.run(wrapper.load_frame(frame))
                values=captured["input"]
                with torch.cuda.nvtx.range("bmq_native_fp4_projection"):
                    native,xq,wq=projection(extension,values,layer.weight,layer.bias,reference=True)
                reference=(xq@wq.T).bfloat16().float().reshape(native.shape)
                if layer.bias is not None:reference=reference+layer.bias.float()
                if not native.isfinite().all():raise ValueError("Nonfinite native projection")
                torch.testing.assert_close(native,reference,rtol=.02,atol=.004)
                record["frames"].append({"frame":frame,"input_shape":list(values.shape),
                    "rows":values.numel()//values.shape[-1],"status":"passed",
                    "native_vs_quantized_reference_max_abs":float((native-reference).abs().max()),
                    "native_vs_quantized_reference_relative_l2":float((native-reference).norm()/reference.norm()),
                    "quantized_vs_original_projection_relative_l2":float((native-captured["output"]).norm()/captured["output"].norm()),
                    "clipped_input_values":int((values.abs()>2688).sum()),
                    "clipped_weight_values":int((layer.weight.abs()>2688).sum())})
                if len(record["frames"])==1:
                    torch.save({"inputs":values,"weight":layer.weight.detach(),"bias":layer.bias.detach()},
                               cache/"real_projection.pt")
        handle.remove()
        binary=extension_cache/"bmq_nvfp4_sm120.so"
        sass=subprocess.check_output(["cuobjdump","--dump-sass",str(binary)],text=True)
        instructions=[line.strip() for line in sass.splitlines() if "OMMA" in line and "E2M1.E2M1" in line]
        if not instructions:raise ValueError("No native FP4 instructions in extension")
        (args.output/"native_instructions.txt").write_text("\n".join(instructions)+"\n")
        record.update(status="passed",extension_path=str(binary),extension_sha256=sha256(binary),native_instruction_count=len(instructions),
            native_instruction_example=instructions[0],
            numerical_acceptance="BF16-output comparison rtol=.02 / atol=.004 declared before the run; quantization drift vs original reported separately.",
            native_backbone_precision_verified=False,phase_b_ready=False,
            no_speedup_claim="Projection correctness/native arithmetic established only; no full-model substitution, AP or pipeline speedup established.",
            finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)})
        (args.output/"error.log").write_text(traceback.format_exc())
    (args.output/"precision.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2),flush=True)
    return 0 if record["status"]=="passed" else 2

if __name__=="__main__":
    raise SystemExit(main())
