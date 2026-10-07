"""Check native floating deconvolution prerequisites on frozen real training tensors."""
import argparse,json,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from src.data.kitti_manifest import sha256
from src.pipeline.native_float_deconv import NativeFloatDeconv
from src.pipeline.native_fp4 import load_extension,source_identity
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.configurations import CONFIGURATIONS,DATASET_CONFIG_HASHES
from src.pipeline.study_backends import verify_record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--extension-cache",type=Path,default=Path("experiments/phase_a_setup/2026-10-04-native-nvfp4/cache/extension"))
    p.add_argument("--capture",action="store_true")
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    start=time.monotonic()
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"running",
        "kind":"native_float_deconvolution_prerequisite","checks":[],"study_results":False,"phase_b_ready":False,
        "latency":"not benchmarked","accuracy":"not evaluated","precisions":["bf16","fp8","fp4"],
        "implementation_sha256":{**source_identity(),**{str(p):sha256(p) for p in
            (Path(__file__),Path("src/pipeline/native_float_deconv.py"),Path("src/pipeline/nonoverlap_deconv.py"))}},
        "scope":"Five original PointPillars transposed convolutions on frozen real training boundary tensors; no whole-backbone precision claim",
        "producer":"Previously frozen native INT8 convolution-block outputs, not a completed BF16/FP8/FP4 pipeline",
        "calibration_policy":"FP8 per-tensor absmax/448 from all 100 frozen training boundary tensors; weights absmax/448, no held-out feedback",
        "fp4_policy":"Pinned CUTLASS NVFP4 E2M1/E4M3 block-16 dynamic packing, global scale 1",
        "warmup_calls":10 if args.capture else 0}
    def save(): (args.output/"precision.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    def bounded():
        if time.monotonic()-start>3.8*3600: raise TimeoutError("Stopped before four hours")
    save()
    try:
        torch.set_num_threads(1);torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        extension=load_extension(args.extension_cache)
        tasks=[]
        for dataset in ("kitti","nuscenes"):
            setup_path=Path("experiments/phase_a_setup/2026-10-05-pp-"+dataset+"-gemm-int8/setup.json")
            setup,_=verify_record(setup_path)
            manifest_path=Path(setup["manifest_path"])
            manifest=json.loads(manifest_path.read_text())
            if sha256(manifest_path)!=setup["manifest_sha256"]: raise ValueError("Frozen manifest changed")
            ids=setup["calibration_ids"]
            heldout=set().union(*(set(manifest["roles"].get(r,[])) for r in ("full_validation","controller_validation","controller_test")))
            if len(ids)!=100 or len(set(ids))!=100 or ids!=manifest["roles"]["calibration"] or not set(ids)<=set(manifest["roles"]["controller_train"]) or set(ids)&heldout:
                raise ValueError("Exact frozen disjoint training calibration identities required")
            spec=next(s for s in CONFIGURATIONS if s["id"]=="pointpillars_"+dataset)
            for path,digest in ((Path("weights")/spec["checkpoint"],spec["checkpoint_sha256"]),
                (Path("/opt/OpenPCDet/tools/cfgs")/spec["config"],spec["config_sha256"]),
                (Path("/opt/OpenPCDet/tools/cfgs/dataset_configs")/spec["dataset_config"],DATASET_CONFIG_HASHES[spec["dataset_config"]])):
                if sha256(path)!=digest: raise ValueError("Pinned checkpoint/config changed")
            wrapper=(PointPillarsPilot(Path("data/kitti").resolve(),(Path("weights")/spec["checkpoint"]).resolve())
                     if dataset=="kitti" else PointPillarsNuScenes(Path(setup["manifest_path"]),"fp32"))
            for branch in (range(3) if dataset=="kitti" else (1,2)):
                hashes=setup["blocks"][branch]["int8_training_output_sha256"]
                if len(hashes)!=100: raise ValueError("Exact frozen 100-frame boundary set required")
                maximum=0.
                for filename,digest in hashes.items():
                    bounded();path=Path(filename)
                    if sha256(path)!=digest: raise ValueError("Frozen boundary tensor changed")
                    values=np.load(path,allow_pickle=False)
                    if not np.isfinite(values).all(): raise ValueError("Nonfinite calibration boundary")
                    maximum=max(maximum,float(np.abs(values).max()))
                paths=list(hashes)[:3]
                value0=torch.from_numpy(np.load(paths[0],allow_pickle=False)).cuda()
                for precision in record["precisions"]:
                    adapter=NativeFloatDeconv(wrapper.model.backbone_2d.deblocks[branch][0],
                        precision,max(maximum/448,1e-8),extension,
                        dataset+"/deblocks."+str(branch)+".0")
                    checks=[]
                    with torch.inference_mode():
                        for path in paths:
                            bounded();value=torch.from_numpy(np.load(path,allow_pickle=False)).cuda()
                            actual=adapter(value);expected=adapter.quantized_reference(value)
                            if actual.shape!=expected.shape or not actual.isfinite().all(): raise ValueError("Invalid native result")
                            relative=float((actual-expected).norm()/expected.norm())
                            if relative>0.005: raise ValueError("Native restored-operand relative error exceeded 0.005: "+str(relative))
                            # Independent original ConvTranspose2d geometry catches shared unpack errors.
                            if precision=="bf16":
                                original=wrapper.model.backbone_2d.deblocks[branch][0]
                                geometry=torch.nn.functional.conv_transpose2d(value.bfloat16().float(),
                                    original.weight.detach().bfloat16().float(),
                                    original.bias.detach().float() if original.bias is not None else None,
                                    stride=original.stride)
                                torch.testing.assert_close(expected,geometry,rtol=2e-4,atol=2e-4)
                            checks.append({"input_path":path,"input_sha256":hashes[path],"shape":list(value.shape),
                                "output_shape":list(actual.shape),"finite":True,"relative_l2_vs_restored_operand_fp32":relative})
                    record["checks"].append({"pipeline":"pointpillars","dataset":dataset,"precision":precision,
                        "logical_operator":"backbone_2d.deblocks."+str(branch)+".0","setup_path":str(setup_path),
                        "setup_sha256":sha256(setup_path),"calibration_ids":setup["calibration_ids"],
                        "calibration_tensor_sha256":hashes,"fp8_input_scale":maximum/448 if precision=="fp8" else None,
                        "checks":checks,"weighted_fallbacks":[],"status":"passed"})
                    tasks.append((adapter,value0))
                    print(dataset,branch,precision,"relative errors",[round(c["relative_l2_vs_restored_operand_fp32"],7) for c in checks],flush=True)
            del wrapper
        if args.capture:
            with torch.inference_mode():
                for adapter,value in tasks:
                    for _ in range(10): adapter(value)
                torch.cuda.synchronize();torch.cuda.profiler.start()
                try:
                    for adapter,value in tasks: adapter(value)
                    torch.cuda.synchronize()
                finally: torch.cuda.profiler.stop()
        record.update(status="passed",elapsed_seconds=time.monotonic()-start,
            gpu=torch.cuda.get_device_name(),compute_capability=list(torch.cuda.get_device_capability()),
            operator_precision_pairs=len(tasks),numerical_frame_pairs=sum(len(r["checks"]) for r in record["checks"]))
    except Exception as exc:
        record.update(status="blocked",error={"type":type(exc).__name__,"message":str(exc)})
        (args.output/"error.log").write_text(traceback.format_exc())
    save()
    print(json.dumps({k:record.get(k) for k in ("status","operator_precision_pairs","numerical_frame_pairs","error")}),flush=True)
    return 0 if record["status"]=="passed" else 2


if __name__=="__main__":
    raise SystemExit(main())
