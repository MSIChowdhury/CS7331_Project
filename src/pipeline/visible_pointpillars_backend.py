"""PointPillars BF16/FP8 candidates with native floating GEMM deblocks."""
from pathlib import Path
import json
import torch
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS,DATASET_CONFIG_HASHES,OPENPCDET_COMMIT
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.nuscenes import PointPillarsNuScenes
from src.pipeline.pointpillars_gemm_backend import PointPillarsDenseGemm
from src.pipeline.native_float_deconv import NativeFloatDeconv
from src.pipeline.study_backends import verify_record


class VisibleFloatDeconv(NativeFloatDeconv):
    """Same packing geometry for the matched FP16, BF16 and FP8 family."""
    def __init__(self,original,precision,input_scale,name):
        super().__init__(original,"bf16" if precision=="fp16" else precision,input_scale,name=name)
        if precision=="fp16":
            self.precision="fp16"
            matrix=original.weight.detach().float().flatten(1)
            self.weight=torch.nn.functional.pad(matrix.half(),(0,self.padded_columns-matrix.shape[1],
                0,self.padded_in-matrix.shape[0]))
    def forward(self,value):
        if self.precision!="fp16": return super().forward(value)
        matrix,rows=self.matrices(value)
        with torch.cuda.nvtx.range("bmq_native_float_deconv_fp16:"+self.layer_name):
            output=torch.mm(matrix.half(),self.weight)
        return self.unpack(output,value.shape,rows)
    def quantized_reference(self,value):
        if self.precision!="fp16": return super().quantized_reference(value)
        matrix,rows=self.matrices(value)
        return self.unpack(matrix.half().float()@self.weight.float(),value.shape,rows)


class VisiblePointPillars(PointPillarsDenseGemm):
    def __init__(self,original,dataset,precision,blocks,downsample,scales):
        if precision not in ("fp16","bf16","fp8"): raise ValueError("FP16/BF16/FP8 candidate required")
        super().__init__(original,dataset,"fp16",blocks,downsample,scales)
        self.precision=precision
        for i,branch in enumerate(original.deblocks):
            if isinstance(branch[0],torch.nn.ConvTranspose2d):
                self.deblocks[str(i)][0]=VisibleFloatDeconv(branch[0],precision,scales[i],
                    "deblocks."+str(i)+".0")


def visible_pointpillars_from_setup(setup_path,precision):
    setup_path=Path(setup_path)
    record,_=verify_record(setup_path)
    if (record.get("kind")!="pointpillars_visible_float_candidate" or precision not in record["precisions"]
        or record["precisions"]!=["fp16","bf16","fp8"] or record["total_weighted_operator_count"]!=19
        or record["weighted_fallbacks"] or record["pipeline"]!="pointpillars"):
        raise ValueError("Passed complete native floating candidate required")
    for filename,digest in record["linked_evidence_sha256"].items():
        verify_record(filename,digest)
    manifest_path=Path(record["manifest_path"])
    if sha256(manifest_path)!=record["manifest_sha256"]: raise ValueError("Frozen manifest changed")
    manifest=json.loads(manifest_path.read_text());ids=record["calibration_ids"]
    heldout=set().union(*(set(manifest["roles"].get(r,[])) for r in ("full_validation","controller_validation","controller_test")))
    if (ids!=manifest["roles"]["calibration"] or len(ids)!=100 or len(set(ids))!=100
        or not set(ids)<=set(manifest["roles"]["controller_train"]) or set(ids)&heldout):
        raise ValueError("Exact frozen disjoint training calibration required")
    spec=next(s for s in CONFIGURATIONS if s["id"]=="pointpillars_"+record["dataset"])
    if (record["checkpoint_sha256"]!=spec["checkpoint_sha256"] or record["config_sha256"]!=spec["config_sha256"]
        or record["openpcdet_commit"]!=OPENPCDET_COMMIT
        or record["dataset_config_sha256"]!=DATASET_CONFIG_HASHES[spec["dataset_config"]]):
        raise ValueError("Pinned configuration differs")
    for path,digest in ((Path("weights")/spec["checkpoint"],spec["checkpoint_sha256"]),
        (Path("/opt/OpenPCDet/tools/cfgs")/spec["config"],spec["config_sha256"]),
        (Path("/opt/OpenPCDet/tools/cfgs/dataset_configs")/spec["dataset_config"],DATASET_CONFIG_HASHES[spec["dataset_config"]])):
        if sha256(path)!=digest: raise ValueError("Pinned checkpoint/config changed")
    wrapper=(PointPillarsPilot(Path("data/kitti").resolve(),(Path("weights")/spec["checkpoint"]).resolve())
        if record["dataset"]=="kitti" else PointPillarsNuScenes(manifest_path,"fp32"))
    for hook in getattr(wrapper,"validation_hooks",()): hook.remove()
    wrapper.validation_hooks=[]
    def engine_path(entry,count):
        tier=entry["engines"][precision]
        if tier["coverage"]["native_convolution_layers"]!=count or tier["coverage"]["fallback_layers"]:
            raise ValueError("Incomplete native weighted engine coverage")
        for kind in ("engine","inspector"):
            if sha256(Path(tier[kind+"_path"]))!=tier[kind+"_sha256"]: raise ValueError("Frozen engine/inspector changed")
        return Path(tier["engine_path"])
    if len(record["blocks"])!=3 or [r["block"] for r in record["blocks"]]!=[0,1,2]:
        raise ValueError("All three ordered blocks required")
    blocks=[engine_path(row,count) for row,count in zip(record["blocks"],(4,6,6))]
    downsample=engine_path(record["downsample"],1) if record["dataset"]=="nuscenes" else None
    original=wrapper.model.backbone_2d
    replacement=VisiblePointPillars(original,record["dataset"],precision,blocks,downsample,
        record["deconv_input_scales"][precision]).eval()
    wrapper.model.backbone_2d=replacement
    wrapper.model.module_list=[replacement if m is original else m for m in wrapper.model.module_list]
    wrapper.precision=precision
    wrapper.report={**getattr(wrapper,"report",{}),"backend":"TRT-level1-blocks/matched-float-GEMM-deblocks",
        "setup_sha256":sha256(setup_path),"normalization":record["normalization"],
        "production_diagnostic_hooks":False}
    return wrapper
