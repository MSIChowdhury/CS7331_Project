"""Batch-one stage isolation for the pinned OpenPCDet KITTI pipelines."""
from pathlib import Path
import numpy as np
import torch
from src.pipeline.pointpillars import PointPillarsPilot
from src.pipeline.dsvt import DSVTKitti
from src.pipeline.second import SecondKitti
from src.pipeline.tensorrt_backbone import TensorRTBackbone

STAGES = ("preprocess", "encode", "backbone", "head_nms")
CONDITIONS = (("full", "full"), ("isolated", "nms")) + tuple(("ablation", s) for s in STAGES)


def validate_predictions(predictions, classes, box_dimensions=7):
    for result in predictions:
        n = len(result["pred_scores"])
        if result["pred_boxes"].shape != (n, box_dimensions) or result["pred_labels"].shape != (n,):
            raise ValueError("Prediction shape mismatch")
        if any(not bool(torch.isfinite(result[key]).all()) for key in ("pred_boxes", "pred_scores")):
            raise ValueError("Nonfinite predictions")
        if not bool(((result["pred_labels"] >= 1) & (result["pred_labels"] <= classes)).all()):
            raise ValueError("Invalid prediction classes")


class StageHarness:
    def __init__(self, wrapper, pipeline, backend):
        self.wrapper, self.pipeline, self.backend = wrapper, pipeline, backend
        self.model = wrapper.model
        self.dataset = "nuscenes" if hasattr(wrapper, "manifest_path") else "kitti"
        self.validation = {}

    @classmethod
    def from_spec(cls, spec, precision, root, evidence):
        if spec["dataset"] == "nuscenes":
            from src.pipeline.nuscenes import PointPillarsNuScenes
            if not evidence.get("data_manifest"):
                raise ValueError("nuScenes requires its verified complete ten-sweep manifest")
            wrapper=PointPillarsNuScenes(evidence["data_manifest"], "fp32" if evidence.get("engine") else precision)
            if evidence.get("engine"):
                if evidence["engine"].get("status")!="passed":
                    raise ValueError("nuScenes engine is not verified")
                wrapper.engine=TensorRTBackbone(Path(evidence["engine"]["path"]))
            return cls(wrapper, "pointpillars", "tensorrt" if wrapper.engine else "pytorch")
        if spec["pipeline"] == "pointpillars":
            wrapper = PointPillarsPilot(Path(root), Path("weights") / spec["checkpoint"])
            engine = evidence.get("engine", {})
            if engine.get("status") != "passed":
                raise ValueError("PointPillars requires a verified TensorRT engine")
            wrapper.engine = TensorRTBackbone(Path(engine["path"]))
            backend = "tensorrt"
        else:
            wrapper = {"second": SecondKitti, "dsvt": DSVTKitti}[spec["pipeline"]](root, precision)
            backend = "pytorch/spconv" if spec["pipeline"] == "second" else "pytorch"
        return cls(wrapper, spec["pipeline"], backend)

    def load_frame(self, frame):
        raw = self.wrapper.load_frame(frame)
        if self.dataset == "kitti":
            from pcdet.datasets.kitti.kitti_dataset import KittiDataset
            raw["fov_filter"] = KittiDataset.get_fov_flag
        return raw

    def preprocess(self, raw):
        batch = self.wrapper.pillarize(raw) if self.dataset == "nuscenes" else PointPillarsPilot.pillarize(self.wrapper, raw)
        if any(key.startswith("gt_") for key in batch):
            raise ValueError("Ground truth entered inference")
        return batch

    def encode(self, batch):
        batch = self.model.vfe(batch)
        if self.pipeline == "pointpillars":
            batch = self.model.map_to_bev_module(batch)
        return batch

    def backbone(self, batch):
        if self.pipeline == "pointpillars":
            return self.wrapper.backbone(batch)
        batch = self.model.backbone_3d(batch)
        batch = self.model.map_to_bev_module(batch)
        return self.model.backbone_2d(batch)

    def head_nms(self, batch):
        return self.model.post_processing(self.model.dense_head(batch))[0]

    def run(self, raw, skip=None, cached=None):
        if skip is not None and skip not in STAGES:
            raise ValueError("Unknown ablation stage")
        value = raw
        for stage in STAGES:
            value = cached[stage] if skip == stage else getattr(self, stage)(dict(value))
            value = dict(value) if isinstance(value, dict) else value
        return value

    def cache_stages(self, raw):
        value, outputs = raw, {}
        for stage in STAGES:
            value = getattr(self, stage)(dict(value))
            outputs[stage] = dict(value) if isinstance(value, dict) else value
        torch.cuda.synchronize()
        return outputs

    def check_frame(self, raw):
        def native_forward():
            if self.pipeline == "pointpillars":
                return self.wrapper.run(raw)
            return self.model(self.preprocess(raw))[0]
        native = native_forward()
        atol = {"pred_boxes": 1e-6, "pred_scores": 1e-6}
        rtol = 1e-5
        native_range = {"pred_boxes": 0., "pred_scores": 0.}
        if self.pipeline == "dsvt":
            # Dynamic scatter atomics introduce repeated-forward FP32 encoder
            # jitter, amplified by the FP16 transformer. Establish an envelope
            # using untouched native inference before checking any ablation.
            controls = [native_forward() for _ in range(4)]
            for control in controls:
                if len(control) != len(native):
                    raise AssertionError("Native prediction batch size is unstable")
                for left, right in zip(control, native):
                    torch.testing.assert_close(left["pred_labels"], right["pred_labels"], rtol=0, atol=0)
                    for key in native_range:
                        if left[key].shape != right[key].shape:
                            raise AssertionError("Native detection membership is unstable")
                        if left[key].numel():
                            native_range[key] = max(native_range[key], float((left[key]-right[key]).abs().max()))
            if native_range["pred_boxes"] > .005 or native_range["pred_scores"] > .002:
                raise AssertionError("Native DSVT repeat jitter exceeds the setup stability ceiling")
            atol = {key: 2 * value + 1e-6 for key, value in native_range.items()}
            rtol = 0.
        def equivalent(actual, expected):
            if len(actual) != len(expected):
                raise AssertionError("Ablation changed prediction batch size")
            for left, right in zip(actual, expected):
                torch.testing.assert_close(left["pred_labels"], right["pred_labels"], rtol=0, atol=0)
                for key in ("pred_boxes", "pred_scores"):
                    torch.testing.assert_close(left[key], right[key], rtol=rtol, atol=atol[key])
        actual = self.run(raw)
        validate_predictions(actual, len(self.wrapper.config.CLASS_NAMES),
                             box_dimensions=9 if self.dataset == "nuscenes" else 7)
        equivalent(actual, native)
        cache = self.cache_stages(raw)
        equivalent(cache["head_nms"], native)
        for stage in STAGES:
            equivalent(self.run(raw, stage, cache), native)
        head_batch = self.model.dense_head(dict(cache["backbone"]))
        equivalent(self.model.post_processing(dict(head_batch))[0], cache["head_nms"])
        self.validation = {"native_repeat_max_abs_change": native_range,
                           "equivalence_atol": atol, "equivalence_rtol": rtol,
                           "label_and_detection_count": "exact",
                           "method": "Untouched native repeat controls precede all ablation checks; signed jitter recorded"}
        return cache, head_batch, len(actual[0]["pred_scores"])

    def remove_diagnostics(self):
        # Finite reductions cause host/device synchronization and must not bias timing.
        for handle in getattr(self.wrapper, "validation_hooks", ()):
            handle.remove()
        self.wrapper.validation_hooks = []
        if self.model.training:
            raise ValueError("Training model cannot enter the measurement harness")

    def condition(self, raw, kind, stage, cached, head_batch):
        if (kind, stage) not in CONDITIONS:
            raise ValueError("Unknown measurement condition")
        if kind == "isolated":
            return lambda: self.model.post_processing(dict(head_batch))[0]
        return lambda: self.run(raw, stage if kind == "ablation" else None, cached)
