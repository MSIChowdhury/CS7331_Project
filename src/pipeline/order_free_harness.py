"""Order-independent detection equivalence over the frozen stage harness (approved 2026-10-30).

stage_harness.py compares detections in output order. Near-tied scores can swap
the order of two detections between identical runs (DSVT frame 000095: scores
0.96484/0.96481, order-free box difference 0.35 mm). Here detections are paired
per label by minimum-cost assignment on box centres before the unchanged
tolerances are applied: label multiset and detection counts stay exact, the
equivalence tolerances and DSVT native stability ceilings (5 mm boxes, 0.002
scores) are identical. stage_harness.py and every earlier dispatcher stay
unchanged; this module wraps whatever harness they build.
"""
from contextlib import contextmanager
import torch
from scipy.optimize import linear_sum_assignment
from src.pipeline.lowered_kitti_backends import lowered_kitti_harness_from_spec
from src.pipeline.stage_harness import STAGES, StageHarness, validate_predictions

BOX_CEILING, SCORE_CEILING = .005, .002


def aligned(actual, expected):
    """Permute `actual` detections onto `expected`; labels and counts must match exactly."""
    if actual["pred_labels"].shape != expected["pred_labels"].shape:
        raise AssertionError("Detection count changed")
    order = torch.empty_like(expected["pred_labels"], dtype=torch.long)
    for label in torch.unique(expected["pred_labels"]):
        mine = (actual["pred_labels"] == label).nonzero().flatten()
        theirs = (expected["pred_labels"] == label).nonzero().flatten()
        if len(mine) != len(theirs):
            raise AssertionError("Per-label detection count changed")
        cost = torch.cdist(expected["pred_boxes"][theirs, :3].double(), actual["pred_boxes"][mine, :3].double())
        rows, columns = linear_sum_assignment(cost.cpu().numpy())
        order[theirs[torch.as_tensor(rows, device=theirs.device)]] = mine[torch.as_tensor(columns, device=mine.device)]
    if not torch.equal(actual["pred_labels"][order], expected["pred_labels"]):
        raise AssertionError("Detection labels changed")
    return {key: actual[key][order] for key in ("pred_labels", "pred_boxes", "pred_scores")}


class OrderFreeStageHarness(StageHarness):
    @classmethod
    def wrap(cls, harness):
        if type(harness) is not StageHarness:
            raise ValueError("Only the frozen stage harness is wrapped")
        wrapped = cls(harness.wrapper, harness.pipeline, harness.backend)
        wrapped.validation = harness.validation
        return wrapped

    @contextmanager
    def comparison_reference(self, raw):
        if self.pipeline != "dsvt":
            with super().comparison_reference(raw) as reference:
                yield reference
            return
        # Same procedure as the frozen harness; only the control comparison is order-free.
        native_range = {"pred_boxes": 0., "pred_scores": 0.}
        details = {"native_repeat_max_abs_change": native_range,
                   "equivalence_atol": {"pred_boxes": 1e-6, "pred_scores": 1e-6},
                   "equivalence_rtol": 1e-5, "label_and_detection_count": "exact",
                   "detection_pairing": "per-label minimum-cost assignment on box centres"}
        frozen = {}
        def capture(module, inputs, output):
            frozen.update(points=inputs[0]["points"].clone(), batch_size=int(inputs[0]["batch_size"]),
                          voxel_features=output["voxel_features"].clone(),
                          voxel_coords=output["voxel_coords"].clone())
        initial = self.model.vfe.register_forward_hook(capture)
        try:
            native = self.wrapper.run(raw)
        finally:
            initial.remove()
        for control in [self.wrapper.run(raw) for _ in range(10)]:
            if len(control) != len(native):
                raise AssertionError("Native prediction batch size is unstable")
            for left, right in zip(control, native):
                left = aligned(left, right)
                for key in native_range:
                    if left[key].numel():
                        native_range[key] = max(native_range[key], float((left[key]-right[key]).abs().max()))
        if native_range["pred_boxes"] > BOX_CEILING or native_range["pred_scores"] > SCORE_CEILING:
            raise AssertionError("Native DSVT repeat jitter exceeds the setup stability ceiling")
        details.update(
            method="Untouched native repeat controls obey fixed stability ceilings after order-free pairing; "
                   "strict ablation equivalence uses identical recorded FP32 encoder features. Prepared points "
                   "and voxel coordinates must match exactly. Override is diagnostic-only.",
            native_repeat_controls=10, encoder_override_removed=False, max_encoder_feature_abs_change=0.)
        def same_encoder(module, inputs, output):
            torch.testing.assert_close(inputs[0]["points"], frozen["points"], rtol=0, atol=0)
            if int(inputs[0]["batch_size"]) != frozen["batch_size"]:
                raise AssertionError("Native/staged batch size changed")
            torch.testing.assert_close(output["voxel_coords"], frozen["voxel_coords"], rtol=0, atol=0)
            if output["voxel_features"].shape != frozen["voxel_features"].shape:
                raise AssertionError("Encoder feature shape changed")
            details["max_encoder_feature_abs_change"] = max(details["max_encoder_feature_abs_change"],
                float((output["voxel_features"]-frozen["voxel_features"]).abs().max()))
            output["voxel_features"] = frozen["voxel_features"].clone()
            return output
        handle = self.model.vfe.register_forward_hook(same_encoder)
        try:
            yield self.wrapper.run(raw), details
        finally:
            handle.remove()
            details["encoder_override_removed"] = True

    def check_frame(self, raw):
        with self.comparison_reference(raw) as (native, details):
            details.setdefault("detection_pairing", "per-label minimum-cost assignment on box centres")
            def equivalent(actual, expected):
                if len(actual) != len(expected):
                    raise AssertionError("Ablation changed prediction batch size")
                for left, right in zip(actual, expected):
                    left = aligned(left, right)
                    for key in ("pred_boxes", "pred_scores"):
                        torch.testing.assert_close(left[key], right[key],
                            rtol=details["equivalence_rtol"], atol=details["equivalence_atol"][key])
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
            self.validation = details
            return cache, head_batch, len(actual[0]["pred_scores"])


def study_harness_from_spec(spec, precision, root, evidence):
    """Top-level active dispatcher: earlier dispatch chain, order-free equivalence checks."""
    return OrderFreeStageHarness.wrap(lowered_kitti_harness_from_spec(spec, precision, root, evidence))
