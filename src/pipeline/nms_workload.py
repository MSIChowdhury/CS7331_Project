"""Record score filtering/top-k workload outside the timed postprocessing path."""
import torch


def nms_workload(batch, config):
    if int(batch["batch_size"]) != 1 or batch.get("batch_index") is not None:
        raise ValueError("Workload audit supports the committed batch-one detector layout")
    multi = bool(config.NMS_CONFIG.MULTI_CLASSES_NMS)
    tensors = batch["batch_cls_preds"]
    if not isinstance(tensors, list):
        tensors = [tensors]
    if not multi and len(tensors) != 1:
        raise ValueError("Class-agnostic NMS cannot consume multiple independent score heads")
    threshold = config.SCORE_THRESH
    if threshold is not None and not isinstance(threshold, (int, float)):
        raise ValueError("Record a new score-filter policy before auditing non-scalar thresholds")
    limit = int(config.NMS_CONFIG.NMS_PRE_MAXSIZE)
    heads = []
    for tensor in tensors:
        scores = tensor[0] if tensor.ndim == 3 else tensor
        if scores.ndim != 2:
            raise ValueError("Unexpected detector score layout")
        if not batch["cls_preds_normalized"]:
            scores = torch.sigmoid(scores)
        values = scores if multi else scores.max(dim=-1, keepdim=True).values
        eligible = ((values >= threshold).sum(dim=0) if threshold is not None
                    else torch.full((values.shape[1],), values.shape[0], device=values.device))
        counts = [int(v) for v in eligible.tolist()]
        heads.append({"box_count": int(scores.shape[0]), "class_count": int(scores.shape[1]),
                      "eligible_per_nms_call": counts,
                      "topk_inputs_per_nms_call": [min(v, limit) for v in counts]})
    return {"mode": "multi_class" if multi else "class_agnostic",
            "score_threshold": threshold, "nms_pre_maxsize": limit,
            "decoded_box_count": int(batch["batch_box_preds"].shape[-2]),
            "heads": heads, "eligible_box_class_entries": sum(sum(h["eligible_per_nms_call"]) for h in heads),
            "topk_box_class_entries": sum(sum(h["topk_inputs_per_nms_call"]) for h in heads),
            "boundary": "Score-filter/top-k inputs, not unique boxes or executed suppression operations; outside timing"}
