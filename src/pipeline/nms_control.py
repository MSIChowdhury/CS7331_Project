"""Phase C NMS knobs: placement (OpenPCDet GPU NMS or a CPU equivalent) and score threshold.

CPU NMS reuses OpenPCDet's own CPU rotated-BEV IoU op and the same greedy rule as nms_gpu
(suppress when IoU > NMS_THRESH, highest score first), so only the placement changes.
"""
import torch
from pcdet.ops.iou3d_nms import iou3d_nms_utils

PLACEMENTS = {"gpu": "nms_gpu", "cpu": "nms_cpu"}


def nms_cpu(boxes, scores, thresh, pre_maxsize=None, **kwargs):
    """Drop-in for iou3d_nms_utils.nms_gpu; the device copy is part of the CPU placement's cost."""
    assert boxes.shape[1] == 7
    order = scores.sort(0, descending=True)[1]
    if pre_maxsize is not None:
        order = order[:pre_maxsize]
    host = boxes[order].detach().float().cpu().contiguous()
    alive = torch.ones(host.shape[0], dtype=torch.bool)
    keep = []
    for i in range(host.shape[0]):
        if not alive[i]:
            continue
        keep.append(i)
        rest = alive.nonzero().view(-1)
        rest = rest[rest > i]
        if len(rest):
            iou = iou3d_nms_utils.boxes_bev_iou_cpu(host[i:i + 1], host[rest])[0]
            alive[rest[iou > thresh]] = False
    return order[torch.tensor(keep, dtype=torch.long, device=order.device)].contiguous(), None


iou3d_nms_utils.nms_cpu = nms_cpu  # OpenPCDet looks NMS up by name: getattr(iou3d_nms_utils, NMS_TYPE)


def configure(model, placement, threshold):
    """Set the knobs OpenPCDet's post_processing reads on every call."""
    if placement not in PLACEMENTS:
        raise ValueError("Unknown NMS placement: " + str(placement))
    if not 0 < float(threshold) < 1:
        raise ValueError("Score threshold must be in (0, 1)")
    post = model.model_cfg.POST_PROCESSING
    post.SCORE_THRESH = float(threshold)
    post.NMS_CONFIG.NMS_TYPE = PLACEMENTS[placement]
