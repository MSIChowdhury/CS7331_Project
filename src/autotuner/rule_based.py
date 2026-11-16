"""Rule-based autotuner (METHODOLOGY.md, "Rule-Based Pipeline Autotuner").

Precision is exogenous: it is an input, never chosen here. Each decision applies at most one of the
five shared actions (placement first, then threshold), using only the previous completed frame's
bottleneck and NMS share.
"""
ACTIONS = (("nms", "cpu"), ("nms", "gpu"), ("threshold", 0.3), ("threshold", 0.5), ("threshold", 0.7))
FIXED = {"nms": "cpu", "threshold": 0.5}             # no-autotuner floor
OPENPCDET_DEFAULT = {"nms": "gpu", "threshold": 0.1}  # external baseline; 0.1 is outside the action set
NMS_SHARE_CUTOFF_PCT = 35.0
# Faster NMS placement measured in calibration profiling (experiments/phase_c/2026-11-15-calibration/: CPU beats GPU
# by 0.8-1.7% of the frame at every tier, INT8 tie). Sameer chose this correction on 2026-11-16 ("Option 2"): the
# rule moves NMS to the calibrated faster placement instead of always to GPU. Uncalibrated configs have no entry.
CALIBRATED_FASTER_NMS = {"pointpillars_kitti": "cpu"}


def apply(config, action):
    knob, value = action
    return {**config, knob: value}


def target(precision, bottleneck, nms_share_pct, faster_nms, cutoff=NMS_SHARE_CUTOFF_PCT):
    if faster_nms not in ("cpu", "gpu"):
        raise ValueError("faster_nms must come from calibration (CALIBRATED_FASTER_NMS)")
    config = dict(FIXED)
    if precision == "fp4" and bottleneck == "head_nms":
        config["nms"] = faster_nms
    if precision == "fp4" and nms_share_pct > cutoff:
        config["threshold"] = 0.7
    return config


def decide(config, precision, bottleneck, nms_share_pct, faster_nms, eligible=lambda config: True,
           cutoff=NMS_SHARE_CUTOFF_PCT):
    """Return the one action to apply before this frame, or None to hold."""
    goal = target(precision, bottleneck, nms_share_pct, faster_nms, cutoff)
    for knob in ("nms", "threshold"):
        action = (knob, goal[knob])
        # Same calibrated safety filter as the learner; skip an ineligible move, hold if none is left.
        if config[knob] != goal[knob] and eligible(apply(config, action)):
            return action
    return None
