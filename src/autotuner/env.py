"""Trace-driven controller environment (METHODOLOGY.md, "Tabular Q-Learning Autotuner").

Every (frame, setting) full-frame latency is measured beforehand (scripts/calibrate_controller.py on a frozen role), so
all policies and the hindsight reference replay the same measured workload. Precision is fixed per episode.
State: precision one-hot; previous completed frame's total latency and post-processing share; current frame's point
count (known before post-processing); current configuration one-hot. Per-frame stage ablation is not measured in the
traces, so the post-processing share stands in for the dominant-stage feature (the "bottleneck" feature group).
"""
import csv
import json
from pathlib import Path
import statistics
import numpy as np

TIERS = ("fp16", "bf16", "fp8", "int8", "fp4")
SETTINGS = tuple((p, t) for p in ("cpu", "gpu") for t in (0.3, 0.5, 0.7))  # the six joint settings
ACTIONS = (("nms", "cpu"), ("nms", "gpu"), ("threshold", 0.3), ("threshold", 0.5), ("threshold", 0.7))
FIXED = ("cpu", 0.5)
DEADLINE_MS = 100.0


def set_reference(setting):
    """Rebind the reference operating point (fixed policy, fallback target, episode start, quality baseline) in every
    module that imported it. Default cpu@0.5 everywhere; only the labelled target-calibrated condition (STATUS
    2026-11-21 R3/R4) changes it, and Quality objects must be built after the call. Returns the previous setting."""
    import sys
    global FIXED
    previous, FIXED = FIXED, (setting[0], float(setting[1]))
    for name in ("src.autotuner.reference", "src.autotuner.learners", "scripts.run_controllers", "scripts.run_transfer"):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "FIXED"):
            module.FIXED = FIXED
    rule = sys.modules.get("src.autotuner.rule_based")
    if rule is not None:
        rule.FIXED = {"nms": FIXED[0], "threshold": FIXED[1]}
    return previous


def label(setting):
    return f"{setting[0]}@{setting[1]}"


def apply(setting, action):
    knob, value = action
    return (value, setting[1]) if knob == "nms" else (setting[0], value)


def fallback_action(setting):
    """Validated fixed fallback: one knob toward FIXED, placement first; at FIXED, hold."""
    if setting[0] != FIXED[0]:
        return ("nms", FIXED[0])
    if setting[1] != FIXED[1]:
        return ("threshold", FIXED[1])
    return ("nms", setting[0])


class Traces:
    """Measured per-frame latencies for one configuration: lat[(tier, frame, label)] and post[(tier, frame, label)] in ms."""

    def __init__(self, run_dirs):
        self.lat, self.post, self.points, self.frames = {}, {}, {}, {}
        for run_dir in run_dirs:
            run_dir = Path(run_dir)
            for row in csv.DictReader((run_dir / "results.csv").open()):
                key = (row["backbone_precision"], row["frame_id"], row["setting"])
                target = self.lat if row["measurement"] == "full" else self.post
                target[key] = float(row["latency_median_ms"])
                if row.get("points"):
                    self.points[row["frame_id"]] = float(row["points"])
                self.frames.setdefault(row["backbone_precision"], [])
                if row["frame_id"] not in self.frames[row["backbone_precision"]]:
                    self.frames[row["backbone_precision"]].append(row["frame_id"])

    def latency(self, tier, frame, setting):
        return self.lat[(tier, frame, label(setting))]

    def share(self, tier, frame, setting):
        return self.post[(tier, frame, label(setting))] / self.latency(tier, frame, setting)


class Quality:
    """Frozen quality/safety lookup from calibration (training split): drop and predicted latency per (tier, setting)."""

    def __init__(self, calibration_dirs):
        self.drop, self.predicted = {}, {}
        for run_dir in calibration_dirs:
            record = json.loads((Path(run_dir) / "run.json").read_text())
            tier, accuracy = record["backbone_precision"], record["accuracy"]
            base = accuracy[label(FIXED)]["map_moderate"]
            full = {}
            for row in csv.DictReader((Path(run_dir) / "results.csv").open()):
                if row["measurement"] == "full":
                    full.setdefault(row["setting"], []).append(float(row["latency_median_ms"]))
            for setting in SETTINGS:
                self.drop[(tier, setting)] = max(0.0, base - accuracy[label(setting)]["map_moderate"])
                self.predicted[(tier, setting)] = statistics.median(full[label(setting)])

    def eligible(self, tier, setting):
        return self.drop[(tier, setting)] < 1.0 and self.predicted[(tier, setting)] <= DEADLINE_MS


def reward(latency_ms, drop_pp):
    r = -latency_ms
    if drop_pp >= 1.0:
        r -= 50 * drop_pp
    if latency_ms > DEADLINE_MS:
        r -= 100
    return r


class Features:
    """State vector with training-only standardization, frozen afterwards."""
    CONTINUOUS = ("prev_total_ms", "prev_share", "points")

    def __init__(self, traces, tiers, frames, quality, drop_bottleneck=False):
        values = {name: [] for name in self.CONTINUOUS}
        for tier in tiers:
            for frame in frames:
                for setting in SETTINGS:
                    values["prev_total_ms"].append(traces.latency(tier, frame, setting))
                    values["prev_share"].append(traces.share(tier, frame, setting))
                values["points"].append(traces.points.get(frame, 0.0))
        self.mean = {k: float(np.mean(v)) for k, v in values.items()}
        self.std = {k: float(np.std(v)) or 1.0 for k, v in values.items()}
        self.quality = quality
        self.drop_bottleneck = drop_bottleneck  # ablation: remove stage-timing/bottleneck features

    def initial(self, tier, setting):
        """Documented first-frame initialization: calibration median latency, share unknown -> training mean."""
        return {"prev_total_ms": self.quality.predicted[(tier, setting)], "prev_share": self.mean["prev_share"]}

    def vector(self, tier, setting, previous, points):
        z = lambda k, v: (v - self.mean[k]) / self.std[k]
        cont = [z("points", points)]
        if not self.drop_bottleneck:
            cont = [z("prev_total_ms", previous["prev_total_ms"]), z("prev_share", previous["prev_share"])] + cont
        onehot = [float(tier == t) for t in TIERS] + [float(setting[0] == p) for p in ("cpu", "gpu")]
        onehot += [float(setting[1] == t) for t in (0.3, 0.5, 0.7)]
        return np.array(onehot + cont)


def run_episode(traces, quality, features, tier, frames, policy, switch_ms=0.0, learn=True, observe=None):
    """Replay one ordered episode. policy(state, setting, eligible_actions) -> action or None (None = fallback).
    Returns per-frame records; learn=True calls policy.update with the TD transition."""
    setting = FIXED
    previous = features.initial(tier, setting)
    records = []
    eligible = lambda s: [a for a in ACTIONS if quality.eligible(tier, apply(s, a))]
    state = features.vector(tier, setting, previous, traces.points.get(frames[0], 0.0))
    for t, frame in enumerate(frames):
        choices = eligible(setting)
        action, overhead_ms, fell_back = policy.act(state, choices)
        if action is None:
            action, fell_back = fallback_action(setting), True
        nxt = apply(setting, action)
        latency = traces.latency(tier, frame, nxt) + (switch_ms if nxt != setting else 0.0)
        drop = quality.drop[(tier, nxt)]
        r = reward(latency, drop)
        terminal = t == len(frames) - 1
        previous = {"prev_total_ms": latency, "prev_share": traces.share(tier, frame, nxt)}
        next_state = None if terminal else features.vector(tier, nxt, previous, traces.points.get(frames[t + 1], 0.0))
        update_ms = 0.0
        if learn:
            update_ms = policy.update(state, action, r, next_state, terminal, [] if terminal else eligible(nxt))
        records.append({"frame": frame, "setting": label(nxt), "latency_ms": latency, "reward": r,
                        "decision_ms": overhead_ms, "update_ms": update_ms, "fallback": fell_back,
                        "deadline_miss": latency > DEADLINE_MS, "lookup_violation": drop >= 1.0})
        if observe:
            observe(policy)
        setting, state = nxt, next_state
    return records
