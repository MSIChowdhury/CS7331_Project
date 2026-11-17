"""Trace environment, Q-learners and the hindsight reference on a synthetic workload with a known answer."""
import csv
import json
import numpy as np
from src.autotuner.env import ACTIONS, FIXED, SETTINGS, Features, Quality, Traces, apply, fallback_action, label, run_episode
from src.autotuner.learners import FastKernelQ, Fixed, KernelQ, TableQ
from src.autotuner.reference import discounted, hindsight

FAST = ("gpu", 0.5)  # 1 ms faster than every other setting; 0.7 loses accuracy, so it is ineligible


def _write(directory, frames, maps):
    directory.mkdir()
    with (directory / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["frame_id", "backbone_precision", "setting", "measurement", "latency_median_ms", "points"])
        writer.writeheader()
        for i, frame in enumerate(frames):
            for setting in SETTINGS:
                full = 10.0 + 0.1 * (i % 3) - (1.0 if setting == FAST else 0.0)
                for kind, value in (("full", full), ("postprocess", 0.5)):
                    writer.writerow({"frame_id": frame, "backbone_precision": "fp4", "setting": label(setting),
                                     "measurement": kind, "latency_median_ms": value, "points": 1000 + 10 * i})
    accuracy = {label(s): {"map_moderate": maps[s[1]]} for s in SETTINGS}
    (directory / "run.json").write_text(json.dumps({"backbone_precision": "fp4", "accuracy": accuracy}))


def _env(tmp_path, n=30):
    frames = [f"{i:06d}" for i in range(n)]
    _write(tmp_path / "run", frames, {0.3: 66.0, 0.5: 62.0, 0.7: 46.0})
    traces, quality = Traces([tmp_path / "run"]), Quality([tmp_path / "run"])
    return traces, quality, Features(traces, ["fp4"], frames, quality), frames


def test_actions_change_one_knob_and_fallback_walks_to_fixed():
    assert apply(("cpu", 0.5), ("nms", "gpu")) == ("gpu", 0.5)
    assert apply(("gpu", 0.5), ("threshold", 0.3)) == ("gpu", 0.3)
    assert fallback_action(("gpu", 0.7)) == ("nms", "cpu")
    assert fallback_action(("cpu", 0.7)) == ("threshold", 0.5)
    assert apply(FIXED, fallback_action(FIXED)) == FIXED


def test_quality_lookup_marks_lossy_threshold_ineligible(tmp_path):
    _, quality, _, _ = _env(tmp_path)
    assert quality.drop[("fp4", ("cpu", 0.3))] == 0.0  # higher mAP is not a drop
    assert not quality.eligible("fp4", ("gpu", 0.7)) and quality.eligible("fp4", FAST)


def test_hindsight_moves_once_to_the_fast_setting(tmp_path):
    traces, quality, _, frames = _env(tmp_path)
    value, sequence = hindsight(traces, quality, "fp4", frames, gamma=0.9)
    assert sequence == [FAST] * len(frames)
    expected = discounted([-traces.latency("fp4", f, FAST) for f in frames], 0.9)
    assert abs(value - expected) < 1e-9


def test_fixed_policy_holds_the_floor(tmp_path):
    traces, quality, features, frames = _env(tmp_path)
    records = run_episode(traces, quality, features, "fp4", frames, Fixed())
    assert {r["setting"] for r in records} == {label(FIXED)}


def test_td_defers_unsupported_next_state_and_uses_r_when_terminal():
    q = TableQ(edges=[np.array([0.0])] * 3, gamma=0.9)
    s = np.zeros(13)
    q.update(s, ACTIONS[0], -5.0, s, False, [ACTIONS[0]])
    assert q.value(s, ACTIONS[0]) is None and len(q.deferred) == 1  # no invented zero future value
    q.update(s, ACTIONS[0], -5.0, None, True, [])
    assert np.isclose(q.value(s, ACTIONS[0]), -50.0 + 0.1 * (-5.0 + 50.0))  # prior r/(1-gamma), one TD step
    assert q.repair() == 0 and q.value(s, ACTIONS[0]) < -5.0  # deferred target now bootstraps


def test_kernel_value_is_weighted_mean_within_radius_and_ring_overwrites():
    k = KernelQ(dim=2, sigma=1.0, k=10, radius=1.5, cap=3, rebuild=2)
    a = ACTIONS[0]
    assert k.value(np.zeros(2), a) is None
    k.store(np.array([0.0, 0.0]), a, -10.0)
    k.store(np.array([1.0, 0.0]), a, -20.0)
    w = np.exp(-0.5)
    assert np.isclose(k.value(np.zeros(2), a), (-10 - 20 * w) / (1 + w))
    assert k.value(np.array([5.0, 5.0]), a) is None  # nothing within radius: unsupported, not zero
    for x in (10.0, 11.0, 12.0):  # cap 3: the two originals are overwritten
        k.store(np.array([x, 0.0]), a, 0.0)
    assert k.value(np.zeros(2), a) is None


def test_both_learners_learn_the_fast_setting(tmp_path):
    traces, quality, features, frames = _env(tmp_path)
    edges = [np.array([0.0])] * 3
    for learner in (KernelQ(dim=13, sigma=0.5, k=10, radius=1.0, epsilon=0.3, seed=0),
                    TableQ(edges=edges, epsilon=0.3, seed=0)):
        learner.offline = True
        for _ in range(30):
            run_episode(traces, quality, features, "fp4", frames, learner)
            learner.repair()
        learner.offline, learner.epsilon = False, 0.0
        records = run_episode(traces, quality, features, "fp4", frames, learner, learn=False)
        share = np.mean([r["setting"] == label(FAST) for r in records])
        assert share > 0.9, (type(learner).__name__, share)
        assert not any(r["lookup_violation"] for r in records)


def test_online_learner_falls_back_when_unsupported(tmp_path):
    traces, quality, features, frames = _env(tmp_path, n=5)
    learner = KernelQ(dim=13, epsilon=0.0)
    records = run_episode(traces, quality, features, "fp4", frames, learner, learn=False)
    assert all(r["fallback"] and r["setting"] == label(FIXED) for r in records)


def test_fast_kernel_learner_matches_kernel_learner(tmp_path):
    traces, quality, features, frames = _env(tmp_path)
    runs = []
    for cls in (KernelQ, FastKernelQ):
        learner = cls(dim=13, sigma=0.5, k=10, radius=1.0, cap=200, rebuild=7, epsilon=0.3, seed=3)
        learner.offline = True
        trace = []
        for _ in range(15):  # cap 200 forces FIFO overwrites; rebuild 7 exercises tree + recent candidates
            trace += [(r["setting"], r["reward"]) for r in run_episode(traces, quality, features, "fp4", frames, learner)]
            learner.repair()
        learner.offline = False
        trace += [(r["setting"], r["reward"]) for r in run_episode(traces, quality, features, "fp4", frames, learner)]
        runs.append(trace)
    assert runs[0] == runs[1]
