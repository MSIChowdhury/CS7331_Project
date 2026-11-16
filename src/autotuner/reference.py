"""Matched hindsight sequence reference (METHODOLOGY.md, "Matched reference and fair comparisons").

Backward dynamic programming over the six joint settings for one measured, ordered episode, with the same one-knob
actions, eligibility, reward and switching cost as the controllers. Model-based: it assumes the measured per-frame
latencies do not depend on earlier settings (no hardware history), so it is not a physical ceiling.
"""
from src.autotuner.env import ACTIONS, FIXED, SETTINGS, apply, reward


def hindsight(traces, quality, tier, frames, gamma, switch_ms=0.0):
    """Return (best discounted return from FIXED at t=0, the setting sequence achieving it)."""
    eligible = [s for s in SETTINGS if quality.eligible(tier, s)]
    value = {s: 0.0 for s in eligible}
    choice = []
    for frame in reversed(frames):
        new, best = {}, {}
        for s in eligible:
            options = []
            for a in ACTIONS:
                nxt = apply(s, a)
                if nxt not in value:
                    continue
                latency = traces.latency(tier, frame, nxt) + (switch_ms if nxt != s else 0.0)
                options.append((reward(latency, quality.drop[(tier, nxt)]) + gamma * value[nxt], nxt))
            new[s], best[s] = max(options)
        value = new
        choice.append(best)
    choice.reverse()
    sequence, s = [], FIXED
    for step in choice:
        s = step[s]
        sequence.append(s)
    return value[FIXED], sequence


def discounted(rewards, gamma):
    total = 0.0
    for r in reversed(rewards):
        total = r + gamma * total
    return total
