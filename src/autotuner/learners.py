"""Controllers over src/autotuner/env.py: fixed, rule-based, discrete-table Q-learning and kernel-weighted Q-learning.

Both learners share the TD target y = r (terminal) or r + gamma * max_b Q_old(s', b) over supported eligible next
actions, alpha, exploration and data. Unsupported (s, a) returns None, never an optimistic zero; a nonterminal
transition with no supported next action is deferred and retried, never treated as terminal. No neural network:
the kernel learner stores real transitions and TD-updated values and averages same-action neighbours.
"""
import time
import numpy as np
from scipy.spatial import cKDTree
from src.autotuner import env, rule_based
from src.autotuner.env import ACTIONS, FIXED, apply


class Fixed:
    def __init__(self, setting=None):
        self.setting = env.FIXED if setting is None else setting  # read at construction (env.set_reference)

    def act(self, state, choices):
        current = (("cpu", "gpu")[int(np.argmax(state[5:7]))], (0.3, 0.5, 0.7)[int(np.argmax(state[7:10]))])
        for knob, value in (("nms", self.setting[0]), ("threshold", self.setting[1])):
            if current != apply(current, (knob, value)):
                return (knob, value), 0.0, False
        return ("nms", current[0]), 0.0, False

    def update(self, *args):
        return 0.0


class Rule:
    """rule_based.decide with the calibrated faster placement. Bottleneck: the tier's dominant stage measured in Phase B
    (per-frame stage ablation is not in the traces); NMS share: previous completed frame's post-processing share."""

    def __init__(self, tier, faster_nms, features, bottleneck):
        self.tier, self.faster_nms, self.features, self.bottleneck = tier, faster_nms, features, bottleneck

    def act(self, state, choices):
        tick = time.perf_counter()
        current = (("cpu", "gpu")[int(np.argmax(state[5:7]))], (0.3, 0.5, 0.7)[int(np.argmax(state[7:10]))])
        share_pct = 100 * (state[11] * self.features.std["prev_share"] + self.features.mean["prev_share"])
        allowed = {apply(current, a) for a in choices}
        decision = rule_based.decide({"nms": current[0], "threshold": current[1]}, self.tier, self.bottleneck, share_pct,
                                     self.faster_nms, eligible=lambda c: (c["nms"], c["threshold"]) in allowed)
        action = decision if decision is not None else ("nms", current[0])
        return action, (time.perf_counter() - tick) * 1000, False

    def update(self, *args):
        return 0.0


class _TD:
    """Shared TD machinery; subclasses implement value(s, a) -> float | None and store(s, a, q)."""

    def __init__(self, gamma=0.9, alpha=0.1, epsilon=0.05, seed=0):
        self.gamma, self.alpha, self.epsilon = gamma, alpha, epsilon
        self.rng = np.random.default_rng(seed)
        self.deferred = []
        self.unsupported_acts = 0
        self.offline = False  # True only during training-split pretraining (coverage building)

    def act(self, state, choices):
        tick = time.perf_counter()
        values = {a: self.value(state, a) for a in choices}
        supported = [a for a, v in values.items() if v is not None]
        if self.offline and (not supported or self.rng.random() < self.epsilon):
            # Offline coverage on training data: explore every eligible action, supported or not.
            return choices[self.rng.integers(len(choices))], (time.perf_counter() - tick) * 1000, False
        if not supported:
            self.unsupported_acts += 1
            return None, (time.perf_counter() - tick) * 1000, True
        if self.rng.random() < self.epsilon:
            action = supported[self.rng.integers(len(supported))]
        else:
            action = max(supported, key=lambda a: (values[a], -ACTIONS.index(a)))
        return action, (time.perf_counter() - tick) * 1000, False

    def target(self, r, next_state, terminal, next_choices):
        if terminal or self.gamma == 0:
            return r
        nxt = [v for v in (self.value(next_state, b) for b in next_choices) if v is not None]
        return None if not nxt else r + self.gamma * max(nxt)

    def update(self, state, action, r, next_state, terminal, next_choices):
        tick = time.perf_counter()
        y = self.target(r, next_state, terminal, next_choices)
        if y is None:
            self.deferred.append((state, action, r, next_state, terminal, next_choices))
        else:
            old = self.value(state, action)
            if old is None:  # documented prior: steady-state value of repeating this reward (r at gamma=0)
                old = r if self.gamma == 0 else r / (1 - self.gamma)
            self.store(state, action, old + self.alpha * (y - old))
        return (time.perf_counter() - tick) * 1000

    def repair(self):
        """Retry deferred transitions once coverage has grown (offline pretraining only)."""
        pending, self.deferred = self.deferred, []
        for transition in pending:
            self.update(*transition)
        return len(self.deferred)


class TableQ(_TD):
    """Discrete-table baseline: same information, continuous features bucketed by training-quantile edges."""

    def __init__(self, edges, **kwargs):
        super().__init__(**kwargs)
        self.edges, self.q = edges, {}

    def key(self, state, action):
        onehot = tuple(int(x) for x in state[:10])
        bins = tuple(int(np.searchsorted(e, x)) for e, x in zip(self.edges, state[10:]))
        return onehot + bins + (ACTIONS.index(action),)

    def value(self, state, action):
        return self.q.get(self.key(state, action))

    def store(self, state, action, q):
        self.q[self.key(state, action)] = q


class KernelQ(_TD):
    """Kernel-weighted Q: per action, a FIFO ring of (state, q); Gaussian weights over the k nearest within radius.
    A KD-tree is rebuilt every `rebuild` writes; records written since the last build are searched by brute force,
    and every candidate's distance is recomputed from current memory, so overwritten slots are never misread."""

    def __init__(self, dim, sigma=1.0, k=25, radius=2.0, cap=10000, rebuild=100, uniform=False, **kwargs):
        super().__init__(**kwargs)
        self.sigma, self.k, self.radius, self.cap, self.rebuild, self.uniform = sigma, k, radius, cap, rebuild, uniform
        self.states = {a: np.zeros((cap, dim)) for a in ACTIONS}
        self.q = {a: np.zeros(cap) for a in ACTIONS}
        self.count = {a: 0 for a in ACTIONS}       # total writes
        self.tree = {a: None for a in ACTIONS}
        self.built_at = {a: 0 for a in ACTIONS}    # count when the tree was built

    def value(self, state, action):
        n = min(self.count[action], self.cap)
        if n == 0:
            return None
        if self.count[action] - self.built_at[action] >= self.rebuild:
            self.tree[action] = cKDTree(self.states[action][:n])
            self.built_at[action] = self.count[action]
        recent = [i % self.cap for i in range(max(self.built_at[action], self.count[action] - self.cap), self.count[action])]
        candidates = set(recent)
        if self.tree[action] is not None:
            _, idx = self.tree[action].query(state, k=min(self.k, self.tree[action].n), distance_upper_bound=self.radius)
            candidates.update(int(i) for i in np.atleast_1d(idx) if i < self.tree[action].n)
        idx = np.fromiter(candidates, dtype=int)
        d = np.linalg.norm(self.states[action][idx] - state, axis=1)
        keep = d <= self.radius
        if not keep.any():
            return None
        d, idx = d[keep], idx[keep]
        order = np.argsort(d)[:self.k]
        d, idx = d[order], idx[order]
        w = np.ones_like(d) if self.uniform else np.exp(-(d ** 2) / (2 * self.sigma ** 2))
        if w.sum() <= 1e-12:
            w = np.ones_like(d)  # stable normalization when every neighbour is far in kernel units
        return float(np.dot(w, self.q[action][idx]) / w.sum())

    def store(self, state, action, q):
        slot = self.count[action] % self.cap
        self.states[action][slot], self.q[action][slot] = state, q
        self.count[action] += 1


class FastKernelQ(KernelQ):
    """KernelQ with the same estimates, computed faster (speed fixes, 2026-11-17):
    1. vectorized candidate gathering (no Python sets or per-index loops);
    2. a value cache keyed by state: the next-state values computed for the TD target are reused by the next act(),
       and the old value of (s, a) reuses act()'s values. A store into action a invalidates only a's cached values,
       since memory for the other actions is unchanged. Decisions must match KernelQ (checked in controller_speed.py)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cache = {}  # state bytes -> {action: value}

    def _value(self, state, action):
        n = min(self.count[action], self.cap)
        if n == 0:
            return None
        if self.count[action] - self.built_at[action] >= self.rebuild:
            self.tree[action] = cKDTree(self.states[action][:n])
            self.built_at[action] = self.count[action]
        lo = max(self.built_at[action], self.count[action] - self.cap)
        idx = np.arange(lo, self.count[action]) % self.cap
        tree = self.tree[action]
        if tree is not None:
            _, found = tree.query(state, k=min(self.k, tree.n), distance_upper_bound=self.radius)
            found = np.atleast_1d(found)
            idx = np.unique(np.concatenate([idx, found[found < tree.n]]))
        d = np.linalg.norm(self.states[action][idx] - state, axis=1)
        keep = d <= self.radius
        if not keep.any():
            return None
        d, idx = d[keep], idx[keep]
        order = np.argsort(d, kind="stable")[:self.k]
        d, idx = d[order], idx[order]
        w = np.ones_like(d) if self.uniform else np.exp(-(d ** 2) / (2 * self.sigma ** 2))
        if w.sum() <= 1e-12:
            w = np.ones_like(d)
        return float(np.dot(w, self.q[action][idx]) / w.sum())

    def value(self, state, action):
        entry = self._cache.setdefault(state.tobytes(), {})
        if action not in entry:
            entry[action] = self._value(state, action)
        return entry[action]

    def store(self, state, action, q):
        super().store(state, action, q)
        for entry in self._cache.values():
            entry.pop(action, None)
        if len(self._cache) > 4:  # only the current and next state are ever reused
            self._cache = dict(list(self._cache.items())[-2:])
