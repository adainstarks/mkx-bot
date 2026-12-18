"""What each kind of pick is worth against people, in this very state (12-11, train.py --value-gate on).

The learner scores moves from 11,000 copies' fights against the CPU; against people the same picks go wrong in their
own ways (12-11 audit: 28% of the bot's attacks were hit in their own start-up, ~40% of all damage it took). This model
was trained on the same 1.5 million copy picks first and then on the online ones only (hamilton/pick_value: dealt and
taken over the next 120 frames, running combos finished, who lands the first clean hit, and which kind the bot picks
there), four networks, judged on online sessions left out. It reads the observation and the fight's memory
(mkx/memory.py).

The gate: the bot's pick stays unless another kind that it also picks in such states (at least MIN_P of the time) is
worth at least MARGIN % of a bar more, one standard deviation of the four networks taken off. Then the network's own
best allowed move of that kind is played. Doubly robust estimate on the left-out online sessions: see docs/HISTORY.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_EPS = 1e-5
FILE = Path(__file__).resolve().parents[1] / "weights" / "pick_value" / "latest.npz"


class PickValue:
    def __init__(self, path=FILE):
        with np.load(path, allow_pickle=False) as z:
            w = {k: z[k] for k in z.files}
        self.mu, self.sd = w["mu"].astype(np.float32), w["sd"].astype(np.float32)
        self.kinds = [str(x) for x in w["GN"]]
        self.member = {}                            # macro name: its kind
        for k, names in zip(self.kinds, w["members"]):
            for n in str(names).split("|"):
                self.member[n] = self.kinds.index(k)
        self.nets = []
        q = 0
        while f"{q}.v.weight" in w:
            layers, i = [], 0
            while f"{q}.b.{i}.weight" in w:         # linear, layer norm, relu, dropout
                layers.append(tuple(w[f"{q}.b.{j}.{p}"].astype(np.float32) for j, p in (
                    (i, "weight"), (i, "bias"), (i + 1, "weight"), (i + 1, "bias"))))
                i += 4
            heads = {h: (w[f"{q}.{h}.weight"].astype(np.float32), w[f"{q}.{h}.bias"].astype(np.float32))
                     for h in ("v", "a", "pi")}
            self.nets.append((layers, heads))
            q += 1
        self.size = len(self.mu)
        self.step = int(w["step"]) if "step" in w else 0

    def raw(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(nets, kinds) net worth in % of a bar; (kinds,) how often the bot picks each there."""
        x = np.clip((np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) - self.mu) / self.sd, -6.0, 6.0).astype(np.float32)
        n = len(self.kinds)
        worth, p = np.zeros((len(self.nets), n), np.float32), np.zeros(n, np.float32)
        for q, (layers, hd) in enumerate(self.nets):
            h = x
            for w, b, g, c in layers:
                h = w @ h + b
                h = (h - h.mean()) / np.sqrt(h.var() + _EPS) * g + c
                np.maximum(h, 0.0, out=h)
            v = hd["v"][0] @ h + hd["v"][1]
            a = (hd["a"][0] @ h + hd["a"][1]).reshape(n, 2)
            worth[q] = 10.0 * ((v[0] + a[:, 0]) - (v[1] + a[:, 1]))
            z = hd["pi"][0] @ h + hd["pi"][1]
            z = np.exp(z - z.max())
            p += z / z.sum()
        return worth, p / p.sum()


class ValueGate:
    """The rule on top of it. `last` = what the latest pick looked like (for logs and the overlay)."""

    MIN_P, PESS, MARGIN = 0.03, 1.0, 1.0

    def __init__(self, model: PickValue, names, min_p=None, pess=None, margin=None):
        self.model = model
        self.kind = np.array([model.member.get(n, -1) for n in names])
        self.min_p = self.MIN_P if min_p is None else float(min_p)
        self.pess = self.PESS if pess is None else float(pess)
        self.margin = self.MARGIN if margin is None else float(margin)
        self.picks = self.changed = 0
        self.by: dict[tuple[str, str], int] = {}
        self.last = None

    def pick(self, x: np.ndarray, q: np.ndarray, ok, pick: int) -> int:
        """The pick to play for the input x: `pick`, or the best allowed move of a better kind."""
        k0 = int(self.kind[pick])
        self.last = None
        if k0 < 0:
            return pick
        self.picks += 1
        worth, p = self.model.raw(x)
        mean, sd = worth.mean(0), worth.std(0)
        score = np.where(p >= self.min_p, mean - self.pess * sd, -np.inf)
        free = self.kind >= 0 if ok is None else (self.kind >= 0) & np.asarray(ok, dtype=bool)
        has = np.zeros(len(mean), bool)
        has[self.kind[free]] = True
        score[~has] = -np.inf
        k1 = int(np.argmax(score))
        gain = float(score[k1] - mean[k0]) if np.isfinite(score[k1]) else -np.inf
        self.last = (self.model.kinds[k0], self.model.kinds[k1], gain)
        if k1 == k0 or gain < self.margin:
            return pick
        new = int(np.argmax(np.where(free & (self.kind == k1), q, -np.inf)))
        self.changed += 1
        key = (self.model.kinds[k0], self.model.kinds[k1])
        self.by[key] = self.by.get(key, 0) + 1
        return new
