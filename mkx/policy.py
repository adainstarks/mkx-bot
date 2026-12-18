"""The trained network as plain numpy, so the game-side loop needs no PyTorch.

The learner (mkx/learner.py) writes its weights to an .npz; this file loads
them and answers "which macro now?" in well under a millisecond.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_EPS = 1e-5   # torch.nn.LayerNorm default
# 12-17: every key a brain v2 net may have (mkx/r2d3.R2Net.export): encoder layers, memory core, join (tw; rtw with
# residual blocks, mtw with matchup vectors), residual blocks, matchup vectors and their maps (me, fe0.., fz), value
# head (one value a move, or histograms). A key outside this list is a newer part's: loading the file without it would
# play other values than the learner's, so the load stops instead.
_KNOWN_KEYS = re.compile(r"[wbgc]\d+|gih|ghh|bih|bhh|[rm]?tw|tb|tg|tc|wv|bv|wa|ba|hv|hbv|ha|hba|r\d+(?:g|c|w1|b1|w2|b2)"
                         r"|me|fe\d+|fz")
# 12-17 (docs/BOLT_ONS.md part 5): brain v2's files load as FusedRecurrentQPolicy (train.py --fused-net on)
FUSED = False


class _Net:
    """Dueling MLP: (linear, LayerNorm, ReLU) x depth -> value + advantages."""

    def __init__(self, w: dict[str, np.ndarray], prefix: str = ""):
        def f32(k: str) -> np.ndarray:
            return w[prefix + k].astype(np.float32)

        self.layers = []
        i = 0
        while f"{prefix}w{i}" in w:
            self.layers.append((f32(f"w{i}"), f32(f"b{i}"), f32(f"g{i}"), f32(f"c{i}")))
            i += 1
        self.wv, self.bv, self.wa, self.ba = f32("wv"), f32("bv"), f32("wa"), f32("ba")

    def q(self, obs: np.ndarray) -> np.ndarray:
        h = obs
        for w, b, g, c in self.layers:
            h = w @ h + b
            h = (h - h.mean()) / np.sqrt(h.var() + _EPS) * g + c
            np.maximum(h, 0.0, out=h)
        adv = self.wa @ h + self.ba
        return (self.wv @ h + self.bv) + adv - adv.mean()


class QPolicy:
    """Average of the learner's ensemble; picks the macro with the best value."""

    def __init__(self, weights: dict[str, np.ndarray]):
        k = int(weights["ensemble"])
        self.nets = [_Net(weights, f"n{i}_") for i in range(k)]
        self.obs_size = self.nets[0].layers[0][0].shape[1]
        self.n_actions = self.nets[0].wa.shape[0]
        self.step = int(weights["step"]) if "step" in weights else 0

    @classmethod
    def load(cls, path: str | Path) -> "QPolicy":
        """The policy in a weights file: a RecurrentQPolicy for brain v2's files
        (kind "r2d3", mkx/r2d3.py), this class for the learner's."""
        with np.load(path) as d:
            w = {k: d[k] for k in d.files}
        if "kind" in w and str(w["kind"]) == "r2d3":
            return (FusedRecurrentQPolicy if FUSED else RecurrentQPolicy)(w)
        return cls(w)

    def q(self, obs: np.ndarray) -> np.ndarray:
        out = self.nets[0].q(obs)
        for n in self.nets[1:]:
            out = out + n.q(obs)
        return out / len(self.nets)

    def act(self, obs: np.ndarray) -> int:
        return int(np.argmax(self.q(obs)))


def _layer_norm(h: np.ndarray, g: np.ndarray, c: np.ndarray) -> np.ndarray:
    return (h - h.mean()) / np.sqrt(h.var() + _EPS) * g + c


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _hist_q(lv: np.ndarray, la: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """12-17 (docs/BOLT_ONS.md part 6): the mean of each move's value histogram, from the logits' dueling parts
    lv [..., bins] and la [..., moves, bins] (mkx/r2d3.R2Net.head)."""
    lg = lv[..., None, :] + la - la.mean(axis=-2, keepdims=True)
    lg = lg - lg.max(axis=-1, keepdims=True)
    p = np.exp(lg)
    return (p @ centers) / p.sum(axis=-1)


class _RNet:
    """One of brain v2's memory nets (mkx/r2d3.R2Net) as numpy: encoder, GRU
    core, the join of the two, 12-17 its residual blocks if any (mkx/r2d3.py
    --res-blocks), dueling head (one value a move, or 12-17 a histogram a move:
    mkx/r2d3.py --hl-bins)."""

    def __init__(self, w: dict[str, np.ndarray], prefix: str):
        def f32(k: str) -> np.ndarray:
            return np.asarray(w[prefix + k], dtype=np.float32)

        for k in w:
            if k.startswith(prefix) and not _KNOWN_KEYS.fullmatch(k[len(prefix):]):
                raise ValueError(f"{k}: the weights file has a part this play code does not know (newer code needed)")
        self.enc = []
        i = 0
        while f"{prefix}w{i}" in w:
            self.enc.append((f32(f"w{i}"), f32(f"b{i}"), f32(f"g{i}"), f32(f"c{i}")))
            i += 1
        self.wih, self.whh, self.bih, self.bhh = f32("gih"), f32("ghh"), f32("bih"), f32("bhh")
        self.core = self.whh.shape[1]
        # 12-17 (docs/BOLT_ONS.md part 7): a file with residual blocks keeps its join as rtw (older play code
        # cannot load it, rather than play it without the blocks); part 8: mtw with matchup vectors
        self.tw = f32(next((k for k in ("tw", "rtw", "mtw") if prefix + k in w), "tw"))
        self.tb, self.tg, self.tc = f32("tb"), f32("tg"), f32("tc")
        self.res = []
        j = 0
        while f"{prefix}r{j}w1" in w:
            self.res.append(tuple(f32(f"r{j}{s}") for s in ("g", "c", "w1", "b1", "w2", "b2")))
            j += 1
        # 12-17 (docs/BOLT_ONS.md part 8): a learned vector for the opponent (his character x variation, from the
        # inputs' one-hots) scales and shifts each layer's LayerNorm output; worked out once per opponent (films)
        self.film = None
        if prefix + "me" in w:
            at, nr, nv = (int(v) for v in np.asarray(w["film_at"]).reshape(-1)[:3])
            self.film = (at, nr, nv, f32("me"), [f32(f"fe{i}") for i in range(len(self.enc))] + [f32("fz")])
        self._fcache: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.hl = (prefix + "ha") in w
        if self.hl:
            ha = f32("ha")                                                  # [moves, bins, hidden]
            self.n_actions, self.bins = int(ha.shape[0]), int(ha.shape[1])
            self.ha = np.ascontiguousarray(ha.reshape(-1, ha.shape[2]))
            self.hba, self.hv, self.hbv = f32("hba"), f32("hv"), f32("hbv")
            self.centers = np.asarray(w["hl_centers"], dtype=np.float32)
        else:
            self.wv, self.bv, self.wa, self.ba = f32("wv"), f32("bv"), f32("wa"), f32("ba")
            self.n_actions = int(self.wa.shape[0])

    def films(self, obs: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]] | None:
        """12-17 part 8: each layer's (1 + gamma, beta) for the opponent the inputs name; None without vectors."""
        if self.film is None:
            return None
        at, nr, nv, me, maps = self.film
        m = int(np.argmax(obs[at:at + nr])) * nv + int(np.argmax(obs[at + nr:at + nr + nv]))
        out = self._fcache.get(m)
        if out is None:
            out = []
            for f in maps:
                y = (f @ me[m]).astype(np.float32)
                half = y.shape[0] // 2
                out.append((np.float32(1.0) + y[:half], y[half:]))
            self._fcache[m] = out
        return out

    def q(self, obs: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Q for one decision and the core's state after it (torch.nn.GRU's equations)."""
        e = np.asarray(obs, dtype=np.float32)
        fl = self.films(e)                                                  # 12-17 part 8
        for i, (w, b, g, c) in enumerate(self.enc):
            y = _layer_norm(w @ e + b, g, c)
            e = np.maximum(y * fl[i][0] + fl[i][1] if fl else y, 0.0)
        H = self.core
        gi = self.wih @ e + self.bih
        gh = self.whh @ h + self.bhh
        r = _sigmoid(gi[:H] + gh[:H])
        z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        h2 = (1.0 - z) * n + z * h
        t = _layer_norm(self.tw @ np.concatenate([e, h2]) + self.tb, self.tg, self.tc)
        t = np.maximum(t * fl[-1][0] + fl[-1][1] if fl else t, 0.0)
        for g, c, w1, b1, w2, b2 in self.res:                               # 12-17 part 7
            t = t + w2 @ np.maximum(w1 @ _layer_norm(t, g, c) + b1, 0.0) + b2
        if self.hl:
            la = (self.ha @ t).reshape(self.n_actions, -1) + self.hba
            return _hist_q(self.hv @ t + self.hbv, la, self.centers).astype(np.float32), h2.astype(np.float32)
        adv = self.wa @ t + self.ba
        return (self.wv @ t + self.bv) + adv - adv.mean(), h2.astype(np.float32)


class RecurrentQPolicy:
    """Brain v2 (12-12, mkx/r2d3.py): the average of an ensemble of memory nets.
    The memory moves on once per decision: `advance(obs)` (PolicyBot calls it
    on every decision it makes, random ones too, as the learner unrolls every
    recorded decision); `q(obs)` asks without moving it (the same decision's
    obs again gives the advanced answer). `tau` is the temperature of the
    bot's probability picks the net was trained for."""

    recurrent = True

    def __init__(self, weights: dict[str, np.ndarray]):
        k = int(weights["ensemble"])
        self.nets = [_RNet(weights, f"n{i}_") for i in range(k)]
        self.obs_size = self.nets[0].enc[0][0].shape[1]
        self.n_actions = self.nets[0].n_actions
        self.core = self.nets[0].core
        self.step = int(weights["step"]) if "step" in weights else 0
        self.tau = float(weights["tau"]) if "tau" in weights else 0.0
        self.reset()

    @classmethod
    def load(cls, path: str | Path) -> "RecurrentQPolicy":
        with np.load(path) as d:
            return cls({k: d[k] for k in d.files})

    def reset(self) -> None:
        """Forget the fight (a new run starts from zero, as the learner's stretches do)."""
        self.h = [np.zeros(self.core, dtype=np.float32) for _ in self.nets]
        self._last: tuple[np.ndarray, np.ndarray] | None = None
        self.decisions = 0

    def carry_from(self, other) -> None:
        """Keep the fight's memory across a reload of newer weights."""
        if getattr(other, "recurrent", False) and getattr(other, "core", None) == self.core \
                and len(other.h) == len(self.h):
            self.h = [x.copy() for x in other.h]
            self.decisions = other.decisions

    def _run(self, obs: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        qs, hs = [], []
        for net, h in zip(self.nets, self.h):
            q, h2 = net.q(obs, h)
            qs.append(q)
            hs.append(h2)
        return sum(qs[1:], qs[0]) / len(qs), hs

    def advance(self, obs: np.ndarray) -> np.ndarray:
        q, self.h = self._run(obs)
        self._last = (np.array(obs, dtype=np.float32, copy=True), q)
        self.decisions += 1
        return q

    def q(self, obs: np.ndarray) -> np.ndarray:
        if self._last is not None and np.array_equal(self._last[0], obs):
            return self._last[1]
        return self._run(obs)[0]

    def act(self, obs: np.ndarray) -> int:
        return int(np.argmax(self.advance(obs)))


def _ln_rows(h: np.ndarray, g: np.ndarray, c: np.ndarray) -> np.ndarray:
    """_layer_norm on each row of [nets, width]."""
    m = h.mean(axis=1, keepdims=True)
    v = h.var(axis=1, keepdims=True)
    return (h - m) / np.sqrt(v + _EPS) * g + c


class FusedRecurrentQPolicy(RecurrentQPolicy):
    """RecurrentQPolicy with the ensemble's nets run together (12-17, docs/BOLT_ONS.md part 5): their first layers
    as one product (the nets read the same input), every later layer as one stacked product, so a decision is half
    the numpy calls. The same values up to float32 rounding (tools/bench_play_net.py --check)."""

    def __init__(self, weights: dict[str, np.ndarray]):
        super().__init__(weights)
        nets = self.nets

        def st(get) -> np.ndarray:
            return np.ascontiguousarray(np.stack([get(n) for n in nets]))

        self._w0 = np.ascontiguousarray(np.concatenate([n.enc[0][0] for n in nets], axis=0))   # [k*H, obs]
        self._b0, self._g0, self._c0 = (st(lambda n, j=j: n.enc[0][j]) for j in (1, 2, 3))
        self._enc = [tuple(st(lambda n, i=i, j=j: n.enc[i][j]) for j in range(4)) for i in range(1, len(nets[0].enc))]
        self._wih, self._whh = st(lambda n: n.wih), st(lambda n: n.whh)
        self._bih, self._bhh = st(lambda n: n.bih), st(lambda n: n.bhh)
        self._tw, self._tb = st(lambda n: n.tw), st(lambda n: n.tb)
        self._tg, self._tc = st(lambda n: n.tg), st(lambda n: n.tc)
        self._res = [tuple(st(lambda n, j=j, i=i: n.res[j][i]) for i in range(6))     # 12-17 part 7
                     for j in range(len(nets[0].res))]
        self._fstack: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}          # 12-17 part 8
        self._hl = nets[0].hl
        if self._hl:                                                        # 12-17 part 6: histogram heads
            self._hv, self._hbv = st(lambda n: n.hv), st(lambda n: n.hbv)
            self._ha, self._hba = st(lambda n: n.ha), st(lambda n: n.hba)  # [k, moves*bins, hidden], [k, moves, bins]
            self._centers = nets[0].centers
        else:
            self._wv, self._bv = st(lambda n: n.wv), st(lambda n: np.asarray(n.bv, dtype=np.float32))
            self._wa, self._ba = st(lambda n: n.wa), st(lambda n: n.ba)

    def reset(self) -> None:
        super().reset()
        self.h = np.zeros((len(self.nets), self.core), dtype=np.float32)

    def carry_from(self, other) -> None:
        if getattr(other, "recurrent", False) and getattr(other, "core", None) == self.core \
                and len(other.h) == len(self.h):
            self.h = np.array([np.asarray(x, dtype=np.float32) for x in other.h])
            self.decisions = other.decisions

    def _films(self, x: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]] | None:
        """12-17 part 8: each layer's (1 + gamma, beta) stacked over the nets [k, width], for the inputs' opponent."""
        f = self.nets[0].film
        if f is None:
            return None
        at, nr, nv = f[0], f[1], f[2]
        m = int(np.argmax(x[at:at + nr])) * nv + int(np.argmax(x[at + nr:at + nr + nv]))
        out = self._fstack.get(m)
        if out is None:
            per = [n.films(x) for n in self.nets]
            out = [(np.stack([p[i][0] for p in per]), np.stack([p[i][1] for p in per])) for i in range(len(per[0]))]
            self._fstack[m] = out
        return out

    def _run(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k, C = len(self.nets), self.core
        x = np.asarray(obs, dtype=np.float32)
        fl = self._films(x)                                                 # 12-17 part 8
        e = _ln_rows((self._w0 @ x).reshape(k, -1) + self._b0, self._g0, self._c0)
        e = np.maximum(e * fl[0][0] + fl[0][1] if fl else e, 0.0)
        for i, (w, b, g, c) in enumerate(self._enc, 1):
            y = _ln_rows(np.matmul(w, e[:, :, None])[:, :, 0] + b, g, c)
            e = np.maximum(y * fl[i][0] + fl[i][1] if fl else y, 0.0)
        h = self.h
        gi = np.matmul(self._wih, e[:, :, None])[:, :, 0] + self._bih
        gh = np.matmul(self._whh, h[:, :, None])[:, :, 0] + self._bhh
        r = _sigmoid(gi[:, :C] + gh[:, :C])
        z = _sigmoid(gi[:, C:2 * C] + gh[:, C:2 * C])
        n = np.tanh(gi[:, 2 * C:] + r * gh[:, 2 * C:])
        h2 = ((1.0 - z) * n + z * h).astype(np.float32)
        t = np.matmul(self._tw, np.concatenate([e, h2], axis=1)[:, :, None])[:, :, 0] + self._tb
        t = _ln_rows(t, self._tg, self._tc)
        t = np.maximum(t * fl[-1][0] + fl[-1][1] if fl else t, 0.0)
        for g, c, w1, b1, w2, b2 in self._res:                              # 12-17 part 7
            u = np.maximum(np.matmul(w1, _ln_rows(t, g, c)[:, :, None])[:, :, 0] + b1, 0.0)
            t = t + np.matmul(w2, u[:, :, None])[:, :, 0] + b2
        if self._hl:
            lv = np.matmul(self._hv, t[:, :, None])[:, :, 0] + self._hbv                # [k, bins]
            la = np.matmul(self._ha, t[:, :, None])[:, :, 0].reshape(k, self.n_actions, -1) + self._hba
            return _hist_q(lv, la, self._centers).mean(axis=0).astype(np.float32), h2
        adv = np.matmul(self._wa, t[:, :, None])[:, :, 0] + self._ba                    # [k, A]
        v = (self._wv * t).sum(axis=1) + self._bv                                      # [k]
        q = v[:, None] + adv - adv.mean(axis=1, keepdims=True)
        return q.mean(axis=0), h2
