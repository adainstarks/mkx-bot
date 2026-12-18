"""Brain v2's learner (12-12, the ground-up rebuild: docs/BRAIN_V2.md).

R2D3 (Paine et al. 2019, recurrent replay distributed DQN from demonstrations):
a Q-network with a memory core (a GRU), trained on stretches of recorded fights
instead of single decisions, with the human recordings mixed into every batch.
Three changes from the textbook version, each a flag:

* Probability picks (--tau): the bot draws its move from softmax(Q / tau) over
  the moves it may play, and the learning target is the value of that same
  policy: the online nets' softmax chooses, the target nets' minimum values
  (expected SARSA over the Boltzmann policy, the Double DQN split kept).
  tau = 0 is h6m's learner exactly: Double DQN, the ensemble minimum.
* A start from the old brain (--distill FILE): the new net is first fitted to
  the old net's values on the recorded decisions (--distill-only updates),
  then that pull fades out (--distill-fade) while the TD loss takes over.
* Every decision since the input fixes: one tape of all of them, the
  observation stored once (float16), the n-step return precomputed per row,
  12M decisions by default (4.36M were recorded 12-05 09:02 .. 12-12 01:10).

Everything else is h6m's: the observations (mkx/dataset.RunLoader rebuilds
them from the raw rows with today's features and hidden frames), the moves,
the masked targets, the reward (damage dealt minus taken, x10), the per-frame
discount, n-step returns cut where a decision was left out, the large-margin
loss on human decisions, the online share of every batch.

    python -m mkx.r2d3 --runs data/runs,data/human_runs --out weights/hellfire_v2/latest.npz \\
        --character char_scorpion_a --variation Hellfire --extra-features --masked-targets \\
        --since 1205_0902 --online-since 1205_0902 --online-frac 0.1 --skip-clones \\
        --distill weights/hellfire_h6m/latest.npz

The weights file (kind "r2d3") loads in mkx.policy.QPolicy.load, which hands
back a RecurrentQPolicy for it.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .actions import STARTER, action_set
from .dataset import RunFinder, RunLoader, read_meta
from .features import (N_HABIT, N_MINE, N_MOVE, N_ROSTER, N_SCALAR, N_VAR, PER_FIGHTER, VERSION as FEATURE_VERSION,
                       VERSION_EXTRA, VERSION_HABITS)
from .learner import QNet, is_clone_run, same_character, save_atomic
from .r2d3_data import KIND_DEMO, KIND_NAMES, KIND_ONLINE, KIND_PLAY, Tape, _load_job, block_rows  # noqa: F401


# -- value histograms (12-17, docs/BOLT_ONS.md part 6) ------------------------------

def hl_support(bins: int, q_max: float) -> tuple[np.ndarray, np.ndarray]:
    """The value histograms' bin edges [bins + 1] and centres [bins], evenly on [-q_max, q_max]."""
    edges = np.linspace(-q_max, q_max, bins + 1, dtype=np.float64)
    return edges.astype(np.float32), ((edges[:-1] + edges[1:]) / 2).astype(np.float32)


def hl_target(y: torch.Tensor, edges: torch.Tensor, sigma: float) -> torch.Tensor:
    """HL-Gauss (Farebrother et al., ICML 2024): scalar targets y [n] as histograms [n, bins], a normal of width sigma
    around each integrated over every bin, renormalized to the support (y is clamped to it already)."""
    cdf = 0.5 * (1.0 + torch.erf((edges.view(1, -1) - y.view(-1, 1)) / (sigma * math.sqrt(2.0))))
    p = cdf[:, 1:] - cdf[:, :-1]
    return p / (cdf[:, -1:] - cdf[:, :1]).clamp_min(1e-6)


def hl_from_scalar(w: dict, prefix: str, bins: int, q_max: float, sigma: float) -> dict:
    """A scalar dueling head (wv, bv, wa, ba) as the histogram head that gives the same values. With
    logits[a, b] = (c_b / s^2) Q_a(z) - c_b^2 / (2 s^2), the softmax over the bins is a normal of width s around
    Q_a taken at the bin centres c_b, whose mean is Q_a (inside the support, for s of 0.75 bin or more); and those
    logits are linear in z with the same dueling form, so the head starts out picking what the scalar one picks."""
    _, c = hl_support(bins, q_max)
    c = c.astype(np.float64)
    k = c / sigma ** 2
    wv = np.asarray(w[prefix + "wv"], np.float64).reshape(-1)              # [hidden]
    bv = float(np.asarray(w[prefix + "bv"], np.float64).reshape(-1)[0])
    wa = np.asarray(w[prefix + "wa"], np.float64)                          # [A, hidden]
    ba = np.asarray(w[prefix + "ba"], np.float64).reshape(-1)              # [A]
    out = {key: val for key, val in w.items() if key not in {prefix + s for s in ("wv", "bv", "wa", "ba")}}
    out[prefix + "hv"] = (k[:, None] * wv[None, :]).astype(np.float32)                 # [bins, hidden]
    out[prefix + "hbv"] = (k * bv - c ** 2 / (2 * sigma ** 2)).astype(np.float32)      # [bins]
    out[prefix + "ha"] = (k[None, :, None] * wa[:, None, :]).astype(np.float32)        # [A, bins, hidden]
    out[prefix + "hba"] = (k[None, :] * ba[:, None]).astype(np.float32)                # [A, bins]
    return out


def hl_init(w: dict, bins: int, q_max: float, sigma: float) -> dict:
    """An --init file for a learner with value histograms (bins > 0) or without: a scalar file's heads are turned
    into histogram heads (hl_from_scalar); a histogram file must have the learner's bins and support."""
    has = any(k.startswith("n") and k.endswith("_ha") for k in w)
    if not bins:
        if has:
            raise SystemExit("r2d3: the --init file has value histograms: give the learner its --hl-bins")
        return w
    if has:
        nb, qm = int(w["n0_ha"].shape[1]), float(w["hl_qmax"]) if "hl_qmax" in w else float("nan")
        if nb != bins or not abs(qm - q_max) <= 1e-6:
            raise SystemExit(f"r2d3: the --init file's histograms are {nb} bins on +-{qm:g}, the learner's {bins} on "
                             f"+-{q_max:g}")
        return w
    out = dict(w)
    for key in sorted(k for k in w if k.startswith("n") and k.endswith("_wa") and k[1:-3].isdigit()):
        out = hl_from_scalar(out, key[:-2], bins, q_max, sigma)
    print(f"r2d3: the --init file's value heads turned into {bins}-bin histograms that give the same values",
          flush=True)
    return out


# -- the network ---------------------------------------------------------------

class ResBlock(nn.Module):
    """12-17 (docs/BOLT_ONS.md part 7): a residual block on the value head's input (BRO, Nauman et al. 2024, with
    the LayerNorm first): z + W2 relu(W1 LN(z) + b1) + b2. W2 and b2 start at zero, so a net grown from a file
    without blocks gives that file's values exactly until training moves them."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.fc2(F.relu(self.fc1(self.norm(z))))


def res_count(w: dict, prefix: str) -> int:
    """How many residual blocks (part 7) a weights file's net has: 0 for the files from before them."""
    j = 0
    while f"{prefix}r{j}w1" in w:
        j += 1
    return j


class MatchupFilm(nn.Module):
    """12-17 (docs/BOLT_ONS.md part 8): a learned vector for each opponent, his character and variation as the
    inputs' one-hots name them (mkx/features.py's extra block), and from it a scale and a shift for each layer's
    LayerNorm output, the encoder's and the join's: y (1 + gamma) + beta (FiLM, Perez et al. 2018; a learned task
    vector as in BRC, NeurIPS 2025). The maps start at zero, so a net grown from a file without them gives its values
    exactly until training moves them; the vectors start random, so the maps' first steps differ by opponent."""

    def __init__(self, at: int, n_roster: int, n_var: int, dim: int, widths: list[int]):
        super().__init__()
        self.at, self.nr, self.nv = at, n_roster, n_var
        self.emb = nn.Embedding(n_roster * n_var, dim)
        self.maps = nn.ModuleList(nn.Linear(dim, 2 * wd, bias=False) for wd in widths)
        for m in self.maps:
            nn.init.zeros_(m.weight)

    def index(self, x: torch.Tensor) -> torch.Tensor:
        """[..., obs] -> his slot [...]: his character's one-hot times the variations, plus his variation's."""
        r = x[..., self.at:self.at + self.nr].argmax(dim=-1)
        v = x[..., self.at + self.nr:self.at + self.nr + self.nv].argmax(dim=-1)
        return r * self.nv + v

    def films(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Each layer's (gamma, beta) [..., width] for the opponents in x [..., obs]."""
        e = self.emb(self.index(x))
        return [m(e).chunk(2, dim=-1) for m in self.maps]


def film_of(w: dict) -> tuple[int, int, int, int] | None:
    """A weights file's matchup vectors (part 8): (where his one-hots start, characters, variations, vector
    width); None for the files without them."""
    if "n0_me" not in w:
        return None
    at, nr, nv = (int(v) for v in np.asarray(w["film_at"]).reshape(-1)[:3])
    return at, nr, nv, int(w["n0_me"].shape[1])


def film_offset(n_actions: int) -> int:
    """Where the opponent's character one-hot starts in the inputs (with the extra block): after the scalars, both
    fighters' blocks, the last-move one-hot, his move and the bot's own (mkx/features.py Featurizer._extra)."""
    return N_SCALAR + 2 * PER_FIGHTER + n_actions + N_MOVE + N_MINE


class R2Net(nn.Module):
    """Encoder (linear, LayerNorm, ReLU) x depth -> GRU core; the encoder's
    output and the core's are joined -> (linear, LayerNorm, ReLU) -> dueling
    value + advantages. The join lets the present state reach the head
    directly; the core carries what the fight has shown so far.
    core_dropout (12-12): dropout on the core's output before the join, in
    training only, so the head cannot lean on the fine detail of the memory
    (the 06:50 net's memory recalled the fights it trained on: PLAN 12-12 08:5x).
    res_blocks (12-17, docs/BOLT_ONS.md part 7): residual blocks (ResBlock) between the join and the head.
    film (12-17, docs/BOLT_ONS.md part 8): MatchupFilm's (where, characters, variations, width), or None."""

    def __init__(self, obs_size: int, n_actions: int, hidden: int = 512, depth: int = 2,
                 core: int = 512, core_dropout: float = 0.0, aux_out: int = 0, hl_bins: int = 0,
                 q_max: float = 15.0, res_blocks: int = 0, film: tuple | None = None):
        super().__init__()
        self.core_drop = nn.Dropout(core_dropout) if core_dropout > 0 else nn.Identity()
        self.enc = nn.ModuleList()
        self.enc_norm = nn.ModuleList()
        d = obs_size
        for _ in range(depth):
            self.enc.append(nn.Linear(d, hidden))
            self.enc_norm.append(nn.LayerNorm(hidden))
            d = hidden
        self.gru = nn.GRU(hidden, core, batch_first=True)
        self.trunk = nn.Linear(hidden + core, hidden)
        self.trunk_norm = nn.LayerNorm(hidden)
        self.res = nn.ModuleList(ResBlock(hidden) for _ in range(res_blocks))      # 12-17 part 7
        self.film = MatchupFilm(*film, widths=[hidden] * (depth + 1)) if film else None    # 12-17 part 8
        # 12-17 (docs/BOLT_ONS.md part 6): with hl_bins, each move's value is a histogram over [-q_max, q_max]
        # (logits per bin, the dueling form in logit space); Q is its mean, so the picks and every user of Q stay
        self.n_actions, self.hl_bins = n_actions, hl_bins
        if hl_bins > 0:
            self.hv = nn.Linear(hidden, hl_bins)
            self.ha = nn.Linear(hidden, n_actions * hl_bins)
            self.register_buffer("centers", torch.from_numpy(hl_support(hl_bins, q_max)[1]))
        else:
            self.v = nn.Linear(hidden, 1)
            self.a = nn.Linear(hidden, n_actions)
        # 12-16 (docs/BOLT_ONS.md part 3): a side head for training only. From the value head's input and the move
        # taken it predicts the next decision's state: the target nets' encoding of it (hidden numbers) and aux_out
        # of its inputs (aux_index, then the two life changes). Not exported: the play net is the same without it.
        self.aux = (nn.Sequential(nn.Linear(hidden + n_actions, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden + aux_out)) if aux_out > 0 else None)

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None):
        """x [batch, time, obs] -> Q [batch, time, actions], last core state."""
        q, h, _ = self.forward_z(x, h0)
        return q, h

    def encode(self, x: torch.Tensor, fl: list | None = None) -> torch.Tensor:
        """The encoder's output [batch, time, hidden]: the state alone, no memory. 12-17 part 8: with matchup
        vectors each layer's LayerNorm output is scaled and shifted for the opponent (fl: self.film.films(x))."""
        if self.film is not None and fl is None:
            fl = self.film.films(x)
        e = x
        for i, (lin, norm) in enumerate(zip(self.enc, self.enc_norm)):
            y = norm(lin(e))
            e = F.relu(y * (1 + fl[i][0]) + fl[i][1] if fl is not None else y)
        return e

    def forward_z(self, x: torch.Tensor, h0: torch.Tensor | None = None):
        """As forward, and the value head's input z [batch, time, hidden]."""
        q, h, z, _ = self.forward_zl(x, h0)
        return q, h, z

    def forward_zl(self, x: torch.Tensor, h0: torch.Tensor | None = None):
        """As forward_z, and the value histograms' logits [batch, time, actions, bins] (None without them)."""
        fl = self.film.films(x) if self.film is not None else None          # 12-17 part 8
        e = self.encode(x, fl)
        g, h = self.gru(e, h0)
        y = self.trunk_norm(self.trunk(torch.cat([e, self.core_drop(g)], dim=-1)))
        z = F.relu(y * (1 + fl[-1][0]) + fl[-1][1] if fl is not None else y)
        for blk in self.res:                                                # 12-17 part 7
            z = blk(z)
        q, logits = self.head(z)
        return q, h, z, logits

    def head(self, z: torch.Tensor):
        """Q [..., actions] from the value head's input; with value histograms also their logits [..., actions, bins]."""
        if self.hl_bins:
            v = self.hv(z).unsqueeze(-2)                                        # [..., 1, bins]
            a = self.ha(z).unflatten(-1, (self.n_actions, self.hl_bins))        # [..., actions, bins]
            logits = v + a - a.mean(dim=-2, keepdim=True)
            return (torch.softmax(logits, dim=-1) * self.centers).sum(dim=-1), logits
        a = self.a(z)
        return self.v(z) + a - a.mean(dim=-1, keepdim=True), None

    def export(self, prefix: str = "") -> dict[str, np.ndarray]:
        def n(t: torch.Tensor) -> np.ndarray:
            return t.detach().cpu().numpy().astype(np.float32)
        out = {}
        for i, (lin, norm) in enumerate(zip(self.enc, self.enc_norm)):
            out[f"{prefix}w{i}"], out[f"{prefix}b{i}"] = n(lin.weight), n(lin.bias)
            out[f"{prefix}g{i}"], out[f"{prefix}c{i}"] = n(norm.weight), n(norm.bias)
        out[f"{prefix}gih"], out[f"{prefix}ghh"] = n(self.gru.weight_ih_l0), n(self.gru.weight_hh_l0)
        out[f"{prefix}bih"], out[f"{prefix}bhh"] = n(self.gru.bias_ih_l0), n(self.gru.bias_hh_l0)
        # 12-17 part 7: a net with residual blocks keeps its join as rtw, so play code from before the blocks fails
        # to load the file instead of playing it without them; part 8: with matchup vectors as mtw, likewise
        tw = "mtw" if self.film is not None else "rtw" if len(self.res) else "tw"
        out[f"{prefix}{tw}"], out[f"{prefix}tb"] = n(self.trunk.weight), n(self.trunk.bias)
        if self.film is not None:                                           # 12-17 part 8
            out[f"{prefix}me"] = n(self.film.emb.weight)
            for i, m in enumerate(self.film.maps[:-1]):
                out[f"{prefix}fe{i}"] = n(m.weight)
            out[f"{prefix}fz"] = n(self.film.maps[-1].weight)
        out[f"{prefix}tg"], out[f"{prefix}tc"] = n(self.trunk_norm.weight), n(self.trunk_norm.bias)
        for j, blk in enumerate(self.res):
            out[f"{prefix}r{j}g"], out[f"{prefix}r{j}c"] = n(blk.norm.weight), n(blk.norm.bias)
            out[f"{prefix}r{j}w1"], out[f"{prefix}r{j}b1"] = n(blk.fc1.weight), n(blk.fc1.bias)
            out[f"{prefix}r{j}w2"], out[f"{prefix}r{j}b2"] = n(blk.fc2.weight), n(blk.fc2.bias)
        if self.hl_bins:                                                        # part 6: hv, hbv, ha, hba
            A, B = self.n_actions, self.hl_bins
            out[f"{prefix}hv"], out[f"{prefix}hbv"] = n(self.hv.weight), n(self.hv.bias)
            out[f"{prefix}ha"] = n(self.ha.weight).reshape(A, B, -1)
            out[f"{prefix}hba"] = n(self.ha.bias).reshape(A, B)
            return out
        out[f"{prefix}wv"], out[f"{prefix}bv"] = n(self.v.weight)[0], n(self.v.bias)[0]
        out[f"{prefix}wa"], out[f"{prefix}ba"] = n(self.a.weight), n(self.a.bias)
        return out

    def load_arrays(self, w: dict, prefix: str = "") -> None:
        def t(k: str) -> torch.Tensor:
            return torch.from_numpy(np.asarray(w[prefix + k], dtype=np.float32))
        with torch.no_grad():
            for i, (lin, norm) in enumerate(zip(self.enc, self.enc_norm)):
                lin.weight.copy_(t(f"w{i}"))
                lin.bias.copy_(t(f"b{i}"))
                norm.weight.copy_(t(f"g{i}"))
                norm.bias.copy_(t(f"c{i}"))
            self.gru.weight_ih_l0.copy_(t("gih"))
            self.gru.weight_hh_l0.copy_(t("ghh"))
            self.gru.bias_ih_l0.copy_(t("bih"))
            self.gru.bias_hh_l0.copy_(t("bhh"))
            self.trunk.weight.copy_(t(next((k for k in ("tw", "rtw", "mtw") if prefix + k in w), "tw")))
            self.trunk.bias.copy_(t("tb"))
            self.trunk_norm.weight.copy_(t("tg"))
            self.trunk_norm.bias.copy_(t("tc"))
            # 12-17 part 7: the file's residual blocks; blocks it does not have keep their start (no-ops)
            nf = res_count(w, prefix)
            if nf > len(self.res):
                raise SystemExit(f"r2d3: the weights have {nf} residual blocks, the net {len(self.res)}: give it "
                                 f"--res-blocks {nf} or more")
            for j, blk in enumerate(self.res[:nf]):
                blk.norm.weight.copy_(t(f"r{j}g"))
                blk.norm.bias.copy_(t(f"r{j}c"))
                blk.fc1.weight.copy_(t(f"r{j}w1"))
                blk.fc1.bias.copy_(t(f"r{j}b1"))
                blk.fc2.weight.copy_(t(f"r{j}w2"))
                blk.fc2.bias.copy_(t(f"r{j}b2"))
            # 12-17 part 8: the file's matchup vectors and their maps; a net with them grown from a file without
            # them keeps their start (zero maps: no change)
            ff = film_of(w) if prefix + "me" in w else None
            if ff is not None:
                f = self.film
                have = None if f is None else (f.at, f.nr, f.nv, int(f.emb.weight.shape[1]))
                if have != ff:
                    raise SystemExit(f"r2d3: the weights have matchup vectors {ff} (where, characters, variations, "
                                     f"width), the net {have}: give it --matchup-film {ff[3]}")
                f.emb.weight.copy_(t("me"))
                for i, m in enumerate(f.maps[:-1]):
                    m.weight.copy_(t(f"fe{i}"))
                f.maps[-1].weight.copy_(t("fz"))
            if self.hl_bins:
                self.hv.weight.copy_(t("hv"))
                self.hv.bias.copy_(t("hbv"))
                self.ha.weight.copy_(t("ha").reshape(-1, self.ha.weight.shape[1]))
                self.ha.bias.copy_(t("hba").reshape(-1))
                return
            self.v.weight.copy_(t("wv").view(1, -1))
            self.v.bias.copy_(t("bv").view(1))
            self.a.weight.copy_(t("wa"))
            self.a.bias.copy_(t("ba"))


class R2Ensemble(nn.Module):
    """k memory nets trained side by side. Acting uses their average; the
    learning target values with their minimum (as h6m's learner)."""

    def __init__(self, k: int, obs_size: int, n_actions: int, hidden: int, depth: int, core: int,
                 core_dropout: float = 0.0, aux_out: int = 0, hl_bins: int = 0, q_max: float = 15.0,
                 hl_sigma: float = 0.0, res_blocks: int = 0, film: tuple | None = None):
        super().__init__()
        self.shape = dict(obs_size=obs_size, n_actions=n_actions, hidden=hidden, depth=depth, core=core)
        self.hl = dict(bins=hl_bins, q_max=q_max, sigma=hl_sigma)
        self.film = tuple(int(v) for v in film) if film else None          # 12-17 part 8
        self.nets = nn.ModuleList(R2Net(obs_size, n_actions, hidden, depth, core, core_dropout, aux_out, hl_bins, q_max,
                                        res_blocks=res_blocks, film=self.film)
                                  for _ in range(k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # [k, batch, time, actions]
        return torch.stack([n(x)[0] for n in self.nets])

    def forward_z(self, x: torch.Tensor):                       # Q [k, batch, time, actions], z [k, batch, time, hidden]
        out = [n.forward_z(x) for n in self.nets]
        return torch.stack([o[0] for o in out]), torch.stack([o[2] for o in out])

    def forward_all(self, x: torch.Tensor):
        """Q [k, batch, time, actions], z [k, batch, time, hidden], logits [k, batch, time, actions, bins] or None."""
        out = [n.forward_zl(x) for n in self.nets]
        lg = None if out[0][3] is None else torch.stack([o[3] for o in out])
        return torch.stack([o[0] for o in out]), torch.stack([o[2] for o in out]), lg

    def encode(self, x: torch.Tensor) -> torch.Tensor:          # [k, batch, time, hidden]
        return torch.stack([n.encode(x) for n in self.nets])

    def export(self, tau: float) -> dict[str, np.ndarray]:
        out = {"kind": np.array("r2d3"), "ensemble": np.array(len(self.nets)), "tau": np.array(float(tau)),
               "core": np.array(self.shape["core"]), "hidden": np.array(self.shape["hidden"])}
        if self.hl["bins"]:                                         # part 6: the histograms' support
            out.update(hl_centers=hl_support(self.hl["bins"], self.hl["q_max"])[1],
                       hl_qmax=np.array(float(self.hl["q_max"])), hl_sigma=np.array(float(self.hl["sigma"])))
        if self.film:                                                       # part 8: where his one-hots are
            out["film_at"] = np.array(self.film[:3], dtype=np.int64)
        for i, n in enumerate(self.nets):
            out.update(n.export(f"n{i}_"))
        return out


def aux_index(n_actions: int, extra: bool) -> list[int]:
    """12-16 (BOLT_ONS part 3): which inputs of the next decision's state the side head predicts. The scalars (life,
    meter, stamina, distance, heights, the wall, speeds), both fighters' blocks (move kind, sub-move, phase, flags,
    time in the move) and, with the extra block, his move (hit height, frame data, how far in) and the bot's own
    move. Not the last-move one-hot or who the opponent is (known, or fixed for the fight)."""
    from mkx.features import N_MINE, N_MOVE, N_SCALAR, PER_FIGHTER
    base = N_SCALAR + 2 * PER_FIGHTER
    idx = list(range(base))
    if extra:
        s = base + n_actions
        idx += list(range(s, s + N_MOVE + N_MINE))
    return idx


def grow_inputs(w: dict, n_in: int) -> dict:
    """12-16 (docs/BOLT_ONS.md part 4): a weights file's nets widened to n_in inputs: the first layers get zero
    weights on the inputs added after theirs (the habit block), so the nets give the same values as the file's
    until training moves them. A file as wide as n_in comes back as it is."""
    keys = [k for k in w if k.startswith("n") and k.endswith("_w0") and k[1:-3].isdigit()]
    have = {int(w[k].shape[1]) for k in keys}
    if have == {n_in}:
        return w
    if len(have) != 1 or min(have) > n_in or n_in - min(have) != N_HABIT:
        raise SystemExit(f"r2d3: the --init file's nets are {sorted(have)} inputs wide, the learner's {n_in}: only "
                         f"the habit block ({N_HABIT}) can be added")
    out = dict(w)
    for k in keys:
        a = np.asarray(w[k], dtype=np.float32)
        out[k] = np.concatenate([a, np.zeros((a.shape[0], n_in - a.shape[1]), np.float32)], axis=1)
    print(f"r2d3: the --init file's nets widened from {min(have)} to {n_in} inputs (zero weights on the habit "
          f"block)", flush=True)
    return out


class Teacher:
    """The brain the pull holds the learner near, as the bot used it: the
    average of its nets. Either h6m's file (an ensemble of dueling MLPs, one
    state at a time: q) or, 12-16 (docs/BOLT_ONS.md part 2's first step), a
    frozen snapshot of the learner's own kind (an r2d3 file: run over the same
    stretches as the learner, its memory starting empty at each stretch's
    start like the learner's own: q_seq)."""

    def __init__(self, path: str, obs_size: int, n_actions: int, dev: torch.device):
        w = dict(np.load(path))
        k = int(w["ensemble"])
        hidden, depth = w["n0_w0"].shape[0], 0
        while f"n0_w{depth}" in w:
            depth += 1
        n_in = int(w["n0_w0"].shape[1])
        hl_bins = int(np.asarray(w["hl_centers"]).shape[0]) if "hl_centers" in w else 0     # 12-17 part 6
        n_moves = int(w["n0_ha"].shape[0] if hl_bins else w["n0_wa"].shape[0])
        if n_in not in (obs_size, obs_size - N_HABIT) or n_moves != n_actions:
            raise SystemExit(f"distill: {path} is {w['n0_w0'].shape[1]} inputs / {n_moves} moves, "
                             f"the learner {obs_size} / {n_actions}")
        # 12-16 (part 4): a teacher without the habit block (the learner's --habits) sees the inputs before it
        self.n_in = n_in
        obs_size = n_in
        self.path = path
        self.recurrent = "kind" in w and str(w["kind"]) == "r2d3"
        if self.recurrent:
            self.ens = R2Ensemble(k, obs_size, n_actions, hidden, depth, int(w["core"]), hl_bins=hl_bins,
                                  q_max=float(w["hl_qmax"]) if hl_bins else 15.0,
                                  res_blocks=res_count(w, "n0_"), film=film_of(w)).to(dev)
            for i, n in enumerate(self.ens.nets):
                n.load_arrays(w, f"n{i}_")
            self.ens.eval()
            for p in self.ens.parameters():
                p.requires_grad_(False)
            return
        self.nets = []
        for i in range(k):
            q = QNet(obs_size, n_actions, hidden, depth)
            q.load_arrays(w, f"n{i}_")
            self.nets.append(q.to(dev).eval())

    @torch.no_grad()
    def q(self, x: torch.Tensor) -> torch.Tensor:             # [n, obs] -> [n, actions]
        x = x[..., :self.n_in]
        out = self.nets[0](x)
        for n in self.nets[1:]:
            out = out + n(x)
        return out / len(self.nets)

    @torch.no_grad()
    def q_seq(self, x: torch.Tensor) -> torch.Tensor:         # [batch, time, obs] -> [batch, time, actions]
        return self.ens(x[..., :self.n_in]).mean(dim=0)


def make_optimizer(net: nn.Module, lr: float, weight_decay: float = 0.0) -> torch.optim.Optimizer:
    """Adam; 12-17 (docs/BOLT_ONS.md part 7) with weight_decay > 0 AdamW, its decay on the weight matrices only: not
    the memory core's (decay there would shorten the memory), the biases or the LayerNorms."""
    if weight_decay <= 0:
        return torch.optim.Adam(net.parameters(), lr=lr)
    decay = [p for nm, p in net.named_parameters() if p.dim() >= 2 and "gru" not in nm.split(".")]
    ids = {id(p) for p in decay}
    rest = [p for p in net.parameters() if id(p) not in ids]
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": rest, "weight_decay": 0.0}], lr=lr)


# -- the update ----------------------------------------------------------------

def run_tag(name: str) -> str:
    """The tag in a run folder's name <MMDD_HHMMSS>_<tag>_s<slot> ('' when it has none)."""
    p = name.split("_")
    return "_".join(p[2:-1]) if len(p) >= 4 and p[-1][:1] == "s" and p[-1][1:].isdigit() else ""


def soft_value(q_sel: torch.Tensor, q_val: torch.Tensor, mask: torch.Tensor, tau: float) -> torch.Tensor:
    """The value of a state for the bot that picks among `mask` with
    probabilities softmax(q_sel / tau), valued by q_val; tau = 0: the best
    move by q_sel (Double DQN). [..., actions] -> [...]"""
    mask = mask | ~mask.any(dim=-1, keepdim=True)
    if tau > 0:
        pi = torch.softmax((q_sel / tau).masked_fill(~mask, float("-inf")), dim=-1)
        return (pi * q_val).sum(dim=-1)
    best = q_sel.masked_fill(~mask, float("-inf")).argmax(dim=-1, keepdim=True)
    return q_val.gather(-1, best).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="data/runs,data/human_runs")
    ap.add_argument("--out", default="weights/hellfire_v2/latest.npz")
    ap.add_argument("--character", default="")
    ap.add_argument("--variation", default="")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--core", type=int, default=512, help="the memory core's size (GRU units)")
    ap.add_argument("--core-dropout", type=float, default=0.0,
                    help="12-12: dropout on the memory core's output before the join, training only (0 = none)")
    ap.add_argument("--ensemble", type=int, default=2)
    ap.add_argument("--tau", type=float, default=0.02,
                    help="probability picks: the bot draws among the moves it may play with "
                         "probabilities softmax(Q / tau); 0 = always the best (h6m). 12-12, h6m's values on "
                         "recorded decisions (31k, online and level 19): 0.02 = the best move 75-81%% of the "
                         "time, about 2 moves in play, 0.006-0.007 Q given up a decision; 0.05 = 51-56%%, "
                         "5 moves, 0.032; 0.01 = 87-91%%, 1.4 moves, 0.0015")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64, help="stretches per update")
    ap.add_argument("--burn", type=int, default=20, help="decisions before the learning ones (memory warm-up)")
    ap.add_argument("--learn", type=int, default=40, help="learning decisions per stretch")
    ap.add_argument("--nstep", type=int, default=5)
    ap.add_argument("--gamma-frame", type=float, default=0.996)
    ap.add_argument("--reward-scale", type=float, default=10.0)
    ap.add_argument("--q-max", type=float, default=15.0)
    ap.add_argument("--target-tau", type=float, default=0.005, help="Polyak rate of the target nets")
    ap.add_argument("--reuse", type=float, default=128.0,
                    help="update budget: each decision is a learning row this many times on average")
    ap.add_argument("--capacity", type=int, default=12_000_000, help="tape size in rows")
    ap.add_argument("--recent-frac", type=float, default=0.25)
    ap.add_argument("--recent", type=int, default=20_000)
    ap.add_argument("--demo-frac", type=float, default=0.25)
    ap.add_argument("--margin", type=float, default=0.8)
    ap.add_argument("--lambda-demo", type=float, default=1.0)
    ap.add_argument("--online-frac", type=float, default=0.0)
    ap.add_argument("--online-since", default="")
    ap.add_argument("--since", default="")
    ap.add_argument("--skip-clones", action="store_true")
    ap.add_argument("--skip-runs", default="")
    ap.add_argument("--skip-tags", default="",
                    help="comma-separated run tags left out (<MMDD_HHMMSS>_<tag>_s<slot>), e.g. b1: 12-17 the Bo' "
                         "Rai Cho exploiter's fights taught far spears (blocked 85%%, punished 1%%)")
    ap.add_argument("--stale-moves", default="")
    ap.add_argument("--extra-features", action="store_true")
    ap.add_argument("--habits", action="store_true",
                    help="12-16 (docs/BOLT_ONS.md part 4): the habit block (mkx/features.py HabitTracker), his running "
                         "counts this round and this match, after the other inputs; a --init file without them gets "
                         "zero weights on them (it plays as before until it learns them)")
    ap.add_argument("--masked-targets", action="store_true")
    ap.add_argument("--distill", default="",
                    help="the brain whose values the learner is pulled toward: h6m's file, or (12-16, "
                         "docs/BOLT_ONS.md part 2) a frozen snapshot of the learner's own kind (an r2d3 file)")
    ap.add_argument("--distill-only", type=int, default=20_000,
                    help="updates fitting the old brain's values before any TD")
    ap.add_argument("--distill-fade", type=int, default=100_000,
                    help="updates over which the pull toward the old brain fades to 0 after that")
    ap.add_argument("--distill-weight", type=float, default=1.0)
    ap.add_argument("--distill-floor", type=float, default=0.0,
                    help="the pull toward the old brain never fades below this weight. 12-12: with 0 (the pull "
                         "gone at 120,000 updates) the picks drifted to moves rare in the recorded data (spear, "
                         "f1, f3, jumps: nothing else holds their values) and p10 fell from 91%% to 77.5%% of rounds")
    ap.add_argument("--aux-weight", type=float, default=0.0,
                    help="12-16 (docs/BOLT_ONS.md part 3): weight of the side head's loss, which predicts the next "
                         "decision's state (the target nets' encoding of it, its inputs from aux_index and the two "
                         "life changes) for training only; 0 = no side head (the play net is the same either way)")
    ap.add_argument("--aux-ramp", type=int, default=20_000,
                    help="updates over which --aux-weight ramps up from 0, from this start")
    ap.add_argument("--hl-bins", type=int, default=0,
                    help="12-17 (docs/BOLT_ONS.md part 6): each move's value as a histogram of this many bins on "
                         "[-q-max, q-max], trained with cross-entropy against HL-Gauss targets (Farebrother et al. "
                         "2024); the picks use its mean. A scalar --init file's heads become histogram heads that "
                         "give its values. 0 = one number a move (as before)")
    ap.add_argument("--hl-sigma", type=float, default=0.75,
                    help="the HL-Gauss targets' width, in bins (the paper's 0.75)")
    ap.add_argument("--res-blocks", type=int, default=0,
                    help="12-17 (docs/BOLT_ONS.md part 7): residual blocks on the value head's input (the LayerNorm "
                         "first, a skip path around each: BRO, Nauman et al. 2024). A new block starts as a no-op "
                         "(its output layer at zero), so a net grown from an --init file without it gives that "
                         "file's values until training moves it. 0 = none (as before)")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="12-17 (part 7): AdamW's decoupled weight decay on the weight matrices, not the memory "
                         "core's (it would shorten the memory), the biases or the LayerNorms; 0 = Adam as before")
    ap.add_argument("--matchup-film", type=int, default=0,
                    help="12-17 (docs/BOLT_ONS.md part 8): a learned vector this wide for each opponent (character "
                         "x variation, from the extra block's one-hots) that scales and shifts every layer (FiLM). "
                         "Its maps start at zero, so a net grown from an --init file without them gives that file's "
                         "values until training moves them. Needs --extra-features. 0 = none (as before)")
    ap.add_argument("--start-updates", type=int, default=0,
                    help="count updates from here: a restart from --init keeps its place in the first pass, the "
                         "distillation schedule and the update budget (-1: the step stored in the --init file)")
    ap.add_argument("--no-catchup", action="store_true",
                    help="12-14: no first pass. The update budget counts only decisions added after the first "
                         "load, so a restart (or a new --reuse) trains the new fights at the new rate and does not "
                         "go over the old ones again")
    ap.add_argument("--init", default="", help="start from these weights (an r2d3 file)")
    ap.add_argument("--workers", type=int, default=0, help="processes for the first load (0 = CPUs - 1)")
    ap.add_argument("--settled", type=float, default=900.0,
                    help="a run whose newest file is older than this (s) is finished: loaded whole")
    ap.add_argument("--max-runs", type=int, default=0, help="tests: load at most this many runs")
    ap.add_argument("--max-updates", type=int, default=0)
    ap.add_argument("--once", action="store_true", help="train through the budget once, publish, exit")
    ap.add_argument("--export-every", type=float, default=300.0, help="seconds")
    ap.add_argument("--stop-after", type=float, default=0.0, help="minutes")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    roots = [Path(r) for r in args.runs.split(",") if r]
    out = Path(args.out)
    log_path = out.parent / "learner_log.jsonl"
    stop_file = Path("STOP_LEARNER_V2")
    stop_file.unlink(missing_ok=True)
    skip_runs = {s.strip() for s in args.skip_runs.split(",") if s.strip()}
    skip_tags = {s.strip() for s in args.skip_tags.split(",") if s.strip()}
    stale_moves = json.loads(Path(args.stale_moves).read_text()) if args.stale_moves else {}
    t0 = time.time()

    finders = {root: RunFinder(root) for root in roots}    # 12-12: not a glob of every run each poll
    found = [r for root in roots for r in finders[root]()]
    if not found:
        raise SystemExit("no runs")
    newest = read_meta(found[-1]) or {}
    character = args.character or newest["me"]
    variation = args.variation or newest.get("variation") or None
    macros = [m.name for m in action_set(character, variation)]
    A = len(macros)
    mask_for = (character, variation) if args.masked_targets else None
    print(f"r2d3: {character} ({variation}), {A} moves; {json.dumps(vars(args))}", flush=True)

    def wanted(run: Path) -> tuple[bool, str, int]:
        """Should this run be loaded, why not, and as which kind."""
        if run.name in skip_runs:
            return False, "held out", 0
        if skip_tags and run_tag(run.name) in skip_tags:
            return False, "tag left out", 0
        meta = read_meta(run) or {}
        human = meta.get("bot") == "human"
        if args.skip_clones and not human and is_clone_run(meta):
            return False, "a clone fight", 0
        if args.since and not human and run.name[:len(args.since)] < args.since:
            return False, f"before --since {args.since}", 0
        if (args.online_since and meta.get("online") and not human
                and run.name[:len(args.online_since)] < args.online_since):
            return False, f"online before {args.online_since}", 0
        if same_character(meta.get("me", ""), character) is False:
            return False, f"{meta.get('me')} is not {character}", 0
        if variation and meta.get("variation") != variation:
            return False, f"variation {meta.get('variation')}", 0
        kind = KIND_DEMO if human else KIND_ONLINE if (meta.get("online") and args.online_frac > 0) else KIND_PLAY
        return True, "", kind

    def stale_for(run: Path, meta: dict) -> set | None:
        if not stale_moves or meta.get("bot") == "human":
            return None
        return {m for m, s in stale_moves.items() if run.name[:len(s)] < s}

    def newest_mtime(run: Path) -> float:
        return max((p.stat().st_mtime for p in run.iterdir()), default=0.0)

    # -- first load: every finished run, whole, in worker processes ----------
    tape: Tape | None = None
    obs_size = None
    seen: set[Path] = set()
    kinds: dict[Path, int] = {}
    live: dict[Path, RunLoader] = {}
    now = time.time()
    jobs, n_skipped = [], collections.Counter()
    for run in found:
        ok, why, kind = wanted(run)
        seen.add(run)
        if not ok:
            n_skipped[why.split(" ")[0] if why else "?"] += 1
            continue
        kinds[run] = kind
        meta = read_meta(run) or {}
        if now - newest_mtime(run) < args.settled:       # still being written: followed below
            try:
                live[run] = RunLoader(run, macros, extra=args.extra_features, mask_for=mask_for,
                                      stale=stale_for(run, meta), habits=args.habits)
            except ValueError as e:
                print(f"r2d3: skipping {e}", flush=True)
            continue
        jobs.append((str(run), macros, args.extra_features, mask_for, stale_for(run, meta),
                     args.nstep, args.gamma_frame, args.reward_scale, args.habits))
    if args.max_runs:
        jobs = jobs[-args.max_runs:]
    print(f"r2d3: {len(jobs)} finished runs to load, skipped {dict(n_skipped)}", flush=True)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    workers = args.workers or max(1, cpus - 1)        # the CPUs this job may use, not the node's
    loaded, failed, dead = 0, 0, 0
    pending: list = []

    def take(run: str, rows: dict | None, info) -> None:
        nonlocal tape, obs_size, loaded, failed, dead
        if rows is None:
            failed += 1
            return
        if tape is None:
            obs_size = rows["obs"].shape[1]
            tape = Tape(args.capacity, obs_size, A)
        tape.add(rows, kinds[Path(run)])
        loaded += 1
        dead += bool(info)

    t_load = time.time()
    if workers > 1 and len(jobs) > 1:
        # fork where there is one (Linux: Hamilton), before torch touches the GPU (the device is
        # chosen after the load), so the processes start at once without importing anything
        method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        print(f"r2d3: {workers} loading processes ({method})", flush=True)
        ctx = mp.get_context(method)
        with ctx.Pool(workers) as pool:
            for i, res in enumerate(pool.imap(_load_job, jobs, chunksize=4)):   # imap: the runs' order
                take(*res)
                if (i + 1) % 500 == 0:
                    print(f"r2d3: loaded {i + 1}/{len(jobs)} runs, {tape.decisions if tape else 0} decisions, "
                          f"{time.time() - t_load:.0f} s", flush=True)
    else:
        for i, job in enumerate(jobs):
            take(*_load_job(job))
    if tape is None:
        raise SystemExit("nothing loaded")
    print(f"r2d3: first load done in {time.time() - t_load:.0f} s: {loaded} runs ({failed} without decisions, "
          f"{dead} with a dead fight left out), {tape.decisions} decisions, by kind "
          f"{dict(zip(KIND_NAMES, tape.by_kind))}, {tape.w} rows", flush=True)

    # -- nets ------------------------------------------------------------------
    torch.set_num_threads(args.threads)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.manual_seed(args.seed)
    shape = (args.ensemble, obs_size, A, args.hidden, args.depth, args.core)
    aux_idx = aux_index(A, args.extra_features) if args.aux_weight > 0 else []
    aux_out = len(aux_idx) + 2 if aux_idx else 0                    # + the two life changes
    aux_idx_t = torch.tensor(aux_idx, dtype=torch.long, device=dev)
    hl_sig = args.hl_sigma * 2 * args.q_max / args.hl_bins if args.hl_bins > 0 else 0.0    # in value units
    hl = dict(hl_bins=max(0, args.hl_bins), q_max=args.q_max, hl_sigma=hl_sig)
    hl_edges = torch.from_numpy(hl_support(args.hl_bins, args.q_max)[0]).to(dev) if args.hl_bins > 0 else None
    if args.matchup_film > 0 and not args.extra_features:
        raise SystemExit("r2d3: --matchup-film reads the opponent from the extra block: give --extra-features")
    film = (film_offset(A), N_ROSTER, N_VAR, args.matchup_film) if args.matchup_film > 0 else None    # part 8
    net = R2Ensemble(*shape, core_dropout=args.core_dropout, aux_out=aux_out, res_blocks=args.res_blocks,
                     film=film, **hl).to(dev)
    target = R2Ensemble(*shape, core_dropout=args.core_dropout, aux_out=aux_out, res_blocks=args.res_blocks,
                        film=film, **hl).to(dev).eval()                     # never drop
    w0 = dict(np.load(args.init)) if args.init else {}
    if args.init:
        w0 = hl_init(grow_inputs(w0, obs_size), max(0, args.hl_bins), args.q_max, hl_sig)
        for i, n in enumerate(net.nets):
            n.load_arrays(w0, f"n{i}_")
        print(f"r2d3: started from {args.init} (its step {int(w0['step']) if 'step' in w0 else '?'})", flush=True)
    target.load_state_dict(net.state_dict())
    teacher = Teacher(args.distill, obs_size, A, dev) if args.distill else None
    compat = torch.zeros(A, A, dtype=torch.bool)
    for j, name in enumerate(macros):
        st = STARTER.get(name)
        if st in macros:
            compat[macros.index(st), j] = True
    compat = compat.to(dev)
    opt = make_optimizer(net, args.lr, args.weight_decay)
    print(f"r2d3: on {dev}: obs {obs_size}, {A} moves, {sum(p.numel() for p in net.parameters())} weights "
          f"({args.ensemble} nets of {args.hidden} wide, core {args.core}, core dropout {args.core_dropout:g}"
          + (f", value histograms of {args.hl_bins} bins, targets {args.hl_sigma:g} bin wide" if args.hl_bins > 0
             else "")
          + (f", {args.res_blocks} residual blocks" if args.res_blocks > 0 else "")
          + (f", weight decay {args.weight_decay:g}" if args.weight_decay > 0 else "")
          + (f", matchup vectors {args.matchup_film} wide" if film else "")
          + f"); teacher {args.distill or 'none'}", flush=True)

    updates = args.start_updates if args.start_updates >= 0 else int(w0.get("step", 0))
    aux_from = updates                                              # the side head's ramp starts here
    ema: dict[str, float] = {}
    distill_end = args.distill_only + args.distill_fade if teacher is not None else 0
    t_export = time.time()

    def lam() -> float:
        if teacher is None:
            return 0.0
        if updates < args.distill_only:
            return args.distill_weight
        return max(args.distill_floor,
                   args.distill_weight * max(0.0, 1.0 - (updates - args.distill_only) / max(1, args.distill_fade)))

    def note(k: str, v: float) -> None:
        ema[k] = v if k not in ema else 0.99 * ema[k] + 0.01 * v

    def publish() -> None:
        w = net.export(args.tau)
        w["step"] = np.array(updates)
        w["features"] = np.array(VERSION_HABITS if args.habits else VERSION_EXTRA if args.extra_features
                                 else FEATURE_VERSION)
        w["macros"] = np.array(json.dumps(macros))
        save_atomic(out, w)
        rec = {"t": round(time.time() - t0, 1), "updates": updates, "first_pass": catchup, "decisions": tape.decisions,
               "added": tape.added, "by_kind": dict(zip(KIND_NAMES, tape.by_kind)), "rows": tape.w,
               "live_runs": len(live), "lambda_distill": round(lam(), 4),
               **{k: round(v, 5) for k, v in ema.items()}}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"r2d3: {rec}", flush=True)

    # the first pass works through everything already recorded; the newest fights get their share only
    # after it (during it the newest hour of copy fights would be used about 5x as hard as the rest)
    if args.no_catchup:
        # 12-14: the budget starts at this load (v2r had used about 3% of its GPU under reuse 128)
        catchup, budget_base, update_base = updates, tape.added, updates
        print(f"r2d3: no first pass (--no-catchup): counting from update {updates} and decision {tape.added}, "
              f"{args.reuse / (args.batch * args.learn):.3f} updates a new decision (reuse {args.reuse:g})",
              flush=True)
    else:
        catchup = int(args.reuse * tape.added / (args.batch * args.learn))
        budget_base, update_base = 0, 0
        print(f"r2d3: first pass {catchup} updates (reuse {args.reuse:g} on {tape.added} decisions), then "
              f"{args.reuse / (args.batch * args.learn):.3f} updates a new decision", flush=True)

    def update() -> None:
        nonlocal updates
        anchors = tape.anchors(args.batch, rng, args.recent_frac if updates >= catchup else 0.0, args.recent,
                               args.demo_frac, args.online_frac)
        if len(anchors) == 0:
            return
        b = tape.windows(anchors, args.burn, args.learn, args.nstep)
        obs = torch.from_numpy(b["obs"]).to(dev, non_blocking=True)
        act = torch.from_numpy(b["act"]).to(dev)
        lm = torch.from_numpy(b["learn"]).to(dev)
        if not bool(lm.any()):
            return
        ls = None
        if aux_out or args.hl_bins > 0:
            qs, zs, ls = net.forward_all(obs)                       # [k, B, T, A], [k, B, T, hidden], logits
        else:
            qs = net(obs)                                           # [k, B, T, A]
        sel = act.view(1, *act.shape, 1).expand(qs.shape[0], -1, -1, 1)
        q_a = qs.gather(3, sel).squeeze(3)                           # [k, B, T]
        lam_d = lam()
        td_on = teacher is None or updates >= args.distill_only
        loss = torch.zeros((), device=dev)
        if td_on:
            with torch.no_grad():
                G = torch.from_numpy(b["G"]).to(dev)
                D = torch.from_numpy(b["D"]).to(dev)
                u = torch.from_numpy(b["u"]).to(dev)
                mask = torch.from_numpy(b["mask"].view(np.uint8)).to(dev)
                uu = u.unsqueeze(-1).expand(-1, -1, A)
                q_sel = qs.detach().mean(dim=0).gather(1, uu)            # online nets at the bootstrap rows
                q_val = target(obs).min(dim=0).values.gather(1, uu)      # target nets' minimum there
                v = soft_value(q_sel, q_val, mask.gather(1, uu).bool(), args.tau)
                y = (G + D * v).clamp(-args.q_max, args.q_max)
            if ls is not None:
                # 12-17 (part 6): the taken move's histogram against the HL-Gauss histogram of y (cross-entropy);
                # "td" stays the old measure of the mean's error, for the trend
                la = ls[:, lm]                                       # [k, n, A, bins]
                ia = act[lm].view(1, -1, 1, 1).expand(la.shape[0], -1, 1, la.shape[-1])
                lt = F.log_softmax(la.gather(2, ia).squeeze(2), dim=-1)     # [k, n, bins]
                with torch.no_grad():
                    tgt = hl_target(y[lm], hl_edges, hl_sig)          # [n, bins]
                ce = -(tgt.unsqueeze(0) * lt).sum(dim=-1).mean()
                loss = loss + ce
                note("hl_ce", ce.item())
                with torch.no_grad():
                    td = F.smooth_l1_loss(q_a[:, lm], y[lm].unsqueeze(0).expand(qs.shape[0], -1))
            else:
                td = F.smooth_l1_loss(q_a[:, lm], y[lm].unsqueeze(0).expand(qs.shape[0], -1))
                loss = loss + td
            note("td", td.item())
            dm = torch.from_numpy(b["demo"]).to(dev) & lm
            if bool(dm.any()):
                qd = qs[:, dm]                                       # [k, n, A]
                ad = act[dm]
                margins = torch.full_like(qd, args.margin).scatter_(2, ad.view(1, -1, 1).expand(qd.shape[0], -1, 1), 0.0)
                margins.masked_fill_(compat[ad].unsqueeze(0), -1e4)
                je = (qd + margins).max(dim=2).values - q_a[:, dm]
                loss = loss + args.lambda_demo * je.mean()
                note("demo_margin", je.mean().item())
        if lam_d > 0:
            tq = teacher.q_seq(obs)[lm] if teacher.recurrent else teacher.q(obs[lm])   # [n, A]
            dl = ((qs[:, lm] - tq.unsqueeze(0)) ** 2).mean()
            loss = loss + lam_d * dl
            note("distill", dl.item())
            with torch.no_grad():
                note("teacher_top1", (qs[:, lm].mean(0).argmax(-1) == tq.argmax(-1)).float().mean().item())
        lam_x = args.aux_weight * min(1.0, (updates - aux_from) / max(1, args.aux_ramp)) if aux_out else 0.0
        if lam_x > 0:
            cur, nxt = obs[:, :-1], obs[:, 1:]
            dlife = nxt[..., :2] - cur[..., :2]                     # the life changes to the next decision
            am = lm[:, :-1] & (dlife.max(dim=-1).values < 0.2)     # learning rows (their next row is in the
            if bool(am.any()):                                     # stretch: it bootstraps there), not across
                with torch.no_grad():                              # a round start
                    te = target.encode(nxt)[:, am]                  # [k, n, hidden]
                    y = torch.cat([nxt[..., aux_idx_t], dlife * 10.0], dim=-1)[am]      # [n, aux_out]
                a1 = F.one_hot(act[:, :-1], A).to(zs.dtype)[am]     # [n, A]
                xin = torch.cat([zs[:, :, :-1][:, am], a1.unsqueeze(0).expand(zs.shape[0], -1, -1)], dim=-1)
                out = torch.stack([n.aux(xin[i]) for i, n in enumerate(net.nets)])   # [k, n, hidden + aux_out]
                hd = te.shape[-1]
                lat = (1.0 - F.cosine_similarity(out[..., :hd], te, dim=-1)).mean()
                ob = F.mse_loss(out[..., hd:], y.unsqueeze(0).expand(out.shape[0], -1, -1))
                loss = loss + lam_x * (lat + ob)
                note("aux_lat", lat.item())
                note("aux_obs", ob.item())
                note("lambda_aux", lam_x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        with torch.no_grad():
            if teacher is not None and updates + 1 == args.distill_only:
                target.load_state_dict(net.state_dict())             # TD starts from the fitted net
            else:
                for p, tp in zip(net.parameters(), target.parameters()):
                    tp.lerp_(p, args.target_tau)
            qm = qs.detach()[:, lm].mean(0)                         # [n, A]
            note("q", q_a.detach()[:, lm].mean().item())
            if args.tau > 0:
                pm = torch.from_numpy(b["mask"]).to(dev)[lm]
                pm = pm | ~pm.any(-1, keepdim=True)
                pi = torch.softmax((qm / args.tau).masked_fill(~pm, float("-inf")), -1)
                note("p_top", pi.max(-1).values.mean().item())           # how sure the picks are
                note("p_taken", pi.gather(1, act[lm].view(-1, 1)).mean().item())
        updates += 1

    # -- train, following new runs -------------------------------------------
    t_poll = 0.0
    while True:
        if time.time() - t_poll > 30:
            t_poll = time.time()
            for root in roots:
                for run in finders[root]():
                    if run not in seen:
                        seen.add(run)
                        ok, why, kind = wanted(run)
                        if not ok:
                            continue
                        kinds[run] = kind
                        try:
                            meta = read_meta(run) or {}
                            live[run] = RunLoader(run, macros, extra=args.extra_features, mask_for=mask_for,
                                                  stale=stale_for(run, meta), habits=args.habits)
                        except ValueError as e:
                            print(f"r2d3: skipping {e}", flush=True)
            for run in list(live):
                ld = live[run]
                t = ld.poll()
                if t is not None:
                    tape.add(block_rows(t, args.nstep, args.gamma_frame, args.reward_scale, A), kinds[run])
                elif time.time() - newest_mtime(run) > args.settled:
                    del live[run]                            # finished and read to the end
        budget = int(args.reuse * (tape.added - budget_base) / (args.batch * args.learn)) - (updates - update_base)
        if args.max_updates:
            budget = min(budget, args.max_updates - updates)
        if budget <= 0:
            if args.once or (args.max_updates and updates >= args.max_updates):
                break
            time.sleep(1.0)
        for _ in range(min(budget, 100)):
            update()
        if time.time() - t_export >= args.export_every:
            t_export = time.time()
            publish()
        if args.stop_after and time.time() - t0 > args.stop_after * 60:
            break
        if stop_file.exists():
            stop_file.unlink(missing_ok=True)
            break
    publish()
    print(f"r2d3: done, {updates} updates on {tape.decisions} decisions -> {out}", flush=True)


if __name__ == "__main__":
    main()
