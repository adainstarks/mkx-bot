"""Brain v2's data side (12-12, mkx/r2d3.py): recorded runs as tape rows, and the
tape the learner samples stretches of fights from. No torch here, so the
processes that load runs in parallel start light."""
from __future__ import annotations

import collections
from pathlib import Path

import numpy as np

from .dataset import RunLoader

KIND_PLAY, KIND_DEMO, KIND_ONLINE = 0, 1, 2
KIND_NAMES = ("play", "demo", "online")


def block_rows(t: dict[str, np.ndarray], n: int, gamma: float, scale: float, n_actions: int) -> dict:
    """One poll of a run (RunLoader.poll: obs, action, reward, frames,
    next_obs, cut[, next_mask]) as tape rows: each decision's state, and after
    a decision whose successor was left out (cut) or the last one, the state
    it ended in as a bootstrap-only row (action -1). Per decision row: the
    n-step return G (rewards x scale, discounted per frame), its discount D
    and M, how many rows ahead the state it bootstraps from is; exactly the
    learner's NStep (ret, disc, next_obs)."""
    m = len(t["action"])
    cut = t["cut"]
    has_mask = "next_mask" in t
    pad = cut.copy()
    pad[m - 1] = True
    L = m + int(pad.sum())
    obs = np.empty((L, t["obs"].shape[1]), dtype=np.float16)
    mask = np.ones((L, n_actions), dtype=bool)
    act = np.full(L, -1, dtype=np.int16)
    rew = np.zeros(L, dtype=np.float64)
    frm = np.zeros(L, dtype=np.float64)
    r = 0
    prev_mask = None                     # the moves allowed on this decision's state, when known
    for i in range(m):
        obs[r] = t["obs"][i]
        if prev_mask is not None:
            mask[r] = prev_mask
        act[r] = t["action"][i]
        rew[r] = t["reward"][i]
        frm[r] = t["frames"][i]
        r += 1
        nm = t["next_mask"][i] if has_mask else None
        if pad[i]:
            obs[r] = t["next_obs"][i]
            if nm is not None:
                mask[r] = nm
            r += 1
            prev_mask = None             # the next decision's state is not this row
        else:
            prev_mask = nm
    assert r == L
    G = np.zeros(L, dtype=np.float32)
    D = np.zeros(L, dtype=np.float32)
    M = np.zeros(L, dtype=np.int8)
    for s in range(L):
        if act[s] < 0:
            continue
        ret, el = 0.0, 0.0
        for j in range(n):
            ret += (gamma ** el) * rew[s + j] * scale
            el += frm[s + j]
            if act[s + j + 1] < 0 or j == n - 1:
                break
        G[s], D[s], M[s] = ret, gamma ** el, j + 1
    return {"obs": obs, "mask": np.packbits(mask, axis=1), "act": act, "G": G, "D": D, "M": M}


def _load_job(job: tuple):
    """Worker: one finished run, whole, as tape rows."""
    run, macros, extra, mask_for, stale, n, gamma, scale, *more = job
    habits = bool(more[0]) if more else False           # 12-16 BOLT_ONS part 4 (r2d3.py --habits)
    try:
        ld = RunLoader(Path(run), macros, extra=extra, mask_for=mask_for, stale=stale, habits=habits)
        t = ld.poll()
    except Exception as e:                       # noqa: BLE001 - a broken run is skipped, not fatal
        return run, None, f"{type(e).__name__}: {e}"
    if t is None:
        return run, None, "no decisions"
    return run, block_rows(t, n, gamma, scale, len(macros)), ld.dead


class Tape:
    """Every decision in one set of arrays, in blocks (one block = one poll of
    one run, normally the whole run), each ending with its bootstrap row. A
    full tape wraps and overwrites its oldest blocks."""

    def __init__(self, cap: int, obs_size: int, n_actions: int):
        self.cap, self.n_actions = cap, n_actions
        self.obs = np.zeros((cap, obs_size), dtype=np.float16)
        self.mask = np.full((cap, (n_actions + 7) // 8), 255, dtype=np.uint8)
        self.act = np.full(cap, -1, dtype=np.int16)
        self.G = np.zeros(cap, dtype=np.float32)
        self.D = np.zeros(cap, dtype=np.float32)
        self.M = np.zeros(cap, dtype=np.int8)
        self.kind = np.zeros(cap, dtype=np.uint8)
        self.bs = np.zeros(cap, dtype=np.int64)          # per row: its block's first row
        self.be = np.zeros(cap, dtype=np.int64)          # ... and one past its last
        self.blocks: collections.deque = collections.deque()   # [start, end, kind], oldest first
        self.w = 0                 # next row to write
        self.wrapped = False       # has the tape gone round once (writes overwrite old blocks)
        self.filled = 0            # rows [0, filled) have been written at least once
        self.added = 0             # decision rows ever added
        self.decisions = 0         # decision rows in the tape now
        self.by_kind = [0, 0, 0]   # decision rows in the tape now, by kind
        self._kind_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _forget(self, block: list, keep_from: int | None = None) -> None:
        """A block leaves the tape (overwritten). With keep_from inside it,
        its rows from there on stay in place but are no longer targets."""
        s, e, k = block
        gone = int(((self.act[s:e] >= 0) & (self.M[s:e] > 0)).sum())
        self.decisions -= gone
        self.by_kind[k] -= gone
        if keep_from is not None and keep_from < e:
            self.act[keep_from:e] = -1
            self.M[keep_from:e] = 0
            self.bs[keep_from:e] = keep_from

    def add(self, rows: dict, kind: int) -> None:
        L = len(rows["act"])
        if L < 2 or L > self.cap:
            return
        if self.w + L > self.cap:
            # wrap: [w, cap) holds the oldest blocks of the lap before, or nothing; forget them
            while self.blocks and self.blocks[0][0] >= self.w:
                self._forget(self.blocks.popleft())
            self.act[self.w:] = -1
            self.M[self.w:] = 0
            self.w = 0
            self.wrapped = True
        s, e = self.w, self.w + L
        if self.wrapped:
            # the blocks being overwritten are the oldest, at the front
            while self.blocks and self.blocks[0][0] < e:
                self._forget(self.blocks.popleft(), keep_from=e)
        self.obs[s:e] = rows["obs"]
        self.mask[s:e] = rows["mask"]
        self.act[s:e] = rows["act"]
        self.G[s:e], self.D[s:e], self.M[s:e] = rows["G"], rows["D"], rows["M"]
        self.kind[s:e] = kind
        self.bs[s:e], self.be[s:e] = s, e
        self.blocks.append([s, e, kind])
        n_dec = int(((rows["act"] >= 0) & (rows["M"] > 0)).sum())
        self.added += n_dec
        self.decisions += n_dec
        self.by_kind[kind] += n_dec
        self.w = e
        self.filled = max(self.filled, e)
        self._kind_cache.clear()

    def _kind_blocks(self, kind: int) -> tuple[np.ndarray, np.ndarray]:
        c = self._kind_cache.get(kind)
        if c is None:
            bl = np.asarray([(s, e) for s, e, k in self.blocks if k == kind], dtype=np.int64).reshape(-1, 2)
            c = (bl, np.cumsum(bl[:, 1] - bl[:, 0]) if len(bl) else np.zeros(0, dtype=np.int64))
            self._kind_cache[kind] = c
        return c

    def anchors(self, k: int, rng: np.random.Generator, recent_frac: float, recent: int,
                demo_frac: float, online_frac: float) -> np.ndarray:
        """k learning anchors (decision rows): a share from the newest rows,
        a share from human recordings, a share from online games against
        people, the rest uniform over the tape."""
        want = {"demo": int(round(k * demo_frac)) if self.by_kind[KIND_DEMO] else 0,
                "online": int(round(k * online_frac)) if self.by_kind[KIND_ONLINE] else 0}
        want["recent"] = int(k * recent_frac) if self.w >= recent else 0
        want["uniform"] = max(0, k - sum(want.values()))
        out = []
        for name, n in want.items():
            got: list[np.ndarray] = []
            have = 0
            for _ in range(20):
                if have >= n:
                    break
                m = (n - have) * 2 + 8
                if name in ("demo", "online"):
                    bl, cum = self._kind_blocks(KIND_DEMO if name == "demo" else KIND_ONLINE)
                    if not len(bl):
                        break
                    pos = rng.integers(0, cum[-1], size=m)
                    b = np.searchsorted(cum, pos, side="right")
                    rows = bl[b, 0] + (pos - (cum[b] - (bl[b, 1] - bl[b, 0])))
                elif name == "recent":
                    rows = rng.integers(self.w - recent, self.w, size=m)
                else:
                    rows = rng.integers(0, self.filled, size=m)
                rows = rows[(self.act[rows] >= 0) & (self.M[rows] > 0)]
                got.append(rows[:n - have])
                have += len(got[-1])
            if got:
                out.append(np.concatenate(got))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)

    def windows(self, anchors: np.ndarray, burn: int, learn: int, n: int) -> dict[str, np.ndarray]:
        """The stretch around each anchor: up to `burn` rows before it (from
        its block's start at most: the core starts from zero there, as the bot
        does at the start of a run), `learn` learning rows from it, and the
        rows their n-step targets bootstrap from. Right-padded."""
        B, T = len(anchors), burn + learn + n
        idx = np.full((B, T), -1, dtype=np.int64)
        learn_m = np.zeros((B, T), dtype=bool)
        for i, a in enumerate(anchors):
            s = max(int(self.bs[a]), int(a) - burn)
            e = min(int(self.be[a]), int(a) + learn + n)
            idx[i, :e - s] = np.arange(s, e)
            learn_m[i, a - s:min(int(a) + learn, e) - s] = True
        valid = idx >= 0
        take = np.where(valid, idx, 0)
        act = self.act[take].astype(np.int64)
        M = self.M[take].astype(np.int64)
        u = np.arange(T)[None, :] + M
        learn_m &= valid & (act >= 0) & (M > 0) & (u < valid.sum(axis=1, keepdims=True))
        mask = np.unpackbits(self.mask[take], axis=-1)[..., :self.n_actions].astype(bool)
        return {"obs": self.obs[take].astype(np.float32), "act": np.maximum(act, 0), "G": self.G[take],
                "D": self.D[take], "u": np.minimum(u, T - 1), "mask": mask, "learn": learn_m,
                "demo": self.kind[take] == KIND_DEMO}
