"""Turn recorded runs (data/runs/<run>/chunk_*.npz) into training transitions.

Observations are rebuilt from the raw per-frame numbers with the current
feature code, so recordings stay usable when the features change.
`RunLoader.poll()` returns only what is new since the last call, which is how
the learner follows a run that is still being played.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .features import Featurizer
from .hide import Hider
from .state import Fighter, GameState


def state_from_row(row: np.ndarray, names: tuple[str, str] = ("", "")) -> GameState:
    tail = len(row) >= 23                 # move hash + block_req per fighter (12-04 on)
    pads = len(row) >= 29                 # input words per fighter (12-12 on, runner.raw_row)

    def fighter(o: int, name: str, t: int, w: int) -> Fighter:
        return Fighter(name=name, life=float(row[o]), meter=float(row[o + 1]),
                       stamina=float(row[o + 2]), x=0.0, y=float(row[o + 3]),
                       z=float(row[o + 4]), action=int(row[o + 5]),
                       flags=int(row[o + 6]), phase=int(row[o + 7]),
                       move_hash=int(row[t]) if tail else 0,
                       block_req=int(row[t + 1]) if tail else -1,
                       pad_word=int(row[w]) if pads and row[w] >= 0 else None)
    return GameState(frame=int(row[0]), ticks=0, timer=0,
                     p1=fighter(1, names[0], 19, 27), p2=fighter(9, names[1], 21, 28))


def read_meta(run_dir: Path) -> dict | None:
    try:
        return json.loads((Path(run_dir) / "meta.json").read_text())
    except Exception:
        return None


class RunLoader:
    """Follows one run directory. `macros` is the move list the learner is
    training for; a run recorded with a subset of it is re-indexed by name."""

    def __init__(self, run_dir: Path, macros: list[str] | None = None, extra: bool = False,
                 mask_for: tuple[str, str | None] | None = None, stale=None, habits: bool = False):
        self.dir = Path(run_dir)
        meta = read_meta(self.dir)
        if meta is None:
            raise ValueError(f"{run_dir}: no meta.json")
        self.meta = meta
        self.macros: list[str] = macros or meta["macros"]
        # moves this run has that the current list lacks (human runs: other
        # variations' specials, jump attacks ...) map to -1 and are skipped
        self._map = [self.macros.index(n) if n in self.macros else -1 for n in meta["macros"]]
        self.unknown = [n for n in meta["macros"] if n not in self.macros]
        # stale = move names whose meaning changed after this run was recorded
        # (learner.py --stale-moves): their decisions are left out like unknown
        # moves (no transition, the one before is cut), but still count as the
        # last move in the next state's features (the bot did play them)
        self._drop = {self.macros.index(n) for n in (stale or ()) if n in self.macros}
        # decisions played in a fight that never ran (12-06: two copies came up
        # with no fighters in the world, both at y 0 with action 0 while the
        # clock ran, and recorded 6 runs of nothing) are left out the same way
        self.dead = 0
        if all(a < 0 for a in self._map):
            raise ValueError(f"{run_dir}: none of its moves are in the current list")
        self.me = int(meta.get("player", 0))
        self.feat = Featurizer(self.me, len(self.macros),
                               int(meta.get("reaction_delay", 0)),
                               extra=extra, opp_trait=meta.get("opp_trait"), habits=habits)
        # 12-08 hidden frames (meta hide_frames, mkx/hide.py): his own starts reached the
        # bot that many frames late; rebuild the observations (and masks) it really had
        self.hider = Hider(self.me, int(meta.get("hide_frames", 0) or 0))
        # the extra features look moves up by character (12-04)
        mine, theirs = meta.get("me", ""), meta.get("opp_char", "")
        self.names = (mine, theirs) if self.me == 0 else (theirs, mine)
        self._next_chunk = 0
        self._last_action = -1
        self._pending: tuple[np.ndarray, int, float, int] | None = None
        self._started = False
        # mask_for = (character, variation): also return "next_mask", the moves
        # the bot could pick on each next state (mkx/target_mask.py), for the
        # learner's masked targets (learner.py --masked-targets, 12-05)
        self.masker = None
        if mask_for is not None:
            from .target_mask import TargetMasker
            self.masker = TargetMasker(mask_for[0], mask_for[1], self.macros, self.me)

    def poll(self) -> dict[str, np.ndarray] | None:
        """New transitions (obs, action, reward, frames, next_obs, cut), in order.
        cut = the decision after this one was skipped (a move not in the list,
        a stale one, or one in a dead fight), so multi-step returns must stop there."""
        obs_l, act_l, rew_l, frm_l, nxt_l, cut_l = [], [], [], [], [], []
        msk_l = []
        while True:
            path = self.dir / f"chunk_{self._next_chunk:04d}.npz"
            if not path.exists():
                break
            try:
                with np.load(path) as c:
                    raw, action = c["raw"], c["action"]
                    reward, frames = c["reward"], c["frames"]
            except Exception:
                break                      # still being written; try next time
            self._next_chunk += 1
            pos = 0
            for k in range(len(action)):
                n = int(frames[k])
                a = self._map[int(action[k])]
                seg = raw[pos:pos + n]
                dead = n > 0 and bool(np.all((seg[:, 4] == 0) & (seg[:, 12] == 0)
                                             & (seg[:, 6] == 0) & (seg[:, 14] == 0)))
                self.dead += dead
                skip = a < 0 or a in self._drop or dead
                if self._started:
                    # the state before this decision's frames = obs of decision k
                    obs = self.feat.obs(self._last_action)
                    if self._pending is not None:
                        po, pa, pr, pf = self._pending
                        obs_l.append(po)
                        act_l.append(pa)
                        rew_l.append(pr)
                        frm_l.append(pf)
                        nxt_l.append(obs)
                        cut_l.append(skip)
                        if self.masker is not None:
                            msk_l.append(self.masker.mask())     # on the same state as obs
                    self._pending = (obs, a, float(reward[k]), n) if not skip else None
                for row in raw[pos:pos + n]:
                    st = self.hider.apply(state_from_row(row, self.names))
                    self.feat.push(st)
                    if self.masker is not None:
                        self.masker.push(st)
                pos += n
                self._last_action = a
                self._started = True       # decision 0's own obs is not in the record
        if not act_l:
            return None
        out = {
            "obs": np.asarray(obs_l, dtype=np.float32),
            "action": np.asarray(act_l, dtype=np.int64),
            "reward": np.asarray(rew_l, dtype=np.float32),
            "frames": np.asarray(frm_l, dtype=np.float32),
            "next_obs": np.asarray(nxt_l, dtype=np.float32),
            "cut": np.asarray(cut_l, dtype=bool),
        }
        if self.masker is not None:
            out["next_mask"] = np.asarray(msk_l, dtype=bool)
        return out


def find_runs(root: Path) -> list[Path]:
    """Run directories under `root`, oldest first (names start with a stamp)."""
    return [m.parent for m in sorted(Path(root).glob("*/meta.json"))]


class RunFinder:
    """find_runs for a learner that asks again and again: one listing of `root` a call, and meta.json looked for
    only under names that have not had one yet. Returns every run found so far, oldest first (a run deleted later
    stays in the list; its loader finds nothing more).

    12-12 10:0x: Path.glob("*/meta.json") over 14,191 runs on Hamilton's NFS took 27 s with a cold cache (0.2 s
    warm), every 30-s poll, and the brain-v2 learners ran at a third of their speed (GPU idle, the process waiting
    in rpc_wait_bit_killable). A listing of the folder takes 0.04 s."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._names: set[str] = set()
        self._runs: list[Path] = []

    def __call__(self) -> list[Path]:
        try:
            names = os.listdir(self.root)
        except OSError:
            return list(self._runs)
        new = [n for n in names if n not in self._names and (self.root / n / "meta.json").is_file()]
        if new:
            self._names.update(new)
            self._runs = sorted(self._runs + [self.root / n for n in new])
        return list(self._runs)
