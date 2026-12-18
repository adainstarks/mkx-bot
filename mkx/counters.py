"""Counters for the two online players the loss study found (12-08: option C of the
online loss study; docs/HISTORY.md, "the A + B + C tournament"). Each is a mask on
the bot's picks (train.py --counters, PolicyBot.counters_mask), from the state the
bot sees.

C1, Tremor (any variation): inside his f+1 range while he is free on the ground,
    no standing idle or walking forward ('wait', 'walk_f'). His f+1 is a high
    (move table, start-up 6); crouching ducks it and the guard ('block',
    'block_low', 'guard': the env picks the height) blocks it. Range: 90% of the
    online player's f+1s that reached the bot started within 203.
C2, Shinnok (any variation): while he is free on the ground and C2_NEAR or more
    away, no forward dash or run ('dash_f', 'run'). Replayed 12-08
    (tools/analysis/counters_replay.py; life lost over the next 45 frames, his
    minus the bot's, % of a bar): forward dashes -6.63 a pick against the CPU (61;
    his Rapid Blast hit a third of them from far), -2.23 online (6); runs -0.98
    (87) and -2.48 (7). Walking forward stays: at 150-300 it lost -0.70 a pick
    online (134) but was the bot's best pick there against the CPU (+0.78, 1,512;
    crouch +0.09), so ruling it out would be a counter for one player that the
    training CPU marks down (an in-fight version is a follow-up).
C3, Shinnok's Air Teleport (Imposter): from the frame it shows until he is back on
    the ground and free, only blocking ('block', 'block_low', 'guard'). Online
    (99 uses since 12-05 09:02) he landed on the bot's other side 71 times, his air
    attack came 27-34 frames in, and the bot lost life within 120 frames 76 times;
    the anti-air fired 5 times. MKX's block button blocks either side, so the
    cross-up does not matter to a block.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from . import movedata

FREE_KINDS = (0x00, 0x01, 0x08, 0x09, 0x0A, 0x0B, 0x20)
TREMOR, SHINNOK = "char_tremor_a", "char_shinnok_a"
C1_RANGE = 205.0
C2_NEAR = 150.0
TELE_FUNC = "pFuncAirTeleport"
TELE_MAX = 120          # frames: an Air Teleport older than this is over whatever he does


def _kind(f) -> int:
    return (int(f.action) >> 8) & 0xFF


def _free_ground(f) -> bool:
    return _kind(f) in FREE_KINDS and abs(float(getattr(f, "z", 0.0) or 0.0)) < 1


def _func(f) -> str:
    h = int(getattr(f, "move_hash", 0) or 0)
    name = getattr(f, "name", "") or ""
    if not h or not name:
        return ""
    return str((movedata.by_hash(name, h) or {}).get("func") or "")


class Counters:
    def __init__(self, macros):
        index = {m.name: i for i, m in enumerate(macros)}
        self.n = len(macros)
        self._c1 = [index[n] for n in ("wait", "walk_f") if n in index]
        self._c2_dash = [index[n] for n in ("dash_f", "run") if n in index]
        self._c3_keep = [index[n] for n in ("block", "block_low", "guard") if n in index]
        self.applied: Counter = Counter()     # decisions each counter acted on
        self.masked: Counter = Counter()      # ... where it turned the first choice away (PolicyBot.act)
        self.teleports = 0                    # his Air Teleports seen
        self.last: str | None = None          # the counter of the last mask
        self._base: dict[str, str] = {}
        self.reset()

    def reset(self) -> None:
        self._tele_at: int | None = None
        self._frame: int | None = None
        self._prev_hash = 0

    def base(self, name: str) -> str:
        b = self._base.get(name)
        if b is None:
            b = self._base[name] = movedata.base_char(name) if name else ""
        return b

    def frame(self, me, opp, f: int) -> None:
        """Every frame the bot sees (Env._push)."""
        if self._frame is not None and f < self._frame:
            self.reset()                       # the fight frame went back: a new fight
        self._frame = f
        h = int(getattr(opp, "move_hash", 0) or 0)
        if h != self._prev_hash and self.base(opp.name) == SHINNOK and _func(opp) == TELE_FUNC:
            self._tele_at = f
            self.teleports += 1
        self._prev_hash = h
        if self._tele_at is not None and (f - self._tele_at > TELE_MAX
                                          or (f - self._tele_at > 3 and _free_ground(opp))):
            self._tele_at = None

    @property
    def teleporting(self) -> bool:
        return self._tele_at is not None

    def mask(self, me, opp) -> np.ndarray | None:
        """The moves the counters allow now (None = none acts); self.last names the one."""
        self.last = None
        b = self.base(getattr(opp, "name", "") or "")
        if b == SHINNOK and self.teleporting and self._c3_keep:
            ok = np.zeros(self.n, dtype=bool)
            ok[self._c3_keep] = True
            return self._done("c3", ok)
        if not _free_ground(opp):
            return None
        gap = abs(float(me.y) - float(opp.y))
        if b == TREMOR and gap <= C1_RANGE and self._c1:
            ok = np.ones(self.n, dtype=bool)
            ok[self._c1] = False
            return self._done("c1", ok)
        if b == SHINNOK and gap >= C2_NEAR and self._c2_dash:
            ok = np.ones(self.n, dtype=bool)
            ok[self._c2_dash] = False
            return self._done("c2", ok)
        return None

    def _done(self, which: str, ok: np.ndarray) -> np.ndarray:
        self.last = which
        self.applied[which] += 1
        return ok
