"""Online visibility on the training copies (12-08: option A of the online loss
study; docs/HISTORY.md, "the A + B + C tournament").

Online the other player's inputs reach this game a few frames late, and rollback
shows his moves only once they arrive: the start of his attack, throw, jump or
dash appears k frames late, already k frames in. Measured on the 95 online runs
since 12-05 09:02 (frames from the first recorded frame of his attack to the hit,
against the CPU's median for the same move; scratchpad costume/hidden_frames.py):
per run, 0 extra frames in 26 of 48 runs, about 1 in 9, about 2 in 6, 3 in 6,
4 in 1. The Imposter Shinnok player hid 1 to 4 in every run.

Hider(me, k).apply(state) is the state as the bot would see it online. While a
start of his own made in the last k frames has not "arrived", he is shown as he
was the frame before it (online the game shows its guess, his old input
continued). Everything else is true: the bot itself, the frame, and his
reactions to the bot's hits (online those are simulated here, at once). A start
is a change into an attack or a throw, or into a jump, dash or run, out of a
state where he could act (neutral, crouch, block, moving). Strings, cancels and
wake-up attacks are left alone: their inputs are mostly pressed early and
arrive in time.

The recorder keeps the true state (Env._true_state). The learner's RunLoader
applies the same Hider from meta "hide_frames", so the observations it rebuilds
are the ones the bot had. The window runs on the fight frame, so a gap longer
than k frames ends any hold by itself.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import replace

from .state import GameState

FREE_KINDS = (0x00, 0x01, 0x08, 0x09, 0x0A, 0x0B, 0x20)   # neutral, crouch, block start/held, moving
HIDDEN_KINDS = (0x12, 0x52, 0x53)                          # throw, attack, attack (second word)
START_SUBS = (0x04, 0x06, 0x0E, 0x10, 0x14)                # 0x20xx: jump forward/back/up, dash, run
REACTION_KINDS = (0x46, 0x4A, 0x4B, 0x62)                  # hit, blockstun high/low, grabbed

# extra hidden frames per online run (12-08, the 48 runs above): k -> runs
ONLINE_SPREAD = {0: 26, 1: 9, 2: 6, 3: 6, 4: 1}


def draw(seed) -> int:
    """A run's hidden frames, drawn from ONLINE_SPREAD (train.py --hide-frames auto)."""
    ks, ws = zip(*sorted(ONLINE_SPREAD.items()))
    return int(random.Random(seed).choices(ks, weights=ws)[0])


def _kind(f) -> int:
    return (int(f.action) >> 8) & 0xFF


def is_start(prev, cur) -> bool:
    """cur (his fighter now) begins a move of his own that online would show late."""
    if _kind(prev) not in FREE_KINDS:
        return False
    k = _kind(cur)
    if k in HIDDEN_KINDS:
        return True
    return k == 0x20 and (int(cur.action) & 0xFF) in START_SUBS and int(prev.action) != int(cur.action)


class Hider:
    def __init__(self, me: int, k: int):
        self.me = int(me)
        self.k = max(0, int(k))
        self.starts = 0            # his starts seen
        self.held = 0              # frames shown held back
        self.reset()

    def reset(self) -> None:
        self._prev = None          # his true fighter on the last frame
        self._frame: int | None = None
        self._pending: deque = deque()   # (frame of a start, his true fighter the frame before it)

    @property
    def holding(self) -> bool:
        """One of his starts has not shown yet (the game's own records of his
        move would show it early: Env's opponent memory reads answer None)."""
        return bool(self._pending)

    def apply(self, s: GameState) -> GameState:
        if self.k <= 0 or s is None:
            return s
        opp = s.p2 if self.me == 0 else s.p1
        if self._frame is not None and s.frame < self._frame:
            self.reset()                       # the fight frame went back: a new fight
        if self._prev is not None and is_start(self._prev, opp):
            self._pending.append((s.frame, self._prev))
            self.starts += 1
        self._prev, self._frame = opp, s.frame
        while self._pending and self._pending[0][0] <= s.frame - self.k:
            self._pending.popleft()
        if _kind(opp) in REACTION_KINDS:
            self._pending.clear()              # the bot's hit shows at once, and with it the truth
        if not self._pending:
            return s
        self.held += 1
        shown = self._pending[0][1]
        return replace(s, p2=shown) if self.me == 0 else replace(s, p1=shown)
