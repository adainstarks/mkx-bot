"""The mid-range poke rule (12-08: option B of the online loss study; docs/HISTORY.md,
"the A + B + C tournament").

The online loss study: against the Imposter Shinnok and Crystalline Tremor players
about a third of the bot's damage taken came from his fast pokes (start-up 6-8)
beating the bot's starters, picked while his poke was not showing yet. Online the
bot has about 3 frames of input delay, and rollback hides the first frames of his
moves, so nothing it starts after his poke shows can stop it.

PokeTracker follows, frame by frame and from the state the bot sees, his pokes:
attacks he starts on the ground out of a free state (neutral, crouch, block,
walking) whose move-table start-up is at most FAST frames, not projectiles. A poke
that reaches the bot (the bot goes into hit- or blockstun while his move is on)
counts, with the gap it started from. Once NEED pokes have reached the bot within
WINDOW frames, the rule is armed: armed() gives the range (the farthest gap one
started from, plus SLACK) and his fastest start-up among them.

PolicyBot.poke_mask (train.py --poke-rule) then, while he is free on the ground
and the gap is within that range, turns away the bot's moves whose first hit
comes later than his poke plus the input delay (need > fastest + net delay).
What is left: the faster pokes, block, crouch, walking or dashing back, waiting,
and the X-ray (armour).
"""
from __future__ import annotations

from collections import deque

from . import movedata, projectiles

FREE_KINDS = (0x00, 0x01, 0x08, 0x09, 0x0A, 0x0B, 0x20)   # neutral, crouch, block, moving
ATTACK_KINDS = (0x52, 0x53)
REACT_KINDS = (0x46, 0x4A, 0x4B)                           # hit, blockstun high / low


def _kind(f) -> int:
    return (int(f.action) >> 8) & 0xFF


def poke_startup(f) -> int | None:
    """His move's start-up from the move table when it is a ground attack and not
    a projectile, else None."""
    h = int(getattr(f, "move_hash", 0) or 0)
    name = getattr(f, "name", "") or ""
    if not h or not name:
        return None
    e = movedata.by_hash(name, h) or {}
    st = e.get("startup")
    key = str(e.get("key") or "")
    if st is None or int(st) <= 0 or key.startswith(("AIR_", "UP_AIR")):
        return None
    if projectiles.is_projectile(name, h):
        return None
    return int(st)


class PokeTracker:
    FAST = 10          # his move's start-up at most this: a poke
    NEED = 3           # pokes that reached the bot ...
    WINDOW = 1800      # ... within this many frames (30 s) arm the rule
    SLACK = 20.0       # the range: the farthest gap one started from, plus this
    CONTACT = 8        # the bot's hit- or blockstun within start-up + this frames counts

    def __init__(self):
        self.pokes = 0             # his pokes seen
        self.reached = 0           # ... that reached the bot
        self.reset()

    def reset(self) -> None:
        self._prev_op = None       # his kind on the last frame
        self._prev_me = None       # the bot's kind on the last frame
        self._frame: int | None = None
        self._pending: list = []   # (start frame, hash, gap, start-up)
        self._contacts: deque = deque()   # (frame, gap, start-up)

    def frame(self, me, opp, f: int) -> None:
        if self._frame is not None and f < self._frame:
            self.reset()                       # the fight frame went back: a new fight
        ko, km = _kind(opp), _kind(me)
        if (self._prev_op in FREE_KINDS and ko in ATTACK_KINDS
                and abs(float(getattr(opp, "z", 0.0) or 0.0)) < 1):
            st = poke_startup(opp)
            if st is not None and st <= self.FAST:
                self._pending.append((f, int(opp.move_hash), abs(float(me.y) - float(opp.y)), st))
                self.pokes += 1
        fresh = km in REACT_KINDS and self._prev_me not in REACT_KINDS
        keep = []
        for p in self._pending:
            f0, h, gap, st = p
            if fresh and int(opp.move_hash) == h:
                self._contacts.append((f, gap, st))
                self.reached += 1
            elif f - f0 <= st + self.CONTACT:
                keep.append(p)
        self._pending = keep
        while self._contacts and self._contacts[0][0] <= f - self.WINDOW:
            self._contacts.popleft()
        self._prev_op, self._prev_me, self._frame = ko, km, f

    def armed(self) -> tuple[float, int] | None:
        """(range, his fastest start-up) once NEED pokes reached the bot within
        WINDOW, else None."""
        if len(self._contacts) < self.NEED:
            return None
        return (max(g for _, g, _ in self._contacts) + self.SLACK,
                min(s for _, _, s in self._contacts))


def applies(arm, me, opp) -> bool:
    """The rule acts now: armed, he is free on the ground, the gap within range."""
    if arm is None or _kind(opp) not in FREE_KINDS or abs(float(getattr(opp, "z", 0.0) or 0.0)) >= 1:
        return False
    return abs(float(me.y) - float(opp.y)) <= arm[0]
