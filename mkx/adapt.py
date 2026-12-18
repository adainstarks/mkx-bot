"""In-fight adaptation (12-07): stop picking a move that keeps getting the bot hit first in
this fight.

People adapt within a fight and the network does not: 12-07 a Tremor beat the bot's
standing 2 with his d1 again and again (the bot picked 2 92 times up close: landed 12%,
hit first 36%). Checked on 82 online runs 12-04..12-07 (scratchpad adapt_check.py): picks
of a move that had got the bot hit first in >= 2 of its last 3 scored uses in the same
fight (within 60 s) were hit first 43% of the time, against 23% for all other picks
(122 of 4,995 picks; most in that Tremor fight and in one 12-05 fight). A gate on start-up
alone did not hold up on the same runs (hit first 17-26% in every start-up bucket), so the
rule is about what this opponent has shown, not about speed.

A pick is scored when it is an attack or a throw (the caller's `scored` names) and, on
its first frame, he is within GAP, not attacking, not in a hit and not in blockstun, and
the bot is not in a hit or blockstun. Its outcome is who was hit first within WINDOW
frames: a contact is a 0x46 opening, blocked when a block state (0x4A / 0x4B) follows
within LOOK frames; 'traded' when both are hit within TRADE frames of each other. The
outcome is taken as soon as it can no longer change (a hit first is known TRADE + LOOK
frames after the hit), so the next decision already knows it, as the check above did.

The stop applies only where it was checked: stopped_now() is empty unless the last frame
is one where a pick would be scored (close, both able to act); in a combo, in his
blockstun or from far away nothing is left out.

FightAdapt is fed every frame (frame(me, opp)) and every pick (pick(name)) by
mkx/runner.run_bot; PolicyBot.adapt_mask asks stopped_now() at each decision. One fight
per train.py online (the takeover starts one per fight), so the history is per fight; in
a long training block it is limited to the last MAX_AGE frames.
"""
from __future__ import annotations

from collections import defaultdict, deque

ATT = (0x52, 0x53)
BLK = (0x4A, 0x4B)
HIT = 0x46


class FightAdapt:
    K = 3               # the move's last K scored uses ...
    N = 2               # ... with at least N 'hit first' stop it
    MAX_AGE = 3600      # frames a use counts for (60 s of game time)
    WINDOW = 45         # frames after the pick in which a contact decides its outcome
    GAP = 250.0         # scored only from this close
    LOOK = 5            # frames from a contact's opening to tell a block from a hit
    TRADE = 5           # both hit within this many frames: traded

    def __init__(self, scored):
        self.scored = set(scored)
        self.kinds_me: list[int] = []
        self.kinds_op: list[int] = []
        self.gaps: list[float] = []
        self.base = 0                       # absolute frame index of the lists' first entry
        # scored picks waiting for their outcome:
        # [first frame, name, next frame to look at, first hit on him, first hit on the bot, he blocked]
        self.pending: deque = deque()
        self.hist: dict[str, deque] = defaultdict(deque)
        self.picks = 0                      # scored picks resolved
        self.outcomes: dict[str, int] = defaultdict(int)
        self.stops = 0                      # times a move became stopped
        self.log: list[tuple] = []          # (frame index, name, its last outcomes) per stop
        self.trace: list | None = None      # tests: (first frame, name, outcome) per scored pick
        self._stopped: set[str] = set()

    # feeding ---------------------------------------------------------------------------
    @property
    def now(self) -> int:
        """Absolute index of the next frame to be fed."""
        return self.base + len(self.kinds_me)

    def frame(self, me, opp) -> None:
        self.feed((int(me.action) >> 8) & 0xFF, (int(opp.action) >> 8) & 0xFF,
                  abs(float(me.y) - float(opp.y)))

    def feed(self, kind_me: int, kind_op: int, gap: float) -> None:
        """One frame as both fighters' action kinds ((action >> 8) & 0xFF) and the gap."""
        self.kinds_me.append(kind_me)
        self.kinds_op.append(kind_op)
        self.gaps.append(gap)
        f = self.now - 1
        # picks whose first frame this is: scored only from a spot where both can act
        while self.pending and self.pending[-1][0] == f and self.pending[-1][2] == f:
            if self.eligible(f):
                break
            self.pending.pop()
        self._resolve()

    def pick(self, name: str) -> int | None:
        """The bot picked `name`; its first frame is the next one fed. Returns the pick's
        frame index (for cancel) when the move is one that is scored."""
        if name not in self.scored:
            return None
        s = self.now
        self.pending.append([s, name, s, None, None, False])
        return s

    def cancel(self, s: int | None) -> None:
        """Forget a pick that is not the bot's after all (a person took the pad during it)."""
        if s is None:
            return
        for p in self.pending:
            if p[0] == s:
                self.pending.remove(p)
                return

    # outcome ---------------------------------------------------------------------------
    def eligible(self, f: int | None = None) -> bool:
        """On frame f (default: the last one fed) he is within GAP and neither fighter is
        in a hit or blockstun, and he is not attacking: a pick from here is scored."""
        f = self.now - 1 if f is None else f
        if not self.base <= f < self.now:
            return False
        i = f - self.base
        bk, ok = self.kinds_me[i], self.kinds_op[i]
        return not (self.gaps[i] > self.GAP or ok in ATT or ok == HIT or ok in BLK
                    or bk == HIT or bk in BLK)

    def _contact(self, kinds: list[int], f: int) -> int:
        """0: no contact opens on frame f, 1: a hit, 2: a block (needs f + LOOK <= now)."""
        i = f - self.base
        if kinds[i] != HIT or (i > 0 and kinds[i - 1] == HIT):
            return 0
        return 2 if any(k in BLK for k in kinds[i:i + self.LOOK]) else 1

    def _final(self, e: int, f: int, q, h, blk):
        """The outcome once it can no longer change, else None. f = next frame to look at."""
        if q is not None and h is not None:
            if abs(q - h) <= self.TRADE:
                return "traded"
            return "landed" if q < h else "hit first"
        if h is not None and f >= min(e, h + self.TRADE + 1):
            return "hit first"
        if q is not None and f >= min(e, q + self.TRADE + 1):
            return "landed"
        if f >= e:
            return "blocked" if blk else "nothing"
        return None

    def _resolve(self) -> None:
        ready = self.now - self.LOOK + 1     # contacts on frames before this can be told apart
        keep = deque()
        while self.pending:
            p = self.pending.popleft()
            s, name, f, q, h, blk = p
            if f == s and s >= self.now:     # its first frame is not here yet
                keep.append(p)
                continue
            e = s + self.WINDOW
            upto = min(e, ready)
            while f < upto:
                c = self._contact(self.kinds_op, f)
                if c == 1 and q is None:
                    q = f
                elif c == 2:
                    blk = True
                if h is None and self._contact(self.kinds_me, f) == 1:
                    h = f
                f += 1
            what = self._final(e, f, q, h, blk)
            if what is None:
                p[2:] = [f, q, h, blk]
                keep.append(p)
                continue
            self._record(s, name, what)
        self.pending = keep
        self._trim()

    def _record(self, s: int, name: str, what: str) -> None:
        self.picks += 1
        self.outcomes[what] += 1
        if self.trace is not None:
            self.trace.append((s, name, what))
        hq = self.hist[name]
        hq.append((s, what))
        while len(hq) > self.K:
            hq.popleft()
        was = name in self._stopped
        if self._is_stopped(name) and not was:
            self.stops += 1
            self.log.append((s, name, [w for _, w in hq]))
            del self.log[:-100]

    def _trim(self) -> None:
        keep_from = (min(p[0] for p in self.pending) if self.pending else self.now) - 2
        cut = keep_from - self.base
        if cut > 2000:                      # keep the lists short
            del self.kinds_me[:cut], self.kinds_op[:cut], self.gaps[:cut]
            self.base += cut

    # the answer ------------------------------------------------------------------------
    def _is_stopped(self, name: str) -> bool:
        hq = self.hist.get(name)
        recent = [w for s, w in hq if self.now - s <= self.MAX_AGE][-self.K:] if hq else []
        on = sum(w == "hit first" for w in recent) >= self.N
        (self._stopped.add if on else self._stopped.discard)(name)
        return on

    def stopped(self) -> set[str]:
        """Moves whose recent uses keep getting the bot hit first (wherever it is now)."""
        for name in list(self.hist):
            self._is_stopped(name)
        return set(self._stopped)

    def stopped_now(self) -> set[str]:
        """Moves to leave out of the coming decision: stopped() when the last frame fed is
        one where a pick would be scored (close, both able to act), else nothing."""
        if not self.kinds_me or not self.eligible():
            return set()
        return self.stopped()
