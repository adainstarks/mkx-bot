"""What this fight has shown so far, as numbers (12-11): who is free and since when, the last exchange, how long his move
still runs by the game's own table, and his habits in this match (what he does in neutral, after a block on either
side, when he gets up, which heights he attacks with) next to how the bot's own attacks have gone.

The network's observation holds one moment only. The pick-value model (mkx/pick_value.py) also reads this, so that it
can tell an opponent who always presses after a block from one who waits. Everything comes from the recorded per-frame
columns (mkx/runner.raw_row), so a recorded fight replays through the same code as a live one (`replay`), and the
vector is the same either way (tools/test_memory.py).
"""
from __future__ import annotations

import numpy as np

from . import attack_props
from .state import block_name

JUMP_F, JUMP_N, JUMP_B = (0x2004, 0x2005), (0x200E, 0x2009), (0x2006, 0x2007)
JUMPS = JUMP_F + JUMP_N + JUMP_B
ATTACK, STUN = (0x52, 0x53), (0x4A, 0x4B)
HIT, THROW, UP, DOWN = 0x46, 0x12, 0x62, 0x42
STANDS = (0x00, 0x01, 0x08, 0x09, 0x0A, 0x0B)
WALKS = (0x2000, 0x2001, 0x2002, 0x2003, 0x2013)
NEAR = 350.0             # neutral is counted within this gap
PROBE = 25               # ticks after he is free in which his answer counts
CONTEXTS = ("he_blocked", "i_blocked", "he_rose", "i_rose")
POSES = ("stand", "crouch", "block", "low_block", "walk_f", "walk_b")
STARTS = ("attack", "special", "throw", "jump_f", "jump_o", "dash")
LEVELS = ("low", "overhead", "high", "throw")
OUTCOMES = ("hit", "blocked", "stuffed", "missed")
# what a match starts from before anything is known: the averages of 229 online matches (12-05..12-11), which fade
# within a few events
PRIOR_POSE = (0.52, 0.06, 0.07, 0.15, 0.08, 0.08)
PRIOR_START = (1.00, 0.26, 0.02, 0.18, 0.10, 0.09)      # starts a second in neutral
PRIOR_CTX = {"he_blocked": (0.54, 0.08), "i_blocked": (0.50, 0.09), "he_rose": (0.30, 0.10), "i_rose": (0.57, 0.06)}
PRIOR_LEVEL = (0.18, 0.12, 0.16, 0.05)
PRIOR_OUT = (0.30, 0.20, 0.21, 0.29)
NAMES = (["me_free", "opp_free", "c_i_hit", "c_he_blocked", "c_he_hit", "c_i_blocked", "since_contact", "his_hits",
          "my_hits", "advantage", "his_left", "his_left_known", "round_time", "neutral_seen"]
         + ["pose_" + p for p in POSES] + ["rate_" + s for s in STARTS]
         + [f"{c}_{a}" for c in CONTEXTS for a in ("attack", "jump")] + ["level_" + x for x in LEVELS]
         + ["mine_" + o for o in OUTCOMES] + ["last_" + o for o in OUTCOMES] + ["rounds_me", "rounds_opp"])
SIZE = len(NAMES)


def ground_free(word: int, z: float) -> bool:
    """Standing, crouching, blocking or walking on the ground."""
    return (((word >> 8) & 0xFF) in STANDS or word in WALKS) and abs(z) < 2.0


class _Share:
    """Decayed counts of exclusive outcomes, pulled toward a prior."""

    def __init__(self, prior, weight: float, decay: float):
        self.prior, self.w, self.d = prior, weight, decay
        self.s = [0.0] * len(prior)
        self.n = 0.0

    def add(self, k) -> None:
        self.s = [x * self.d for x in self.s]
        self.n = self.n * self.d + 1.0
        if k is not None:
            self.s[k] += 1.0

    def get(self) -> list[float]:
        return [(x + p * self.w) / (self.n + self.w) for x, p in zip(self.s, self.prior)]


class FightMemory:
    def __init__(self, opp_char: str = "", opp_trait=None):
        self.char, self.trait = opp_char or "", opp_trait
        self.pose = [0.0] * len(POSES)
        self.starts = [0.0] * len(STARTS)
        self.neutral = 0.0
        self.ctx = {c: _Share(PRIOR_CTX[c], 3.0, 0.9) for c in CONTEXTS}
        self.levels = _Share(PRIOR_LEVEL, 4.0, 0.93)
        self.mine = _Share(PRIOR_OUT, 4.0, 0.93)
        self.mine_last = _Share(PRIOR_OUT, 1.0, 0.6)
        self.rounds = [0, 0]
        self.tick = None
        self.lives = (1.0, 1.0)
        self._new_round()

    def _new_round(self) -> None:
        self.round_t = 0
        self.me_free = self.opp_free = 0          # ticks in a row each could act
        self.m = self.o = (0x0000, 0)             # (word, hash) of the last frame
        self.contact = None                       # (kind 0..3, tick)
        self.his = []                             # ticks of his / the bot's contacts in the exchange
        self.my = []
        self.freed = [None, None]                 # tick each was last freed
        self.pend = [None, None]                  # a contact that opened last frame on the bot / on him
        self.probe = None                         # (context, until)
        self.attack = None                        # the bot's attack whose outcome is open: start tick
        self.move = None                          # his move: (hash, start tick, touched: 0 no, 1 hit, 2 blocked)

    # ------------------------------------------------------------------------------------------------
    def frame(self, tick: int, me, opp) -> None:
        """One frame; me / opp = (life, y, z, word, phase, hash, block_req) as recorded."""
        tick = int(tick)
        ml, my, mz, mw, _, mh, _ = me
        ol, oy, oz, ow, _, oh, oreq = opp
        mw, ow, mh, oh = int(mw), int(ow), int(mh), int(oh)
        dt = 1 if self.tick is None else tick - self.tick
        if self.tick is not None and (dt < 0 or dt > 120 or (ml > self.lives[0] + 0.25 and ol >= self.lives[1] - 1e-3)
                                      or (ol > self.lives[1] + 0.25 and ml >= self.lives[0] - 1e-3)):
            if self.round_t > 300:
                self.rounds[0 if self.lives[0] > self.lives[1] else 1] += 1
            self._new_round()
            dt = 1
        dt = max(1, min(dt, 15))
        self.tick, self.lives = tick, (ml, ol)
        self.round_t += dt
        mk, ok, pm, po = (mw >> 8) & 0xFF, (ow >> 8) & 0xFF, (self.m[0] >> 8) & 0xFF, (self.o[0] >> 8) & 0xFF
        gap = abs(my - oy)
        mf, of = ground_free(mw, mz), ground_free(ow, oz)

        # contacts: a hit reaction opens (0x46); blocked when the next frame is blockstun
        for side, k in ((0, mk), (1, ok)):
            if self.pend[side] is not None:
                blocked = k in STUN
                self._contact(side, blocked, self.pend[side])
                self.pend[side] = None
        if mk == HIT and pm != HIT or mk in STUN and pm not in STUN and pm != HIT:
            self.pend[0] = tick
        if ok == HIT and po != HIT or ok in STUN and po not in STUN and po != HIT:
            self.pend[1] = tick

        # his move by the game's hash
        if ok in ATTACK or ok == THROW:
            if oh and (self.move is None or self.move[0] != oh or po not in ATTACK + (THROW,)):
                self.move = (oh, tick, 0)
                name = block_name(int(oreq)) if oreq is not None and oreq >= 0 else ""
                if ok == THROW:
                    name = "throw"
                if po not in ATTACK + (THROW,) or name:
                    self.levels.add(LEVELS.index(name) if name in LEVELS else None)
        elif of:
            self.move = None

        # the bot's own attacks: what came of each
        if mk in ATTACK and pm not in ATTACK and self.attack is None:
            self.attack = tick
        elif self.attack is not None and mk not in ATTACK and self.pend[0] is None and mk not in (HIT,) + STUN:
            self._mine("missed")

        # free or not, and what he does with it
        if mf:
            if not self.me_free:
                self.freed[0] = tick
                if pm in (HIT, DOWN, UP):
                    self.probe_i = None
                    self._probe("i_rose", tick, of)
            self.me_free += dt
        else:
            self.me_free = 0
        if of:
            if not self.opp_free:
                self.freed[1] = tick
                if po in STUN or (po == HIT and self.contact and self.contact[0] == 1):
                    self._probe("he_blocked", tick, True)
                elif po == UP or po == DOWN:
                    self._probe("he_rose", tick, True)
                elif po in ATTACK and self.contact and self.contact[0] == 3 and tick - self.contact[1] < 90:
                    self._probe("i_blocked", tick, True)
            self.opp_free += dt
        else:
            self.opp_free = 0
        started = None
        if ok in ATTACK and po not in ATTACK and po not in (HIT,) + STUN:
            started = "attack"
        elif ok == THROW and po != THROW:
            started = "throw"
        elif ow in JUMPS and self.o[0] not in JUMPS:
            started = "jump_f" if ow in JUMP_F else "jump_o"
        elif ok == 0x20 and (ow & 0xFF) in (0x10, 0x11, 0x12, 0x14) and not (po == 0x20 and (self.o[0] & 0xFF) in (0x10, 0x11, 0x12, 0x14)):
            started = "dash"
        if self.probe is not None:
            c, until = self.probe
            if started in ("attack", "throw"):
                self.ctx[c].add(0)
                self.probe = None
            elif started in ("jump_f", "jump_o"):
                self.ctx[c].add(1)
                self.probe = None
            elif tick > until:
                self.ctx[c].add(None)
                self.probe = None

        # neutral: both on the ground and able to act, near each other
        if gap <= NEAR and mf and (of or started):
            d = 0.5 ** (dt / 900.0)
            self.neutral = self.neutral * d + dt
            self.pose = [x * d for x in self.pose]
            self.starts = [x * d for x in self.starts]
            if of:
                p = (0 if ok == 0x00 else 1 if ok == 0x01 else 2 if ok in (0x08, 0x09) else 3 if ok in (0x0A, 0x0B)
                     else 4 if ow in (0x2000, 0x2002) else 5)
                self.pose[p] += dt
            if started:
                s = "special" if started == "attack" and gap > 250.0 else started
                self.starts[STARTS.index(s)] += 1.0
        self.m, self.o = (mw, mh), (ow, oh)

    def _probe(self, ctx: str, tick: int, live: bool) -> None:
        if live:
            self.probe = (ctx, tick + PROBE)

    def _contact(self, side: int, blocked: bool, t: int) -> None:
        """side 0: the bot was touched, 1: he was."""
        if side == 0:
            self.contact = (3 if blocked else 2, t)
            self.his = [x for x in self.his if t - x < 120] + [t]
            if self.move is not None:
                self.move = (self.move[0], self.move[1], 2 if blocked else 1)
            if self.attack is not None:
                self._mine("stuffed")
        else:
            self.contact = (1 if blocked else 0, t)
            self.my = [x for x in self.my if t - x < 120] + [t]
            if self.attack is not None:
                self._mine("blocked" if blocked else "hit")

    def _mine(self, what: str) -> None:
        k = OUTCOMES.index(what)
        self.mine.add(k)
        self.mine_last.add(k)
        self.attack = None

    # ------------------------------------------------------------------------------------------------
    def his_left(self) -> int | None:
        """Ticks until his move lets him act, by the game's own numbers; 0 = free, None = not known."""
        if self.opp_free:
            return 0
        if self.move is None:
            return None
        h, t0, touched = self.move
        r = attack_props.row(self.char, self.trait, h)
        if r is None:
            return None
        n = r.block if touched == 2 else r.hit if touched == 1 else r.miss
        return max(0, t0 + n - self.tick) if n > 0 else None

    def vector(self) -> np.ndarray:
        t = self.tick or 0
        v = [min(1.0, self.me_free / 60.0), min(1.0, self.opp_free / 60.0), 0.0, 0.0, 0.0, 0.0, 1.0,
             min(1.0, sum(1 for x in self.his if t - x < 120) / 6.0), min(1.0, sum(1 for x in self.my if t - x < 120) / 6.0)]
        left = self.his_left()
        adv = 0.0
        if self.contact is not None and t - self.contact[1] <= 150:
            v[2 + self.contact[0]] = 1.0
            v[6] = (t - self.contact[1]) / 150.0
            mine = self.freed[0] if self.me_free and (self.freed[0] or 0) >= self.contact[1] else t
            his = self.freed[1] if self.opp_free and (self.freed[1] or 0) >= self.contact[1] else t + (left or 0)
            adv = max(-2.0, min(2.0, (his - mine) / 20.0))
        v += [adv, 0.0 if left is None else min(1.0, left / 60.0), 0.0 if left is None else 1.0,
              min(1.0, self.round_t / 3600.0), min(1.0, self.neutral / 900.0)]
        v += [(x + p * 180.0) / (self.neutral + 180.0) for x, p in zip(self.pose, PRIOR_POSE)]
        v += [min(2.0, 60.0 * (x + p * 4.0) / (self.neutral + 240.0)) for x, p in zip(self.starts, PRIOR_START)]
        for c in CONTEXTS:
            v += self.ctx[c].get()
        v += self.levels.get() + self.mine.get() + self.mine_last.get()
        v += [min(2, self.rounds[0]) / 2.0, min(2, self.rounds[1]) / 2.0]
        return np.array(v, dtype=np.float32)


def sides(row, player: int):
    """(tick, me, opp) of a recorded row (mkx/runner.raw_row) for the bot as `player` (0 or 1)."""
    def f(b, k):
        return row[b], row[b + 3], row[b + 4], row[b + 5], row[b + 7], row[k], row[k + 1]
    p1, p2 = f(1, 19), f(9, 21)
    return (row[0], p1, p2) if player == 0 else (row[0], p2, p1)


def replay(raw, player: int, opp_char: str, opp_trait, at) -> np.ndarray:
    """The vector before each row index in `at` (ascending), i.e. with the rows before it fed."""
    m = FightMemory(opp_char, opp_trait)
    out = np.zeros((len(at), SIZE), np.float32)
    rows, j = raw.tolist(), 0
    for i in range(len(rows) + 1):
        while j < len(at) and at[j] == i:
            out[j] = m.vector()
            j += 1
        if j >= len(at) or i == len(rows):
            break
        m.frame(*sides(rows[i], player))
    return out
