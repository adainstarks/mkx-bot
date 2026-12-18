"""Knockdown timing (12-08): attacks that would be over before he can get up.

The rule: only allow attacks on a downed opponent whose active
frames land as he wakes; else wait or block. Added after the 7-8 December online
night (378 bot attacks while he was down: 177 whiffed, 45 of those punished).

Two tables, built from the runs by tools/build_oki_tables.py into
data/moves/oki_tables.json:

  lie     the lying length (frames in 0x460D) of every knockdown, by the bot
          move that knocked him down (its movedata func: the bot's last move
          hash in the 40 frames before he lay down). Lying after a takedown is
          50-51 frames (147 of 178 online), sometimes 66 or 81 (30): the game
          state up to the rise is the same, so the earliest rise is taken as
          the 5th percentile of the lengths still possible, given how long he
          has lain already (rise_left).
  active  for each macro, the frame (from the decision's first frame) of the
          bot's last active frame when everything it throws whiffs: a string's
          later hits can land as he gets up even when the first hit cannot
          (1,2,3~tele: the 1 whiffs on him lying, the 3 meets his rise). The
          90th percentile over clean whiffs (bot free at the decision, nothing
          hit him, the bot not hit, he did not block): online runs as measured,
          training runs + 2 frames (online was up to 2 frames later).

A macro whose last active frame comes before the earliest rise can only whiff:
OkiGate.held_back lists those. Moves seen hitting him while he lies (the
tables' otg list: Flame Aura, EX Hell Fire, b+1,2 on the CPU...: his state
goes from lying straight to a hit reaction) are never held back.

He cannot be hit while rising (0x6202, 0-9 frames): 0 of 613 non-Hell-Fire
hits on a knockdown online landed in it, 152 on the first frame after it. The
end of lying is so the careful bound (the earliest he could be hit).

Held-out check (tables from the runs before 12-07 12:00): on the 7-8 December
online night (35 runs, 236 attacks while he lay) 19 held back, 18 whiffed,
1 hit (d3, 0.4%); on 135 training runs since, 25 held back, 23 whiffed, 2 hit
(1.6%). Most early whiffs stay: he took the long lie (66 or 81 frames after a
takedown, not 50-51), which no timing table can see coming at the decision.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

from mkx.pad import Btn

LIE = 0x460D                      # lying knocked down
RISE = 0x6202                     # getting up: 9 frames, nothing hits him; free on the next (0x2003)
WAKE = (0x460D, 0x6202)           # lying, rising (Env.WAKE_STATES)
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "moves" / "oki_tables.json"
MEATY_PATH = Path(__file__).resolve().parent.parent / "data" / "moves" / "meaty_targets.json"
MEATY_DEFAULT_A = 9               # his first hittable frame after the get-up start


class LieTracker:
    """His knockdown as the bot sees it, fed every frame (Env._push):
    `down` while he is in the down states (gaps of up to GAP frames out of them
    are the same knockdown: online rollback flicker), `lain` = frames he has
    spent lying (0x460D) so far, `cause` = the bot's move hash that knocked him
    down (its last non-zero move hash in the CAUSE_WINDOW frames up to the
    first down frame; 0 = none)."""
    GAP = 2
    CAUSE_WINDOW = 40
    RESET_DROP = 30       # Env.CLOCK_RESET: the fight frame dropping more than this = a new round
    MAX_SKIP = 20         # frames the reader may skip inside one knockdown (seen down on both sides)

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._hashes: deque[tuple[int, int]] = deque(maxlen=256)
        self.down = False
        self.lain = 0
        self.cause = 0
        self.knockdowns = 0
        self.start: int | None = None     # the knockdown's first down frame
        self._last_down: int | None = None
        self._prev: int | None = None
        self._prev_act = 0
        self._prev_down = False

    def update_me(self, frame: int, move_hash: int) -> None:
        """The bot's own move this frame."""
        if move_hash:
            self._hashes.append((int(frame), int(move_hash)))

    def update_opp(self, frame: int, action: int, alive: bool) -> None:
        """His state this frame (the frame the bot sees him in)."""
        frame, act = int(frame), int(action) & 0xFFFF
        step = frame - self._prev if self._prev is not None else 1
        if step < -self.RESET_DROP:
            self.reset()                      # the fight clock started again: a new round
            step = 1
        elif step <= 0:
            return                            # the same frame again, or a rollback step back
        prev_act, prev_down = self._prev_act, self._prev_down
        self._prev = frame
        is_down = bool(alive) and act in WAKE
        if is_down:
            # the same knockdown: seen down on both sides of frames the reader
            # skipped, or out of the down states for at most GAP frames (rollback
            # flicker). 12-08: a skip of more than 3 frames used to start a new
            # knockdown, lain from 0: too few frames lain makes his rise look
            # later and the gate hold back attacks that would land
            same = self.down and ((prev_down and step <= self.MAX_SKIP) or (
                self._last_down is not None and 0 < frame - self._last_down <= self.GAP + 1))
            if not same:
                self.down = True
                self.lain = 0
                self.knockdowns += 1
                self.start = frame
                self.cause = next((h for f, h in reversed(self._hashes)
                                   if frame - self.CAUSE_WINDOW < f <= frame), 0)
            if act == LIE:
                # frames skipped while he lay count as lying (too many frames
                # lain only makes the gate hold back less)
                self.lain += step if (prev_act == LIE and prev_down and step <= self.MAX_SKIP) else 1
            self._last_down = frame
        elif self.down and (self._last_down is None
                            or not 0 < frame - self._last_down <= self.GAP):
            self.down = False
        self._prev_act = act
        self._prev_down = is_down


class OkiTables:
    """data/moves/oki_tables.json (tools/build_oki_tables.py). The lying
    lengths are kept per population (online players, the training CPU): the
    CPU stays down longer after a takedown (median 65 frames, online 51) and
    the earliest rises differ by cause both ways, so the earlier of the two is
    used."""
    MIN_CAUSE = 10        # knockdowns of a cause before its own lengths are used
    MIN_LEFT = 3          # lengths still possible before an earliest rise is given

    def __init__(self, data: dict) -> None:
        self.data = data

        def arr(h):
            return np.repeat(np.array([int(k) for k in h], dtype=np.int64),
                             np.array([int(v) for v in h.values()], dtype=np.int64))
        self.lie = {pop: {c: arr(h) for c, h in causes.items()}
                    for pop, causes in (data.get("lie") or {}).items()}
        allv = [v for causes in self.lie.values() for v in causes.values() if len(v)]
        self.lie_all = np.sort(np.concatenate(allv)) if allv else np.zeros(0, dtype=np.int64)
        # every knockdown of a population (predict_lie's fallback for a rare cause)
        self.lie_pop = {pop: np.sort(np.concatenate([v for v in causes.values() if len(v)]))
                        for pop, causes in self.lie.items() if any(len(v) for v in causes.values())}
        self.active = {m: float(e["est"]) for m, e in (data.get("active") or {}).items()
                       if e.get("est") is not None}
        # moves seen hitting him while he lies (flame aura, b+1,2 on the CPU...):
        # never held back, they need no rise to land
        self.otg = {m for m, e in (data.get("otg") or {}).items() if e.get("otg")}

    @classmethod
    def load(cls, path: str | Path | None = None) -> "OkiTables | None":
        p = Path(path) if path else DEFAULT_PATH
        if not p.exists():
            return None
        return cls(json.loads(p.read_text()))

    def rise_left(self, cause: str | None, lain: int) -> float | None:
        """Frames from now to the earliest frame he can stop lying: the 5th
        percentile of the lying lengths after `cause` that are longer than
        `lain`, minus `lain`; the earliest over the populations with at least
        MIN_CAUSE knockdowns of that cause (and MIN_LEFT lengths still
        possible). A cause no population knows that well: all knockdowns.
        None when fewer than MIN_LEFT lengths are still possible."""
        best = None
        for causes in self.lie.values():
            v = causes.get(cause or "-")
            if v is None or len(v) < self.MIN_CAUSE:
                continue
            v = v[v > lain]
            if len(v) >= self.MIN_LEFT:
                left = float(np.percentile(v, 5)) - lain
                best = left if best is None else min(best, left)
        if best is not None:
            return best
        v = self.lie_all[self.lie_all > lain]
        if len(v) < self.MIN_LEFT:
            return None
        return float(np.percentile(v, 5)) - lain


    def predict_lie(self, pop: str, cause: str | None, lain: int) -> tuple[int, float] | None:
        """For the predicted-timing picks (Env._predict_hold): the most common
        lying length still possible (longer than `lain`) after `cause` in
        population `pop` ('training' = the CPU, 'online'), and its share of
        those lengths. The population's every knockdown when the cause has
        fewer than MIN_CAUSE; None when fewer than MIN_LEFT lengths are still
        possible or the population is unknown. Ties: the shorter length."""
        causes = self.lie.get(pop)
        if not causes:
            return None
        v = causes.get(cause or "-")
        if v is None or len(v) < self.MIN_CAUSE:
            v = self.lie_pop.get(pop, np.zeros(0, dtype=np.int64))
        v = v[v > lain]
        if len(v) < self.MIN_LEFT:
            return None
        vals, counts = np.unique(v, return_counts=True)
        i = int(np.argmax(counts))
        return int(vals[i]), float(counts[i]) / len(v)


def load_meaty(path: str | Path | None = None) -> dict | None:
    """data/moves/meaty_targets.json (tools/build_meaty_targets.py), None if missing."""
    p = Path(path) if path else MEATY_PATH
    return json.loads(p.read_text()) if p.exists() else None


def predict_plan(character: str, variation: str | None, macros, hold_names,
                 meaty: dict | None) -> dict[str, tuple[int, int]]:
    """{macro: (press_lead + start-up of its first hit, target a)} for the
    held macros whose first hit's start-up the move table knows (Env.
    predict_plan): a pick read on frame R hits on R + input delay + the
    first number; a = where that hit should land from his get-up start
    (meaty_targets.json, measured per macro; else MEATY_DEFAULT_A)."""
    from mkx import actions
    targets = (meaty or {}).get("targets") or {}
    default = int((meaty or {}).get("default_a", MEATY_DEFAULT_A))
    out = {}
    for m in macros:
        if m.name not in hold_names:
            continue
        su = actions.starter_startup(character, variation, m.name)
        if su is None:
            continue
        t = targets.get(m.name)
        out[m.name] = (actions.press_lead(m) + int(su), int(t["a"]) if t else default)
    return out


def exempt(name: str) -> bool:
    """Never held back: Hell Fire (its fire is meant to meet him getting up;
    319 of 349 timed Hell Fires on a downed opponent hit online) and the
    human / non-attack picks."""
    n = name.lower()
    return "hellfire" in n or n.startswith("oki_hf") or n == "human_control"


ATTACK_BTNS = int(Btn.FP | Btn.BP | Btn.FK | Btn.BK)     # Env.ATTACK_BTNS


def is_attack(macro) -> bool:
    """A macro that presses an attack button in any of its steps."""
    return any(int(s.buttons) & ATTACK_BTNS for s in macro.steps)


class OkiGate:
    """The macros (by index) that would be over before he can get up."""

    BUSY = (0x52, 0x53, 0x46, 0x42, 0x4A, 0x4B)
    BUSY_MARGIN = 2       # the bot still in its last move at the decision (free a frame later)

    def __init__(self, tables: OkiTables, names: list[str], attacks: list[bool]) -> None:
        self.tables = tables
        self.est = [(i, tables.active[n]) for i, n in enumerate(names)
                    if attacks[i] and not exempt(n) and n not in tables.otg and n in tables.active]
        # 12-08 rise-timed picks (Env._rise_hold, train.py --rise-time): every
        # attack but Hell Fire and the moves that can hit him on the ground
        # (the OTG table) waits for his get-up to show, then goes
        self.hold_names = frozenset(n for i, n in enumerate(names)
                                    if attacks[i] and not exempt(n) and n not in tables.otg)

    @classmethod
    def for_macros(cls, tables: OkiTables, macros) -> "OkiGate":
        return cls(tables, [m.name for m in macros], [is_attack(m) for m in macros])

    def held_back(self, opp_action: int, me_action: int, lain: int,
                  cause: str | None) -> list[int]:
        if int(opp_action) & 0xFFFF != LIE or not self.est:
            return []
        left = self.tables.rise_left(cause, lain)
        if left is None or left <= 0:
            return []
        margin = self.BUSY_MARGIN if (int(me_action) >> 8) & 0xFF in self.BUSY else 0
        return [i for i, e in self.est if e + margin < left]
