"""Which attack punishes a blocked or missed move best, from exact frames (12-11, Env.punish_exact).

The old choice went down a list ordered by one hit's damage with a start-up and one reach each, so a blocked -8 move
was answered with a lone b+4 (7%) where a 3 into the spear route earns 20% or more. Here every option has

  first   rows from its first attack row to its earliest usual contact (data/moves/punish_reach.json, measured on
          2.7 million recorded attacks),
  curve   the share that touch a recovering opponent by the gap on that first row, apart for a standing and a
          crouching recovery,
  time    the share of those touches that have come by each row, by gap, with his move's own shift where the
          recordings show one (a recovery that leans away),
  worth   what that opener earned online on average, combo breakers and knockouts included (% of a life bar).

An attack whose first row is the bot's `lead`-th free row (1 = the earliest) touches on lead + first. He can act again
`window` rows after the bot: recorded punishes that touched at least one row before that hit 99.9% of the time
(69,906 of them, 12-11), on the very row 97.5%, later 87% (and only because he was not blocking).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import attack_props

FILE = Path(__file__).resolve().parents[1] / "data" / "moves" / "punish_reach.json"
WHIFF_COST = 4.0          # % of a bar a punish that touches nothing gives away on average
MIN_WORTH = 1.0           # less than this: not worth leaving the guard
MIN_TOUCH = 0.6           # nor is a press that reaches him less often than this
# 12-11 22:2x, from the punish audit (data/agents/1211_2145_punish_audit), checked on every exact punish of the 12-11
# copies (9,605; scratchpad rules2/exact_out.py, gap at the press; the decision's gap in the exact_log agrees bin for
# bin): the 4 lands 96-98% up to a gap of 180, then 64% at 180-200 with the bot hit back within 30 rows 23% of the
# time, and 3% at 200-220 with it hit back 63% (185 tries, all Liu Kang's b+2, whose window is 11 rows). Its touch
# curve still says .81-.58 there. At the same gaps the 3 lands 94-99%, f+3 95-99% and the aura route 98%, none hit
# back more than 5%. So an option is not chosen from its MAX_GAP on.
MAX_GAP = {"4": 180.0}


@dataclass(frozen=True)
class Option:
    name: str             # the macro
    move: str             # its first attack, as the game names it
    worth: float          # % of a bar the opener earned online (breakers and knockouts included)
    hit: float            # % of its first hit alone
    high: bool = False    # passes over a crouching opponent
    aura: bool = False    # its route needs the Flame Aura to be off cooldown for `worth`
    bare: float = 0.0     # worth without the aura
    meter: float = 0.0    # bars it needs (one bar = .3334)


# Hellfire Scorpion. worth: online 12-10/11 true combos by opener (102 runs, 1,301 openers): b+1 22.6, 2 20.7, 3 20.1,
# d+2 13.1, b+4 6.6, d+4 2.9; 4 ~ spear, f+3 ~ spear and b+3 ~ spear from their lab routes (30.1, 28.1, 25.6) scaled as
# 3 ~ spear's online mean is to its lab route (.72). Without the aura the routes end in the spear (lab 26 to 28).
OPTIONS: dict[tuple[str, str], list[Option]] = {
    ("char_scorpion_a", "Hellfire"): [
        Option("R_aura_b12_tight", "attack1away", 22.6, 3.0, aura=True, bare=0.0),
        Option("b1", "attack1away", 22.0, 3.0, bare=19.0, aura=True),
        Option("4", "attack4", 21.5, 7.0, high=True, aura=True, bare=19.0),
        Option("R_aura_21_tight", "attack2", 20.7, 3.0, high=True, aura=True, bare=0.0),
        Option("2", "attack2", 18.5, 3.0, high=True),
        Option("3", "attack3", 20.1, 5.0, high=True, aura=True, bare=18.0),
        Option("f3", "attack3towards", 20.0, 5.0, aura=True, bare=18.0),
        Option("R_b3", "attack3away", 18.3, 3.0, aura=True, bare=16.5),
        Option("d2", "attack2down", 13.1, 14.0, high=True),
        Option("takedown", "pFuncTakedown", 11.0, 11.0),
        Option("b4", "attack4away", 6.8, 7.0),
        Option("d4", "attack4down", 3.0, 3.0),
        Option("d1", "attack1down", 2.0, 2.0),
        Option("R_spear", "pFuncSpear", 17.0, 3.0, aura=True, bare=15.0),
    ],
}


@lru_cache(maxsize=None)
def _data() -> dict:
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}


def touch(curve, gap: float) -> float:
    """The share touched at this gap: linear between the bins' far edges, 0 a step past the last one."""
    if not curve:
        return 0.0
    if gap <= curve[0][0]:
        return curve[0][1]
    for (g0, p0), (g1, p1) in zip(curve, curve[1:]):
        if gap <= g1:
            return p0 + (p1 - p0) * (gap - g0) / max(1e-6, g1 - g0)
    g, p = curve[-1]
    return max(0.0, p * (1.0 - (gap - g) / 10.0))


def in_time(times, gap: float, rows: int) -> float:
    """The share of the touches at this gap that have come `rows` rows after the option's first."""
    if rows < 0:
        return 0.0
    if not times:
        return 1.0
    e = next((c for g, c in times if gap <= g), times[-1][1])
    return 1.0 if rows >= len(e) else e[rows]


class PunishTable:
    def __init__(self, char: str, variation: str, macros):
        base = char[:-1] + "a" if str(char).startswith("char_") else char
        data = _data().get(f"{base}/{variation or ''}", {})
        self.late = data.get("late", {})
        self.times = {}                    # the bot's move: {"stand" / "crouch": times}
        by = {m.name: m for m in macros}
        self.options = []                  # (Option, macro, first, stand curve, crouch curve)
        for o in OPTIONS.get((base, variation or ""), []):
            e, m = data.get(o.move), by.get(o.name)
            if e is None or m is None or not e.get("stand"):
                continue
            self.options.append((o, m, int(e["first"]), e["stand"], e.get("crouch") or e["stand"]))
            self.times[o.move] = e.get("time", {})

    def __bool__(self) -> bool:
        return bool(self.options)

    def ranked(self, window: int, gap: float, *, lead: int = 1, crouching: bool = False, life: float = 1.0,
               aura: bool = True, meter: float = 0.0, lead_of=None, highs: float = 1.0,
               his: tuple | None = None, land: int = 0) -> list[tuple[float, Option, object, int, float, int]]:
        """(expected % of a bar, option, macro, first, share that touch, its start), best first: every option that
        touches at least a row before he is free. Its start is counted in rows from the bot's first free one, at least
        `lead`; land: the row he comes down on (he was blocked in the air): the first hit comes after it. window: his first free row minus the bot's; lead_of(macro): extra rows this
        macro needs (a special's motion) when they cannot be entered during the blockstun; highs: the share of their
        touch rate the bot's highs keep against this move (attack_props.high_share); his: (character, move hash), for
        the moves whose recovery the bot's attacks reach later than usual."""
        out = []
        own = {}
        if his is not None:
            own = self.late.get(attack_props.char_key(his[0]), {}).get(attack_props.fold(his[1]), {})
        for o, m, first, stand, crouch in self.options:
            if o.meter > meter + 1e-6 or gap >= MAX_GAP.get(o.name, 1e9):
                continue
            ld = max(lead, land + 1 - first) if land > 0 else lead
            ld += lead_of(m, ld) if lead_of else 0
            spare = window - 1 - ld - first - own.get(o.move, 0)     # rows to spare past its usual first touch
            if spare < 0:
                continue
            p = touch(stand, gap)
            if crouching:
                p = min(p, touch(crouch, gap))
            t = self.times.get(o.move, {})
            p *= in_time((t.get("crouch") if crouching else None) or t.get("stand"), gap, spare)
            if o.high:
                p *= highs
            w = o.worth if aura or not o.aura else o.bare
            if w <= 0.0 or p < MIN_TOUCH:
                continue
            w = min(w, 100.0 * life + 2.0)     # enough to end the round is enough: then the surest one
            v = p * w - (1.0 - p) * WHIFF_COST
            if v >= MIN_WORTH:
                out.append((v, o, m, first, p, ld))
        out.sort(key=lambda t: -t[0])
        return out
