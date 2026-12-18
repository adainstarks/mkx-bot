"""Checks for the parry hold and the parry-end punish timing (12-11: Sub-Zero Unbreakable's Ice Parry):
fake game states.
    python tools/test_parry_hold.py"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import numpy as np  # noqa: E402

from mkx.actions import action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


from mkx import movedata  # noqa: E402

SC, SZ, KN = "char_scorpion_a", "char_subzero_k", "char_kano_k"


def hash_of(char, func):
    return next(h for h, e in movedata._hashes(char).items() if e.get("func") == func)


PARRY, PARRY_EX = hash_of(SZ, "pFuncIceParry"), hash_of(SZ, "pFuncIceParryEX")
HIGH, LOW = hash_of(KN, "pFuncHighParry"), hash_of(KN, "pFuncLowParry")
SLIDE = hash_of(SZ, "pFuncSlide")


def fighter(action=0x0000, y=0.0, name=SC, h=0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=1 if h else 0, move_hash=h)


class Script:
    """Every frame the same: the bot at y 0, him `gap` away in move `h`."""

    def __init__(self, name=SZ, h=PARRY, gap=150.0, n=80):
        self.name, self.h, self.gap = name, h, gap
        self.f, self.end = 499, 500 + n

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(),
                         p2=fighter(action=0x5300 if self.h else 0, y=self.gap, name=self.name, h=self.h))


class RecPad:
    kind = "test"

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        pass

    def release(self):
        pass

    def tap(self, *a, **k):
        pass


def env_at(script, frames=8):
    env = Env(script, RecPad())
    env.sync()
    while env.state.frame < 500 + frames:
        env.next_frame()
    return env


macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]
KEEP = set(PolicyBot._PARRY_KEEP)


def on_names(mask):
    return None if mask is None else {names[i] for i in np.flatnonzero(mask)}


def new_bot(on=True):
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    bot.PARRY_HOLD = on
    return bot


class Prefers:
    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[names.index("guard")] = 1.0
        return q


check("the kept moves exist in the Hellfire set", KEEP <= set(names), sorted(KEEP - set(names)))
check("off by default (class)", PolicyBot.PARRY_HOLD is False)
for h, lbl, end in ((PARRY, "Ice Parry", 36), (PARRY_EX, "EX Ice Parry", 36)):
    m = new_bot().parry_hold_mask(env_at(Script(SZ, h), frames=8))
    check(f"{lbl} 8 frames in: only the moves that do not attack", on_names(m) == KEEP, on_names(m))
    m = new_bot().parry_hold_mask(env_at(Script(SZ, h), frames=end - 4))
    check(f"{lbl} {end - 4} frames in: still held", on_names(m) == KEEP, on_names(m))
    check(f"{lbl} {end + 4} frames in (its end, he is stuck): no mask",
          new_bot().parry_hold_mask(env_at(Script(SZ, h), frames=end + 4)) is None)
for h, lbl, end in ((HIGH, "Kano High Parry", 30), (LOW, "Kano Low Parry", 22)):
    check(f"{lbl} 6 frames in: held", on_names(new_bot().parry_hold_mask(env_at(Script(KN, h), frames=6))) == KEEP)
    check(f"{lbl} {end + 3} frames in: no mask", new_bot().parry_hold_mask(env_at(Script(KN, h), frames=end + 3)) is None)
check("his slide: no mask", new_bot().parry_hold_mask(env_at(Script(SZ, SLIDE))) is None)
check("no move: no mask", new_bot().parry_hold_mask(env_at(Script(SZ, 0))) is None)
check("flag off: no mask", new_bot(on=False).parry_hold_mask(env_at(Script(SZ, PARRY))) is None)
for want in ("b4", "ex_hellfire", "throw_f", "R_tele", "b+3,2,f+2"):
    bot = new_bot()
    bot.policy = Prefers(want)
    pick = bot.act(env_at(Script(SZ, PARRY), frames=8))
    check(f"act(): the network wants '{want}' into the stance -> a move that does not attack", names[pick] in KEEP,
          names[pick])
    check("... counted (applied 1, turned 1)", bot.parry_hold_applied == 1 and bot.masked_parry_hold == 1,
          (bot.parry_hold_applied, bot.masked_parry_hold))
bot = new_bot()
bot.policy = Prefers("b4")
check("act(): 'b4' after the stance's active frames goes through",
      names[bot.act(env_at(Script(SZ, PARRY), frames=42))] == "b4" and bot.masked_parry_hold == 0)
env = env_at(Script(SZ, PARRY), frames=4)
opp = env.fighters()[1]
check("Env: the Ice Parry is a free move of 54 frames", env.free_move(opp) == 54, env.free_move(opp))
check("Env: its punish lands from frame 36 on (FREE_FROM)", env.free_from(opp) == 36, env.free_from(opp))
env = env_at(Script(SZ, SLIDE), frames=4)
check("Env: other moves keep FREE_FIRST_HIT", env.free_from(env.fighters()[1]) == Env.FREE_FIRST_HIT)
src = open("mkx/env.py", encoding="utf-8").read()
check("Env._free_punish waits for FREE_FROM", "wait = max(0, first_from - (elapsed + t_hit))" in src
      and "first_from = self.free_from(live)" in src)
src = open("train.py", encoding="utf-8").read()
check("train.py: --parry-hold auto = on with --online",
      'bot.PARRY_HOLD = args.parry_hold == "on" or (args.parry_hold == "auto" and bool(args.online))' in src)
check("train.py: recorded in meta and the curve rows", 'meta["parry_hold"]' in src and '"parry_hold_picks"' in src)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
