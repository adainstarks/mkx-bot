"""Checks for the FBC push A/B switch (12-09, train.py --fbc-push on) with fake
game states: no game needed.

    python tools/test_fbc_push.py

With FBC_PUSH a pick of 2,1 is played as 2,1~fbc when the masks allow it (the
run's stamina, PolicyBot.FBC_STAMINA); not below that stamina, not with the
switch off, and no other pick changes.
"""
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


SC = "char_scorpion_a"


class Script:
    def __init__(self, stamina=100.0, gap=150.0, n=60):
        self.stamina, self.gap, self.f, self.end = stamina, gap, 499, 500 + n

    def read(self):
        me = Fighter(name=SC, life=1.0, meter=0.0, stamina=self.stamina, x=0.0, y=0.0, z=0.0,
                     action=0, flags=0, phase=0, move_hash=0)
        opp = Fighter(name="char_quanchi_a", life=1.0, meter=0.0, stamina=100.0, x=0.0, y=self.gap,
                      z=0.0, action=0, flags=0, phase=0, move_hash=0)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=opp)

    def frame(self):
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f


class RecPad:
    kind = "test"

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        pass

    def release(self):
        pass


def env_at(script, frame=520):
    env = Env(script, RecPad())
    env.sync()
    while env.state.frame < frame:
        env.next_frame()
    return env


macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]


class Prefers:
    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        return q


def bot_for(pick, on=True):
    bot = PolicyBot(macros, policy=Prefers(pick), epsilon=0.0)
    bot.FBC_PUSH = on
    return bot


check("2,1 and 2,1~fbc in the Hellfire set", "2,1" in names and "2,1~fbc" in names)
check("off by default (class)", PolicyBot.FBC_PUSH is False)
b = bot_for("2,1")
check("on, full stamina: 2,1 is played as 2,1~fbc", names[b.act(env_at(Script()))] == "2,1~fbc")
check("... counted", b.fbc_pushed == 1, b.fbc_pushed)
b = bot_for("2,1")
low = PolicyBot.FBC_STAMINA - 20
check(f"on, stamina {low:g} (under FBC_STAMINA): 2,1 stays", names[b.act(env_at(Script(stamina=low)))] == "2,1")
check("... not counted", b.fbc_pushed == 0)
b = bot_for("2,1", on=False)
check("off: 2,1 stays", names[b.act(env_at(Script()))] == "2,1" and b.fbc_pushed == 0)
other = next(n for n in ("3", "1,2", "d2") if n in names)
b = bot_for(other)
check(f"on: another pick ('{other}') is untouched", names[b.act(env_at(Script()))] == other and b.fbc_pushed == 0)
b = bot_for("2,1~fbc")
check("on: a pick of 2,1~fbc itself is not counted as pushed", names[b.act(env_at(Script()))] == "2,1~fbc"
      and b.fbc_pushed == 0)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
