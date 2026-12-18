"""Checks for the lie hold (12-10: the bot started 1,2,3 on a lying opponent): fake game states.
    python tools/test_lie_hold.py"""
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


SC, KL = "char_scorpion_a", "char_kunglao_a"


def fighter(action=0x0000, y=0.0, name=SC, z=0.0, phase=0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=z,
                   action=action, flags=0, phase=phase, move_hash=0)


class Script:
    """Every frame the same: the bot at y 0, him `gap` away at height z in `opp_act`, `phase`."""

    def __init__(self, opp_act=0x5200, phase=1, z=0.0, gap=200.0, n=40):
        self.opp_act, self.phase, self.z, self.gap = opp_act, phase, z, gap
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
                         p2=fighter(action=self.opp_act, y=self.gap, name=KL, z=self.z, phase=self.phase))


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




def off_names(mask):
    return None if mask is None else {names[i] for i in np.flatnonzero(~mask)}


FAM = set(PolicyBot._LIE_HOLD_MOVES)


def new_bot(on=True):
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    bot.LIE_HOLD = on
    return bot


class Prefers:
    """A fake network whose best move is `name`, second best guard."""

    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[names.index("guard")] = 1.0
        return q


check("the held moves exist in the Hellfire set", FAM <= set(names) and len(FAM) == 3, sorted(FAM - set(names)))
check("off by default (class); train.py turns it on online", PolicyBot.LIE_HOLD is False)
m = new_bot().lie_hold_mask(env_at(Script(opp_act=0x460D, phase=0, gap=150.0)))
check("him lying flat (0x460D): the 1,2,3 family out, nothing else", off_names(m) == FAM, off_names(m))
for act, lbl in ((0x6202, "getting up (0x6202)"), (0x2003, "just up (0x2003)"), (0x0000, "standing"),
                 (0x4600, "in a hit reaction (a juggle)"), (0x4A00, "blocking"), (0x0100, "crouching")):
    check(f"him {lbl}: no mask", new_bot().lie_hold_mask(env_at(Script(opp_act=act, phase=0, gap=150.0))) is None)
check("flag off: no mask", new_bot(on=False).lie_hold_mask(env_at(Script(opp_act=0x460D, phase=0))) is None)
for name in sorted(FAM):
    bot = new_bot()
    bot.policy = Prefers(name)
    pick = bot.act(env_at(Script(opp_act=0x460D, phase=0, gap=150.0)))
    check(f"act(): the network wants '{name}' on him lying -> guard", names[pick] == "guard", names[pick])
    check("... counted (applied 1, turned 1)", bot.lie_hold_applied == 1 and bot.masked_lie_hold == 1,
          (bot.lie_hold_applied, bot.masked_lie_hold))
    bot = new_bot()
    bot.policy = Prefers(name)
    pick = bot.act(env_at(Script(opp_act=0x6202, phase=0, gap=150.0)))
    check(f"act(): '{name}' at his get-up goes through", names[pick] == name and bot.masked_lie_hold == 0, names[pick])
bot = new_bot()
bot.policy = Prefers("d3")
check("act(): another attack on him lying goes through (d3, nothing turned)",
      names[bot.act(env_at(Script(opp_act=0x460D, phase=0, gap=150.0)))] == "d3" and bot.masked_lie_hold == 0)
src = open("train.py", encoding="utf-8").read()
check("train.py: --lie-hold auto = on with --online",
      'bot.LIE_HOLD = args.lie_hold == "on" or (args.lie_hold == "auto" and bool(args.online))' in src)
check("train.py: recorded in meta and the curve rows", 'meta["lie_hold"]' in src and '"lie_hold_picks"' in src)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
