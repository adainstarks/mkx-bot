"""Checks for the close-spear rule (12-11: the bot speared a blocker right in front of it): fake game states.
    python tools/test_close_spear.py"""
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


FAM = set(PolicyBot._CLOSE_SPEAR_MOVES)


def new_bot(on=True):
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    bot.CLOSE_SPEAR = on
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
check("off by default (class)", PolicyBot.CLOSE_SPEAR is False)
for act, lbl in ((0x0B00, "blocking"), (0x4A00, "in blockstun"), (0x0000, "standing"), (0x0100, "crouching"),
                 (0x5200, "attacking"), (0x4600, "in a hit reaction"), (0x460D, "lying"), (0x2001, "walking")):
    m = new_bot().close_spear_mask(env_at(Script(opp_act=act, phase=0, gap=150.0)))
    check(f"him {lbl} at 150: the raw spears out, nothing else", off_names(m) == FAM, off_names(m))
for gap in (0.0, 249.0):
    m = new_bot().close_spear_mask(env_at(Script(opp_act=0x0000, phase=0, gap=gap)))
    check(f"him at {gap:.0f}: masked", off_names(m) == FAM, off_names(m))
for gap in (250.0, 400.0, 900.0):
    check(f"him at {gap:.0f}: no mask (spears from 250+ net positive)",
          new_bot().close_spear_mask(env_at(Script(opp_act=0x0B00, phase=0, gap=gap))) is None)
check("flag off: no mask", new_bot(on=False).close_spear_mask(env_at(Script(opp_act=0x0B00, phase=0, gap=150.0))) is None)
check("the spear strings are not held (2,1~spear, b+3~spear, f+4~spear stay)",
      not ({"2,1~spear", "b+3~spear", "f+4~spear"} & FAM) and {"2,1~spear", "b+3~spear", "f+4~spear"} <= set(names))
for name in sorted(FAM):
    bot = new_bot()
    bot.policy = Prefers(name)
    pick = bot.act(env_at(Script(opp_act=0x0B00, phase=0, gap=150.0)))
    check(f"act(): the network wants '{name}' at 150 -> not a raw spear", names[pick] not in FAM, names[pick])
    check("... counted (applied 1, turned 1)", bot.close_spear_applied == 1 and bot.masked_close_spear == 1,
          (bot.close_spear_applied, bot.masked_close_spear))
    bot = new_bot()
    bot.policy = Prefers(name)
    pick = bot.act(env_at(Script(opp_act=0x0B00, phase=0, gap=400.0)))
    # the fake fighters have no meter, so the meter rule holds ex_spear anyway: only this rule's count matters
    want = names[pick] == name or (name == "ex_spear" and bot._meter_ok is not None and not bot._meter_ok[names.index(name)])
    check(f"act(): '{name}' at 400 is not turned by this rule", want and bot.masked_close_spear == 0
          and bot.close_spear_applied == 0, names[pick])
bot = new_bot()
bot.policy = Prefers("d3")
check("act(): another attack from close goes through (d3, nothing turned)",
      names[bot.act(env_at(Script(opp_act=0x0B00, phase=0, gap=150.0)))] == "d3" and bot.masked_close_spear == 0)
bot = new_bot()
bot.policy = Prefers("2,1~spear")
check("act(): the 2,1~spear string from close goes through",
      names[bot.act(env_at(Script(opp_act=0x0000, phase=0, gap=150.0)))] == "2,1~spear" and bot.masked_close_spear == 0)
src = open("train.py", encoding="utf-8").read()
check("train.py: --close-spear auto = on with --online",
      'bot.CLOSE_SPEAR = args.close_spear == "on" or (args.close_spear == "auto" and bool(args.online))' in src)
check("train.py: recorded in meta and the curve rows", 'meta["close_spear"]' in src and '"close_spear_picks"' in src)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
