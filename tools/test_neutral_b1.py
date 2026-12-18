"""Checks for the neutral b+1 rule (12-11: no b+1 starter while he stands, crouches or walks free within 250;
PolicyBot.NEUTRAL_B1): fake game states.
    python tools/test_neutral_b1.py"""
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


SC, KN = "char_scorpion_a", "char_kano_a"


class Script:
    """Every frame the same: the bot at y 0, him `gap` away in action `act` with `flags`, attack phase `phase`."""

    def __init__(self, act=0x0000, gap=180.0, flags=0, phase=0, n=40):
        self.act, self.gap, self.flags, self.phase = act, gap, flags, phase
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
        me = Fighter(name=SC, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=0.0, z=0.0,
                     action=0, flags=0, phase=0, move_hash=0)
        op = Fighter(name=KN, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=self.gap, z=0.0,
                     action=self.act, flags=self.flags, phase=self.phase, move_hash=0)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=op)


class RecPad:
    kind = "test"

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        pass

    def release(self):
        pass

    def tap(self, *a, **k):
        pass


def env_at(script, frames=4):
    env = Env(script, RecPad())
    env.sync()
    while env.state.frame < 500 + frames:
        env.next_frame()
    return env


macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]
B1 = set(PolicyBot._NEUTRAL_B1_MOVES)


def new_bot(on=True):
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    bot.NEUTRAL_B1 = on
    return bot


def held(mask):
    return None if mask is None else {names[i] for i in np.flatnonzero(~mask)}


class Prefers:
    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[names.index("3")] = 2.0
        return q


check("the four b+1 starters are in the Hellfire set", B1 <= set(names), sorted(B1 - set(names)))
check("off by default (class)", PolicyBot.NEUTRAL_B1 is False)
for act, what in ((0x0000, "standing"), (0x0101, "crouching"), (0x2000, "walking"), (0x2001, "walking back")):
    m = new_bot().neutral_b1_mask(env_at(Script(act=act, gap=180.0)))
    check(f"him {what} free at 180: exactly the b+1 starters held", held(m) == B1, held(m))
check("him standing at 250: held (limit inclusive)", held(new_bot().neutral_b1_mask(env_at(Script(gap=250.0)))) == B1)
check("him standing at 260: no mask", new_bot().neutral_b1_mask(env_at(Script(gap=260.0))) is None)
check("him airborne (flag 8): no mask", new_bot().neutral_b1_mask(env_at(Script(flags=8))) is None)
for act, what in ((0x5200, "attacking"), (0x4A00, "in blockstun"), (0x4600, "in hitstun"), (0x0A01, "holding block"),
                  (0x6202, "getting up")):
    check(f"him {what}: no mask (the b+1 starters stay for punishes and pressure)",
          new_bot().neutral_b1_mask(env_at(Script(act=act, phase=3 if act == 0x5200 else 0))) is None)
check("flag off: no mask", new_bot(on=False).neutral_b1_mask(env_at(Script())) is None)
for want in sorted(B1):
    bot = new_bot()
    bot.policy = Prefers(want)
    pick = bot.act(env_at(Script()))
    check(f"act(): the network wants '{want}' into him standing at 180 -> another move ({names[pick]})",
          names[pick] not in B1, names[pick])
    check("... counted (applied 1, turned 1)", bot.neutral_b1_applied == 1 and bot.masked_neutral_b1 == 1,
          (bot.neutral_b1_applied, bot.masked_neutral_b1))
bot = new_bot()
bot.policy = Prefers("R_aura_b12_tight")
check("act(): R_aura_b12_tight into him in blockstun goes through",
      names[bot.act(env_at(Script(act=0x4A00)))] == "R_aura_b12_tight" and bot.masked_neutral_b1 == 0)
bot = new_bot()
bot.policy = Prefers("3")
check("act(): '3' into him standing goes through, not counted as turned",
      names[bot.act(env_at(Script()))] == "3" and bot.neutral_b1_applied == 1 and bot.masked_neutral_b1 == 0)
src = open("train.py", encoding="utf-8").read()
check("train.py: --neutral-b1 auto = on with --online",
      'bot.NEUTRAL_B1 = args.neutral_b1 == "on" or (args.neutral_b1 == "auto" and bool(args.online))' in src)
check("train.py: recorded in meta and the curve rows", 'meta["neutral_b1"]' in src and '"neutral_b1_picks"' in src)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
