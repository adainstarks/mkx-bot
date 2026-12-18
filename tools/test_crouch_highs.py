"""Checks for the crouch highs mask (12-10): none of the network's picks
whose first hit is a high while he crouches as the bot sees him. Fake game states.
    python tools/test_crouch_highs.py"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import numpy as np  # noqa: E402

from mkx.actions import action_set, high_first  # noqa: E402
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
    """Every frame the same: the bot at y 0, him `gap` away in `opp_act`."""

    def __init__(self, opp_act=0x0000, phase=0, gap=120.0, n=40):
        self.opp_act, self.phase, self.gap = opp_act, phase, gap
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
                         p2=fighter(action=self.opp_act, y=self.gap, name=KL, phase=self.phase))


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
HF = high_first(SC, "Hellfire", names)


def off_names(mask):
    return None if mask is None else {names[i] for i in np.flatnonzero(~mask)}


def new_bot(on=True):
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    bot.CROUCH_HIGHS = on
    bot.set_high_first(HF)
    return bot


class Prefers:
    """A fake network whose best move is `name`, second best `then`."""

    def __init__(self, name, then="b+1,2"):
        self.i, self.j = names.index(name), names.index(then)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[self.j] = 1.0
        return q


check("off by default (class)", PolicyBot.CROUCH_HIGHS is False)
check("the high-first moves: 25 in the Hellfire set, the measured ones in it",
      len(HF) == 25 and {"3", "d2", "1", "2", "2,1", "1,2,3", "R_123", "R_aura_21", "spear"} <= HF, sorted(HF))
check("... and no mid, low, overhead, movement or guard",
      not ({"b+1,2", "f4", "b3", "d1", "d3", "d4", "R_aura_b12", "R_aura_f4", "R_b3", "R_tele", "teleport",
            "jump_f", "walk_f", "guard", "throw"} & HF))
check("the same list in costume j and b (costume-blind)",
      high_first("char_scorpion_j", "Hellfire", names) == HF == high_first("char_scorpion_b", "Hellfire", names))
for act, lbl in ((0x0100, "going down (0x100)"), (0x0101, "crouched (0x101)"), (0x0B00, "crouch block"),
                 (0x0901, "going into a crouch block"), (0x4B00, "crouch blockstun"), (0x5301, "in a crouching move (0x53)")):
    m = new_bot().crouch_high_mask(env_at(Script(opp_act=act)))
    check(f"him {lbl}: exactly the high-first moves out", off_names(m) == HF, None if m is None else len(off_names(m)))
for act, lbl in ((0x0000, "standing"), (0x0A01, "standing block"), (0x5200, "in a standing move"),
                 (0x4600, "in a hit reaction"), (0x460D, "lying flat"), (0x2004, "jumping"), (0x4A00, "standing blockstun")):
    check(f"him {lbl}: no mask", new_bot().crouch_high_mask(env_at(Script(opp_act=act))) is None)
check("flag off: no mask", new_bot(on=False).crouch_high_mask(env_at(Script(opp_act=0x0101))) is None)
bot = PolicyBot(macros, policy=None, epsilon=0.0)
bot.CROUCH_HIGHS = True
check("no high-first list set: no mask", bot.crouch_high_mask(env_at(Script(opp_act=0x0101))) is None)
for name in ("3", "d2", "2,1", "1,2,3~tele"):
    bot = new_bot()
    bot.policy = Prefers(name)
    pick = bot.act(env_at(Script(opp_act=0x0101)))
    check(f"act(): the network wants '{name}' on him crouched -> its next best (b+1,2, a mid)",
          names[pick] == "b+1,2", names[pick])
    check("... counted (applied 1, turned 1)", bot.crouch_highs_applied == 1 and bot.masked_crouch_highs == 1,
          (bot.crouch_highs_applied, bot.masked_crouch_highs))
    bot = new_bot()
    bot.policy = Prefers(name)
    pick = bot.act(env_at(Script(opp_act=0x0000)))
    check(f"act(): '{name}' on him standing goes through", names[pick] == name and bot.masked_crouch_highs == 0, names[pick])
bot = new_bot()
bot.policy = Prefers("d3")
check("act(): a low on him crouched goes through (nothing turned)",
      names[bot.act(env_at(Script(opp_act=0x0101)))] == "d3" and bot.masked_crouch_highs == 0)
# when every move left is a high, the mask steps aside (allowed(): an empty pick is never forced)
bot = new_bot()
only_high = np.zeros(len(names), dtype=bool)
only_high[sorted(names.index(n) for n in ("3", "2,1"))] = True
bot.reach = np.where(only_high, 1e6, -1e6)
ok = bot.allowed(env_at(Script(opp_act=0x0101)))
check("only highs reach: the mask steps aside, the highs stay allowed",
      ok is not None and set(names[i] for i in np.flatnonzero(ok)) == {"3", "2,1"} and bot._ch_ok is None,
      None if ok is None else sorted(names[i] for i in np.flatnonzero(ok)))
src = open("train.py", encoding="utf-8").read()
check("train.py: --crouch-highs, default off",
      'ap.add_argument("--crouch-highs", choices=("on", "off"), default="off"' in src
      and 'bot.CROUCH_HIGHS = args.crouch_highs == "on"' in src)
check("train.py: the list over every macro",
      "bot.set_high_first(high_first(mine.name, variation, [m.name for m in macros]))" in src)
check("train.py: recorded in meta and the curve rows", 'meta["crouch_highs"]' in src and '"crouch_highs_picks"' in src)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
