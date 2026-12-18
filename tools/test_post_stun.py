"""Checks for the post-stun guard (12-09, train.py --post-stun-guard on) with fake
game states: no game needed.

    python tools/test_post_stun.py

Env.out_of_stun: the bot left a standing hit reaction (0x4600 on the ground, 8+
frames) at most 3 frames ago; not after the single 0x46 frame a block opens
with, not after a knockdown's get-up (0x460D), not after an airborne reaction.
PolicyBot.post_stun_mask: then, with him free (standing, crouching, walking)
within 260, only block / block_low / guard are allowed; not with the flag off,
not when he is already attacking (the stuff gate and press guard handle that),
not from far away. act() turns a network pick of an attack into a block move
and counts it.
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import numpy as np  # noqa: E402

from mkx.actions import PASSIVE, action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


SC, QC = "char_scorpion_a", "char_quanchi_a"


def fighter(action=0x0000, y=0.0, name=SC, z=0.0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=z,
                   action=action, flags=0, phase=0, move_hash=0)


class Script:
    """frame -> (bot, opponent): the bot in reaction `react` on the frames in
    `stun` (at height z), free otherwise; the opponent `gap` away in `opp_act`."""

    def __init__(self, stun=range(510, 539), react=0x4600, z=0.0, gap=150.0, opp_act=0x0000, n=120):
        self.stun, self.react, self.z, self.gap, self.opp_act = set(stun), react, z, gap, opp_act
        self.f, self.end = 499, 500 + n

    def who(self, f):
        inr = f in self.stun
        return (fighter(action=self.react if inr else 0x0000, z=self.z if inr else 0.0),
                fighter(action=self.opp_act, y=self.gap, name=QC))

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        me, opp = self.who(self.f)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=opp)


class RecPad:
    kind = "test"

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        pass

    def release(self):
        pass

    def tap(self, *a, **k):
        pass


def env_at(script, frame):
    env = Env(script, RecPad())
    env.sync()
    while env.state.frame < frame:
        env.next_frame()
    return env


macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]
BLOCKS = {"block", "block_low", "guard"}


def new_bot(on=True):
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    bot.POST_STUN_GUARD = on
    return bot


def allowed_names(mask):
    return None if mask is None else {names[i] for i in np.flatnonzero(mask)}


check("the block moves exist in the Hellfire set", BLOCKS <= set(names), sorted(BLOCKS - set(names)))
check("off by default (class)", PolicyBot.POST_STUN_GUARD is False)

# reaction 510-538 (29 frames), free from 539
env = env_at(Script(), 538)
check("still in the reaction (538): not out of stun", not env.out_of_stun())
check("... no mask", new_bot().post_stun_mask(env) is None)
env.next_frame()
check("first free frame (539): out of stun", env.out_of_stun(), env._stun_exit)
m = new_bot().post_stun_mask(env)
check("... only block / block_low / guard allowed", allowed_names(m) == BLOCKS, allowed_names(m))
for f in (540, 541, 542):
    env.next_frame()
check("3 frames after (542): still applies", env.out_of_stun() and new_bot().post_stun_mask(env) is not None)
env.next_frame()
check("4 frames after (543): over", not env.out_of_stun() and new_bot().post_stun_mask(env) is None)

env = env_at(Script(), 539)
check("flag off: no mask", new_bot(on=False).post_stun_mask(env) is None)
env = env_at(Script(opp_act=0x5200), 539)
check("he is already attacking: not this rule (stuff gate / press guard)", new_bot().post_stun_mask(env) is None)
env = env_at(Script(opp_act=0x4600), 539)
check("he is in a hit reaction himself: no mask", new_bot().post_stun_mask(env) is None)
env = env_at(Script(opp_act=0x0100), 539)
check("he is crouching (kind 0x01): applies", new_bot().post_stun_mask(env) is not None)
env = env_at(Script(opp_act=0x2001), 539)
check("he is walking (kind 0x20): applies", new_bot().post_stun_mask(env) is not None)
env = env_at(Script(gap=400.0), 539)
check("from 400 away: no mask", new_bot().post_stun_mask(env) is None)
env = env_at(Script(stun=range(520, 521)), 522)
check("a single 0x46 frame (a block opening): no stun exit", not env.out_of_stun() and env._stun_exit is None)
env = env_at(Script(stun=range(510, 516)), 517)
check("6 frames of 0x4600: too short for it", env._stun_exit is None)
env = env_at(Script(react=0x460D), 539)
check("a knockdown's get-up (0x460D): no stun exit", env._stun_exit is None)
env = env_at(Script(z=60.0), 539)
check("an airborne reaction: no stun exit", env._stun_exit is None)


class Prefers:
    """A fake network whose best move is `name`."""

    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[names.index("guard")] = 1.0
        return q


attack = next(n for n in ("3", "d2", "1,2") if n in names)
env = env_at(Script(), 539)
bot = new_bot()
bot.policy = Prefers(attack)
pick = bot.act(env)
check(f"act(): the network wants '{attack}' right out of the reaction -> a block move",
      names[pick] in BLOCKS, names[pick])
check("... counted (applied 1, turned 1)", bot.post_stun_applied == 1 and bot.masked_post_stun == 1,
      (bot.post_stun_applied, bot.masked_post_stun))
env = env_at(Script(), 545)
pick = bot.act(env)
check(f"act(): 6 frames later '{attack}' goes through", names[pick] == attack, names[pick])
bot2 = new_bot(on=False)
bot2.policy = Prefers(attack)
env = env_at(Script(), 539)
check("act() with the flag off: the attack goes through", names[bot2.act(env)] == attack)
check("block moves are passive (the step guards)", BLOCKS <= set(PASSIVE))

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
