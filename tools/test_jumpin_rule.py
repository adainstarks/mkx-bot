"""Checks for the jump-in rule (12-09, train.py --jumpin-rule on) with fake game states:
no game needed.

    python tools/test_jumpin_rule.py

Env.jumpin_threat: he is in the air in his forward-jump arc (0x2004 / 0x2005) or attacking
in the air (above 20), within 330, not in a hit reaction, the bot on the ground.
PolicyBot.jumpin_mask: then only block / block_low / guard / wait / crouch / walk_b / d2 /
flame_aura / ex_flame_aura / teleport / ex_teleport / R_tele are allowed; not with the flag
off, not for a back jump that is not attacking, not from far, not when he is juggled, not
when the bot is in the air. Env.jumpin_stand: the guard stands while he is in the air near
(any own state), crouches by default otherwise. act() turns a network pick of an attack into
a kept move and counts it.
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


SC, KL = "char_scorpion_a", "char_kunglao_a"


def fighter(action=0x0000, y=0.0, name=SC, z=0.0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=z,
                   action=action, flags=0, phase=0, move_hash=0)


class Script:
    """Every frame the same: the bot at y 0 (height bot_z), him `gap` away at height z in `opp_act`."""

    def __init__(self, opp_act=0x2004, z=120.0, gap=200.0, bot_z=0.0, n=40):
        self.opp_act, self.z, self.gap, self.bot_z = opp_act, z, gap, bot_z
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
        return GameState(frame=self.f, ticks=self.f, timer=99,
                         p1=fighter(z=self.bot_z), p2=fighter(action=self.opp_act, y=self.gap, name=KL, z=self.z))


class RecPad:
    kind = "test"

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        pass

    def release(self):
        pass

    def tap(self, *a, **k):
        pass


def env_at(script, frames=8, stand=False):
    env = Env(script, RecPad())
    env.sync()
    while env.state.frame < 500 + frames:
        env.next_frame()
    env.jumpin_stand = stand
    return env


macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]
KEEP = set(PolicyBot._JUMPIN_KEEP)


def new_bot(on=True):
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    bot.JUMPIN_RULE = on
    return bot


def allowed_names(mask):
    return None if mask is None else {names[i] for i in np.flatnonzero(mask)}


check("the kept moves exist in the Hellfire set", KEEP <= set(names), sorted(KEEP - set(names)))
check("off by default (class)", PolicyBot.JUMPIN_RULE is False and Env.jumpin_stand is False)

env = env_at(Script())
check("forward jump (0x2004) at 120 up, 200 away: a threat", env.jumpin_threat())
m = new_bot().jumpin_mask(env)
check("... only the kept moves allowed", allowed_names(m) == KEEP, allowed_names(m))
check("... flag off: no mask", new_bot(on=False).jumpin_mask(env) is None)
check("later in the arc (0x2005): a threat", env_at(Script(opp_act=0x2005)).jumpin_threat())
check("dive kick / air attack (0x5200 at 150 up): a threat", env_at(Script(opp_act=0x5200, z=150.0)).jumpin_threat())
check("back jump (0x2006), not attacking: no threat", not env_at(Script(opp_act=0x2006)).jumpin_threat())
check("forward jump from 400 away: no threat", not env_at(Script(gap=400.0)).jumpin_threat())
check("forward jump at 330 exactly: a threat", env_at(Script(gap=330.0)).jumpin_threat())
check("juggled (0x4600 in the air): no threat", not env_at(Script(opp_act=0x4600)).jumpin_threat())
check("on the ground (z 0, 0x2004): no threat", not env_at(Script(z=0.0)).jumpin_threat())
check("attacking on the ground (0x5200, z 10): no threat", not env_at(Script(opp_act=0x5200, z=10.0)).jumpin_threat())
check("the bot in the air: no threat", not env_at(Script(bot_z=50.0)).jumpin_threat())

# the guard's stance
check("stand rule off: a plain forward jump is not an overhead threat", not env_at(Script()).overhead_threat())
check("stand rule on: forward jump near -> stand", env_at(Script(), stand=True).overhead_threat())
check("stand rule on: back jump near -> stand (Kung Lao dives from back jumps)",
      env_at(Script(opp_act=0x2006), stand=True).overhead_threat())
check("stand rule on: from 400 away -> no", not env_at(Script(gap=400.0), stand=True).overhead_threat())
check("stand rule on: he is on the ground walking -> no (crouch by default)",
      not env_at(Script(opp_act=0x2001, z=0.0), stand=True).overhead_threat())
check("stand rule on: juggled -> no", not env_at(Script(opp_act=0x4600), stand=True).overhead_threat())
check("air attack is an overhead threat with the rule off too (as before)",
      env_at(Script(opp_act=0x5200, z=150.0)).overhead_threat())


class Prefers:
    """A fake network whose best move is `name`, second best guard."""

    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[names.index("guard")] = 1.0
        return q


for attack in ("b+3,2,f+2", "3", "jump_f", "walk_f"):
    env = env_at(Script())
    bot = new_bot()
    bot.policy = Prefers(attack)
    pick = bot.act(env)
    check(f"act(): the network wants '{attack}' as he jumps in -> a kept move", names[pick] in KEEP, names[pick])
    check("... counted (applied 1, turned 1)", bot.jumpin_applied == 1 and bot.masked_jumpin == 1,
          (bot.jumpin_applied, bot.masked_jumpin))
env = env_at(Script())
bot = new_bot()
bot.policy = Prefers("d2")
check("act(): d2 goes through (the anti-air)", names[bot.act(env)] == "d2" and bot.masked_jumpin == 0)
env = env_at(Script(gap=400.0))
bot = new_bot()
bot.policy = Prefers("3")
check("act(): from 400 away the attack goes through", names[bot.act(env)] == "3" and bot.jumpin_applied == 0)
bot2 = new_bot(on=False)
bot2.policy = Prefers("3")
check("act() with the flag off: the attack goes through", names[bot2.act(env_at(Script()))] == "3")

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
