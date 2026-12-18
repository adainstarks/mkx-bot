"""Checks for the far jump-in gate (12-12, train.py --far-jumpin on) with fake game states:
no game needed.

    python tools/test_far_jumpin.py

PolicyBot.far_jumpin_mask: no forward jump (jump_f) picked 180 or more away from him, whatever he
is doing, unless a projectile of his is out (jumping it); the neutral and back jumps are not its
(the jump gate's). act() turns a network pick of a gated forward jump into another move and
counts it; with the jump gate on too both count the turned pick.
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


def new_bot(on=True, gate=False):
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    bot.FAR_JUMPIN = on
    bot.JUMP_GATE = gate
    return bot


def off_names(mask):
    return None if mask is None else {names[i] for i in np.flatnonzero(~mask)}


check("jump_f is in the Hellfire set", "jump_f" in names)
check("off by default (class)", PolicyBot.FAR_JUMPIN is False and PolicyBot.FAR_JUMPIN_GAP == 180.0)
check("flag off: no mask", new_bot(on=False).far_jumpin_mask(env_at(Script(opp_act=0x0000, phase=0, gap=300.0))) is None)
for act, gap, want, lbl in ((0x0000, 150.0, None, "standing 150 away"),
                            (0x0000, 179.0, None, "standing 179 away"),
                            (0x0000, 180.0, {"jump_f"}, "standing 180 away exactly"),
                            (0x0100, 300.0, {"jump_f"}, "crouching 300 away"),
                            (0x2001, 420.0, {"jump_f"}, "walking 420 away"),
                            (0x4A00, 250.0, {"jump_f"}, "blocking 250 away"),
                            (0x5200, 250.0, {"jump_f"}, "his attack starting 250 away")):
    m = new_bot().far_jumpin_mask(env_at(Script(opp_act=act, phase=1 if act == 0x5200 else 0, gap=gap)))
    check(f"{lbl}: {'only the forward jump out' if want else 'no mask'}", off_names(m) == want, off_names(m))
check("him in the air 300 away: only the forward jump out",
      off_names(new_bot().far_jumpin_mask(env_at(Script(opp_act=0x2009, phase=0, z=100.0, gap=300.0)))) == {"jump_f"})
env = env_at(Script(opp_act=0x0000, phase=0, gap=300.0))
env.projectile_guard, env._proj_left = True, 5
check("standing 300 away with his projectile out: no mask (jumping it)", new_bot().far_jumpin_mask(env) is None)


class Prefers:
    """A fake network whose best move is `name`, second best guard."""

    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[names.index("guard")] = 1.0
        return q


bot = new_bot()
bot.policy = Prefers("jump_f")
got = names[bot.act(env_at(Script(opp_act=0x0000, phase=0, gap=300.0)))]
check("act(): the network wants jump_f with him 300 away -> guard", got == "guard", got)
check("... counted (applied 1, turned 1)", bot.far_jumpin_applied == 1 and bot.masked_far_jumpin == 1,
      (bot.far_jumpin_applied, bot.masked_far_jumpin))
bot = new_bot()
bot.policy = Prefers("jump_f")
got = names[bot.act(env_at(Script(opp_act=0x0000, phase=0, gap=150.0)))]
check("act(): jump_f with him 150 away goes through, nothing counted", got == "jump_f" and bot.far_jumpin_applied == 0, got)
for other in ("jump", "jump_b", "3"):
    bot = new_bot()
    bot.policy = Prefers(other)
    got = names[bot.act(env_at(Script(opp_act=0x0000, phase=0, gap=300.0)))]
    check(f"act(): '{other}' 300 away is not this gate's (goes through, nothing turned)",
          got == other and bot.masked_far_jumpin == 0, got)
bot = new_bot(gate=True)
bot.policy = Prefers("jump_f")
got = names[bot.act(env_at(Script(opp_act=0x5200, phase=1, gap=300.0)))]
check("act() with the jump gate on too, his attack starting 300 away: jump_f -> guard, both count it",
      got == "guard" and bot.masked_jump_gate == 1 and bot.masked_far_jumpin == 1, (got, bot.masked_jump_gate, bot.masked_far_jumpin))
bot = new_bot(on=False)
bot.policy = Prefers("jump_f")
check("act() with the flag off: jump_f 300 away goes through",
      names[bot.act(env_at(Script(opp_act=0x0000, phase=0, gap=300.0)))] == "jump_f")

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
