"""Checks for the jump gate (12-09, train.py --jump-gate on; question 11) with fake game states:
no game needed.

    python tools/test_jump_gate.py

PolicyBot.jump_gate_mask: while his attack is in start-up or active frames on the ground (his
0x52 / 0x53 in phase 1 or 2: the stuff gate's own trigger) no jump, jump_f or jump_b, at any
distance and over a projectile's throw too; while he is free on the ground (not attacking,
blocking or hit) farther than 110 no neutral jump (jump_f and jump_b stay), unless a projectile
of his is out. Nothing in his recovery, in the air (the jump-in rule's), blocking or hit, with
the flag off. act() turns a network pick of a gated jump into another move and counts it.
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
JUMPS = set(PolicyBot._JUMP_GATE_MOVES)


def new_bot(on=True):
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    bot.JUMP_GATE = on
    return bot


def off_names(mask):
    return None if mask is None else {names[i] for i in np.flatnonzero(~mask)}


check("the gated moves exist in the Hellfire set", JUMPS <= set(names), sorted(JUMPS - set(names)))
check("off by default (class)", PolicyBot.JUMP_GATE is False)

for act, ph, lbl in ((0x5200, 1, "his attack starting (0x5200 phase 1)"), (0x5200, 2, "active (phase 2)"),
                     (0x5300, 1, "a special starting (0x5300 phase 1)")):
    for gap in (120.0, 200.0, 420.0):
        m = new_bot().jump_gate_mask(env_at(Script(opp_act=act, phase=ph, gap=gap)))
        check(f"{lbl}, {gap:.0f} away: the three jumps out, nothing else", off_names(m) == JUMPS, off_names(m))
check("flag off: no mask", new_bot(on=False).jump_gate_mask(env_at(Script())) is None)
check("his recovery (phase 3): no mask", new_bot().jump_gate_mask(env_at(Script(phase=3))) is None)
check("his air attack (0x5200 at 150 up): no mask (the jump-in rule's)",
      new_bot().jump_gate_mask(env_at(Script(z=150.0))) is None)
for act, gap, want, lbl in ((0x0000, 200.0, {"jump"}, "standing 200 away"),
                            (0x0100, 300.0, {"jump"}, "crouching 300 away"),
                            (0x2001, 420.0, {"jump"}, "walking 420 away"),
                            (0x0000, 100.0, None, "standing 100 away (the punch reaches)"),
                            (0x0000, 110.0, None, "standing 110 away exactly"),
                            (0x4A00, 200.0, None, "blocking 200 away"),
                            (0x4600, 200.0, None, "in a hit reaction 200 away"),
                            (0x460D, 300.0, None, "knocked down 300 away")):
    m = new_bot().jump_gate_mask(env_at(Script(opp_act=act, phase=0, gap=gap)))
    check(f"{lbl}: {'only the neutral jump out' if want else 'no mask'}", off_names(m) == want, off_names(m))
check("his jump (0x2009, 100 up), 200 away: no mask",
      new_bot().jump_gate_mask(env_at(Script(opp_act=0x2009, phase=0, z=100.0))) is None)
env = env_at(Script(opp_act=0x0000, phase=0, gap=300.0))
env.projectile_guard, env._proj_left = True, 5
check("standing 300 away with his projectile out: no mask (jumping it)", new_bot().jump_gate_mask(env) is None)
env = env_at(Script(opp_act=0x5300, phase=1, gap=300.0))
env.projectile_guard, env._proj_left = True, 5
check("... but while he throws it (0x5300 phase 1): the three jumps out", off_names(new_bot().jump_gate_mask(env)) == JUMPS)


class Prefers:
    """A fake network whose best move is `name`, second best guard."""

    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[names.index("guard")] = 1.0
        return q


for jump in ("jump", "jump_f", "jump_b"):
    bot = new_bot()
    bot.policy = Prefers(jump)
    pick = bot.act(env_at(Script()))
    check(f"act(): the network wants '{jump}' as his attack starts -> guard", names[pick] == "guard", names[pick])
    check("... counted (applied 1, turned 1)", bot.jump_gate_applied == 1 and bot.masked_jump_gate == 1,
          (bot.jump_gate_applied, bot.masked_jump_gate))
bot = new_bot()
bot.policy = Prefers("jump")
check("act(): neutral jump with him standing 300 away -> guard",
      names[bot.act(env_at(Script(opp_act=0x0000, phase=0, gap=300.0)))] == "guard" and bot.masked_jump_gate == 1)
for want, gap in (("jump_f", 300.0), ("jump_b", 300.0)):
    bot = new_bot()
    bot.policy = Prefers(want)
    got = names[bot.act(env_at(Script(opp_act=0x0000, phase=0, gap=gap)))]
    check(f"act(): {want} with him standing {gap:.0f} away goes through", got == want and bot.masked_jump_gate == 0, got)
bot = new_bot()
bot.policy = Prefers("jump")
check("act(): neutral jump with him standing 100 away goes through",
      names[bot.act(env_at(Script(opp_act=0x0000, phase=0, gap=100.0)))] == "jump" and bot.jump_gate_applied == 0)
bot = new_bot(on=False)
bot.policy = Prefers("jump_f")
check("act() with the flag off: the jump goes through", names[bot.act(env_at(Script()))] == "jump_f")
bot = new_bot()
bot.policy = Prefers("3")
check("act(): an attack is not the jump gate's (3 goes through, nothing counted)",
      names[bot.act(env_at(Script()))] == "3" and bot.masked_jump_gate == 0)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
