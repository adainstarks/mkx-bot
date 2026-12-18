"""Checks for the 12-16 wait guard (Env.WAIT_GUARD, train.py --wait-guard on) with a fake game: no copy needed.

    python tools/test_1216_waitguard.py

The act wait after a pick plays nothing while a press of the bot's is still on its way, and a guard's stance change
(standing to crouching block: a new stick direction) is such a press. A guard pick whose stance changed in its last
frames let go of block for net_delay + 1 frames before the next pick (tormentor 12-16: Jacqui's Air Ground Smash
got through 12 of 43 times in that gap). With the rule on the wait keeps the guard while the bot was blocking and he
is busy.
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx.actions import action_set  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, JJ = "char_scorpion_a", "char_jaxjr_a"
G = {m.name: m for m in action_set(SC, "Hellfire")}


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


class Script:
    """Fight frames 500, 501, ...: the bot standing at 0, Jacqui 60 away, in an attack while busy(f)."""

    def __init__(self, busy):
        self.f = 499
        self.busy = busy

    def frame(self):
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        on = self.busy(self.f)
        me = Fighter(name=SC, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=0.0, z=0.0,
                     action=0x0A01, flags=0, phase=0, move_hash=0)
        op = Fighter(name=JJ, life=1.0, meter=1.0, stamina=100.0, x=0.0, y=60.0, z=0.0,
                     action=0x5200 if on else 0x0000, flags=0, phase=1 if on else 0,
                     move_hash=0x874B2168 if on else 0, block_req=19 if on else -1, can_block=not on)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=op)


class RecPad:
    kind = "test"

    def __init__(self, script):
        self.sets, self.script = [], script

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((self.script.f, int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


def guard_then_wait(on: bool, busy=lambda f: True, switch_at=29):
    """One guard pick whose stance goes from standing to crouching on its frame `switch_at`; the pad sets after
    its 30 guard frames (the act wait), and the env."""
    script = Script(busy)
    pad = RecPad(script)
    env = Env(script, pad, net_delay=2)
    env.WAIT_GUARD = on
    env.sync()
    env.next_frame()
    start = script.f
    env.overhead_threat = lambda: script.f < start + switch_at
    env.run(G["guard"])
    after = [x for x in pad.sets if x[0] >= start + 30]
    return after, env, start


after, env, start = guard_then_wait(False)
check("rule off (as before): block let go in the wait after the stance change",
      any(b == 0 for _, _, b in after) and env.wait_guards == 0, after)
gap_off = sum(1 for _, _, b in after if b == 0)
after, env, start = guard_then_wait(True)
check("rule on: no frame without block in the wait", after and all(b & int(Btn.BLOCK) for _, _, b in after), after)
check("rule on: crouching (the stance after the change) through the wait",
      all(d == int(Dir.DOWN) for _, d, _ in after), after)
check("rule on: counted", env.wait_guards == len(after) and env.wait_guards == gap_off, (env.wait_guards, gap_off))
after, env, start = guard_then_wait(True, busy=lambda f: f < 529)
check("rule on, he is not busy any more (calm from the stance change on): the wait plays nothing, as before",
      after and all(b == 0 for _, _, b in after) and env.wait_guards == 0, after)
check("off by default", Env.WAIT_GUARD is False)
print("FAILS:", len(FAILS))
