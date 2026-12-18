"""Checks for the rise-timed picks (12-08; mkx/env.py
Env._rise_hold, the per-knockdown arm in PolicyBot.oki_timing_mask,
OkiGate.hold_names, train.py --rise-time) with fake game states: no game
needed.

    python tools/test_rise_time.py

With the rule on for a knockdown, an attack picked while he lies (0x460D)
presses nothing until his get-up (0x6202) is seen and goes on the next frame;
if his lying ends any other way (a wake-up attack, straight into a
crouch-block) or the wait runs out, the pick is dropped (aborted). Hell Fire
and the moves that hit him on the ground are never held.
"""
import os as _os
import sys as _sys
from types import SimpleNamespace

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import numpy as np  # noqa: E402

import train  # noqa: E402
from mkx.actions import Macro, Step, action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.oki_gate import LIE, RISE, LieTracker, OkiGate, OkiTables  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC = "char_scorpion_a"
FK = int(Btn.FK)


def check(name, ok, detail=""):
    """check(name, condition[, detail]) or check(name, got, want): a second
    argument that is not a bool is compared with the third (12-08: written
    as got / want, those checks had only tested that `got` was truthy)."""
    if not isinstance(ok, (bool, np.bool_)):
        got, want = ok, detail
        ok = bool(got == want)
        detail = f"got {got!r}, want {want!r}"
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(y=0.0, action=0x0000):
    return Fighter(name=SC, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=0, move_hash=0)


class Downed:
    """P2 lies (0x460D) on frames [d0, d1); from d1 he gets up (0x6202, 9
    frames, then 0x2003 for 38, then stands), or with then= another state
    from d1 on (a wake-up attack 0x5200, a crouch-block 0x0901...)."""

    def __init__(self, d0, d1, then=RISE, n=600):
        self.f, self.end = 499, 500 + n
        self.d0, self.d1, self.then = d0, d1, then

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def p2(self):
        f = self.f
        if self.d0 <= f < self.d1:
            return LIE
        if f >= self.d1 and self.then != RISE:
            return self.then
        if self.d1 <= f < self.d1 + 9:
            return RISE
        if self.d1 + 9 <= f < self.d1 + 47:
            return 0x2003
        return 0x0000

    def read(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(0.0), p2=fighter(120.0, self.p2()))


class RecPad:
    kind = "test"

    def __init__(self):
        self.sets = []

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


press3 = Macro("test_3", [Step(frames=3, buttons=Btn.FK)])
wait5 = Macro("test_wait5", [Step(frames=5)])


def downed_env(d0=500, d1=560, then=RISE, arm=True, names=("test_3",)):
    env = Env(Downed(d0, d1, then), RecPad())
    env.oki = LieTracker()
    env.rise_hold_names = frozenset(names)
    env.sync()
    env.next_frame()
    while not env.oki.down:
        env.next_frame()
    for _ in range(5):            # he has lain a few frames when the pick comes
        env.next_frame()
    if arm:
        env.rise_arm = (env.oki.knockdowns, env.oki.start)
    return env


def first_press(env):
    return next((i for i, s in enumerate(env.pad.sets) if s[1] & FK), None)


# ------------------------------------------------------------------ Env._rise_hold
env = downed_env()
check("setup: he is seen lying, the tracker has the knockdown and the rule is armed for it",
      env.seen()[1].action == LIE and env.oki.down and env.rise_arm == (1, env.oki.start), (env.seen()[1].action, env.rise_arm))
f0 = env.state.frame
out = env.run(press3)
k = first_press(env)
check("he lies until 559, gets up at 560: nothing pressed until the get-up is seen, then 3 its 3 frames",
      k is not None and k == 560 - f0 and all(s == (0, 0) for s in env.pad.sets[:k])
      and env.pad.sets[k:k + 3] == [(0, FK)] * 3, (f0, k, env.pad.sets[max(0, k - 2):k + 3] if k else env.pad.sets[:3]))
check("... counted as held and fired, not aborted", (env.rise_holds, env.rise_fired, env.rise_dropped, out.aborted),
      (1, 1, 0, False))
e = env.rise_log[-1] if env.rise_log else None
check("... logged: first down frame 500, lain 6 at the hold, the move, fired, waited to the get-up, his state 0x6202",
      e is not None and e[0] == 500 and e[1] == 6 and e[2] == "test_3" and e[3] == "fired"
      and e[4] == 560 - f0 and e[5] == RISE, e)
check("... the press lands on his get-up's first frame + 1 (the frame after it is seen)",
      env.state.frame >= 563, env.state.frame)

env = downed_env(d1=600)
f0 = env.state.frame
env.run(press3)
k = first_press(env)
check("the long lie (gets up at 600): it simply waits longer", k == 600 - f0, (f0, k))

env = downed_env(then=0x5200)
out = env.run(press3)
check("a wake-up attack straight from lying (0x5200 at 560): the pick is dropped, nothing pressed",
      out.aborted and first_press(env) is None and (env.rise_holds, env.rise_fired, env.rise_dropped) == (1, 0, 1),
      (out.aborted, first_press(env), env.rise_holds, env.rise_fired, env.rise_dropped))
check("... logged as dropped with his state 0x5200", env.rise_log[-1][3:4] == ("dropped",) and env.rise_log[-1][5] == 0x5200,
      env.rise_log[-1])

env = downed_env(then=0x0901)
out = env.run(press3)
check("straight into a crouch-block (0x0901): dropped", out.aborted and first_press(env) is None
      and env.rise_dropped == 1, (out.aborted, first_press(env)))

env = downed_env(d1=10 ** 6)
f0 = env.state.frame
out = env.run(press3)
check(f"he never gets up: dropped after RISE_WAIT_MAX ({Env.RISE_WAIT_MAX}) frames",
      out.aborted and env.rise_log[-1][3] == "dropped" and env.rise_log[-1][4] == Env.RISE_WAIT_MAX
      and first_press(env) is None, env.rise_log[-1])

env = downed_env(arm=False)
env.run(press3)
check("rule not armed (rise_arm None): pressed at once", env.pad.sets[:3] == [(0, FK)] * 3 and env.rise_holds == 0,
      (env.pad.sets[:3], env.rise_holds))

env = downed_env()
env.rise_arm = (env.oki.knockdowns + 1, env.oki.start)
env.run(press3)
check("armed for another knockdown: pressed at once", env.pad.sets[:3] == [(0, FK)] * 3 and env.rise_holds == 0,
      env.pad.sets[:3])

env = downed_env(names=("flame_aura",))
env.run(press3)
check("the move is not in rise_hold_names (OTG / Hell Fire / rule off): pressed at once",
      env.pad.sets[:3] == [(0, FK)] * 3 and env.rise_holds == 0, env.pad.sets[:3])

env = downed_env(names=("test_3", "test_wait5"))
env.run(wait5)
check("a pick with no attack button: no hold", env.rise_holds == 0 and len(env.pad.sets) >= 5, (env.rise_holds,))

env = downed_env(d0=500, d1=506)
while env.seen()[1].action != RISE:
    env.next_frame()
env.run(press3)
check("he is already getting up (0x6202) at the pick: pressed at once", env.pad.sets[:3] == [(0, FK)] * 3
      and env.rise_holds == 0, env.pad.sets[:3])

env = downed_env()
env.sync()
check("sync() (a new fight / after a gap) clears the arm", env.rise_arm is None, env.rise_arm)

# ------------------------------------------------------------------ OkiGate.hold_names
tb = OkiTables.load()
check("the oki tables are there", tb is not None)
macros = action_set(SC, "Hellfire")
mnames = [m.name for m in macros]
g = OkiGate.for_macros(tb, macros)
held = g.hold_names
check("held: 1,2,3~tele, 1,2,3, d3, d1, d2, 3", {"1,2,3~tele", "1,2,3", "d3", "d1", "d2", "3"} <= held,
      sorted({"1,2,3~tele", "1,2,3", "d3", "d1", "d2", "3"} - held))
not_held = {"flame_aura", "ex_flame_aura", "ex_hellfire", "hellfire", "oki_hf", "b+1,2", "b3", "spear",
            "teleport", "walk_f", "block", "throw", "wait"} & set(mnames)
check("never held: Hell Fire, the OTG moves (flame aura, b+1,2, b3, spear, teleport) and non-attacks",
      not (held & not_held), sorted(held & not_held))
check("every held move presses an attack button and is not OTG",
      all(n not in tb.otg for n in held), sorted(n for n in held if n in tb.otg))

# ------------------------------------------------------------------ PolicyBot arms
TD = 0xAAAA


def sfighter(action, name=SC):
    return SimpleNamespace(action=action, y=0.0, life=1.0, stamina=100.0, meter=0.0, phase=0, block_req=0,
                           name=name, move_hash=0)


def lying(lain, start=1000):
    t = LieTracker()
    t.update_me(start - 1, TD)
    for i in range(lain):
        t.update_opp(start + i, LIE, True)
    return t


st = {"me": sfighter(0x0000), "opp": sfighter(LIE, "char_kitana_a")}
fenv = SimpleNamespace(seen=lambda: (st["me"], st["opp"]), obs=lambda: np.zeros(4), aura_left=lambda lead=0: 0,
                       net_delay=0, free=lambda: True, opponent_in_hitstun=lambda: False,
                       fighters=lambda s=None: (st["me"], st["opp"]), oki=lying(32), rise_arm=None)
bot = PolicyBot(macros, policy=None)
bot.oki_gate = g
bot.rise_share, bot.oki_share = 1.0, 1.0
m = bot.oki_timing_mask(fenv, st["me"], st["opp"])
check("rise share 1: the rule's arm, no gate mask", (m, bot._oki_arm), (None, "rise"))
check("... env.rise_arm = this knockdown", fenv.rise_arm, (fenv.oki.knockdowns, fenv.oki.start))
check("... logged ('kd', first frame, gate off, 'rise')", bot.oki_log[-1], ("kd", 1000, False, "rise"))
bot.oki_timing_mask(fenv, st["me"], st["opp"])
check("... same knockdown: no second draw", len(bot.oki_log), 1)

bot = PolicyBot(macros, policy=None)
bot.oki_gate = g
bot.rise_share, bot.oki_share = 0.0, 1.0
fenv.oki, fenv.rise_arm = lying(32), (9, 9)
m = bot.oki_timing_mask(fenv, st["me"], st["opp"])
check("rise share 0, gate share 1: the gate's arm (its mask), env.rise_arm cleared",
      (m is not None, bot._oki_arm, fenv.rise_arm, bot.oki_log[-1]), (True, "gate", None, ("kd", 1000, True, "gate")))

bot = PolicyBot(macros, policy=None)
bot.oki_gate = g
bot.rise_share, bot.oki_share = 0.5, 0.5
arms = []
for i in range(2000):
    fenv.oki = lying(32, start=5000 + 1000 * i)
    bot.oki_timing_mask(fenv, st["me"], st["opp"])
    arms.append(bot._oki_arm)
    if bot._oki_arm == "rise" and fenv.rise_arm != (fenv.oki.knockdowns, fenv.oki.start):
        arms[-1] = "bad"
share = {a: arms.count(a) / len(arms) for a in ("rise", "gate", "none", "bad")}
check("rise 0.5 + gate 0.5: about half the rule, a quarter the gate, a quarter neither, env armed each time",
      abs(share["rise"] - 0.5) < 0.04 and abs(share["gate"] - 0.25) < 0.04 and abs(share["none"] - 0.25) < 0.04
      and share["bad"] == 0, share)

noarm = SimpleNamespace(**{k: v for k, v in vars(fenv).items() if k != "rise_arm"})
noarm.oki = lying(32, start=99999)
bot.rise_share = 1.0
check("an env without rise_arm (the learner's): still no error, the arm drawn",
      (bot.oki_timing_mask(noarm, st["me"], st["opp"]), bot._oki_arm), (None, "rise"))

# ------------------------------------------------------------------ train.py flags
a = train.parse_args(["--rise-time", "--rise-time-share", "0.5"])
check("train.py: --rise-time and --rise-time-share", (a.rise_time, a.rise_time_share), (True, 0.5))
a = train.parse_args([])
check("... off by default (share 1.0 when on)", (a.rise_time, a.rise_time_share), (False, 1.0))

print("ALL PASS" if not FAILS else f"FAILURES: {len(FAILS)}: {FAILS}")
_sys.exit(1 if FAILS else 0)
