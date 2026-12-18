"""Checks for the 12-14 anti-air gap rule with fake game states (no game needed):

    python tools/test_1214_air.py

Env.air_d2_under (train.py --air-d2-under 300, with --air-read): the answer to his forward jump is the d2 when his
take-off gap is from AIR_D2_FROM (100) to under air_d2_under; past it, and under 100, the air read chooses as before.
The d2 ban without the d2 anti-air leaves the d2 out, so the rule does nothing then. 0 (the default): nothing changes.
Env.set_aa_lead (train.py --aa-lead, default 10): the reflex anti-air's lead before his landing, the net delay added.
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import numpy as np  # noqa: E402

from mkx import movedata, projectiles  # noqa: E402
from mkx.actions import action_set, high_first  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, BO = "char_scorpion_a", "char_boraichodlc_a"
macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(name, y, action=0x0000, phase=0, move_hash=0):
    return Fighter(name=name, life=1.0, meter=1.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=phase, move_hash=move_hash)


class Script:
    """me_at(k) / opp_at(k): the bot and him at script frame k (k = 0 on the env's first frame)."""

    def __init__(self, me_at, opp_at, n=600):
        self.me_at, self.opp_at = me_at, opp_at
        self.f, self.f0, self.end = 499, 500, 500 + n

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        k = self.f - self.f0
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=self.me_at(k), p2=self.opp_at(k))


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


class Prefers:
    """A fake network: `name` best, then guard."""

    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[names.index("guard")] = 1.0
        return q


def new_env(me_at, opp_at, return_hold=False):
    r = Script(me_at, opp_at)
    env = Env(r, RecPad())
    env.return_hold = return_hold
    env.sync()
    env.next_frame()
    return env, r


def to(env, r, k):
    while r.f - r.f0 < k:
        env.next_frame()


def new_bot(policy=None, **flags):
    bot = PolicyBot(macros, policy=policy, epsilon=0.0)
    for name, v in flags.items():
        setattr(bot, name, v)
    return bot





class FakeAir:
    def __init__(self):
        self.asked = []

    def pick(self, gap, answers):
        self.asked.append(tuple(answers))
        return answers[0]


def air_env(gap, under=0.0, slowed=False, ban=False, aa=True, t=2):
    r = Script(lambda k: fighter(SC, 0.0), lambda k: fighter("char_reptile_a", 150.0,
                                                               0x5200 if slowed and 10 <= k < 71 else 0x0000,
                                                               1 if slowed and 10 <= k < 71 else 0,
                                                               0x6094831A if slowed and 10 <= k < 71 else 0), n=400)
    env = Env(r, RecPad())
    env.speedster = slowed
    env.sync()
    env.next_frame()
    to(env, r, 100)
    env.air = FakeAir()
    env.antiair_aura = (macros[names.index("flame_aura")], 16, 200.0)
    env.aura_left = lambda *a, **k: 0
    env.air_d2_under = under
    env.d2_ban, env.d2_antiair = ban, aa
    env._jump = (env._mono - t,)
    env._air_cur = {"done": False, "t0": env._jump[0], "pick": None, "aura": False, "gap": float(gap)}
    return env


check("Env.air_d2_under off by default (class)", Env.air_d2_under == 0.0)
check("AIR_D2_FROM is 100", Env.AIR_D2_FROM == 100.0)
env = air_env(150)
got = env._air_pick()
check("off: gap 150 -> the air read chooses (aura, d2, guard), aura here; nothing counted",
      got == "aura" and env.air.asked == [("aura", "d2", "guard")] and env.air_d2_rule == 0, (got, env.air.asked))
for gap, want_rule in ((99, False), (100, True), (150, True), (250, True), (299.9, True), (300, False), (340, False)):
    env = air_env(gap, under=300)
    got = env._air_pick()
    want = "d2" if want_rule else "aura"
    check(f"on (300): gap {gap} -> {want}{' by the rule, counted' if want_rule else ', the air read asked'}",
          got == want and env.air_d2_rule == (1 if want_rule else 0) and (not env.air.asked) == want_rule,
          (got, env.air_d2_rule, env.air.asked))
env = air_env(150, under=300)
a, b = env._air_pick(), env._air_pick()
check("settled once: asked again in the same jump, still d2, counted once", a == b == "d2" and env.air_d2_rule == 1,
      (a, b, env.air_d2_rule))
env = air_env(150, under=300, ban=True, aa=True)
check("the d2 ban with the d2 anti-air (online): d2 by the rule", env._air_pick() == "d2" and env.air_d2_rule == 1)
env = air_env(150, under=300, ban=True, aa=False)
got = env._air_pick()
check("the d2 ban without the d2 anti-air: no d2, the air read chooses between aura and guard, nothing counted",
      got == "aura" and env.air.asked == [("aura", "guard")] and env.air_d2_rule == 0, (got, env.air.asked))
env = air_env(150, under=300, t=5)
got = env._air_pick()
check("too late for the aura (5 frames after take-off): d2 by the rule", got == "d2" and env.air_d2_rule == 1, got)
env = air_env(320, under=300, t=5)
got = env._air_pick()
check("too late for the aura, gap 320: the air read chooses between d2 and guard", got == "d2"
      and env.air.asked == [("d2", "guard")] and env.air_d2_rule == 0, (got, env.air.asked))
env = air_env(150, under=300, slowed=True)
check("slowed by his Speedster, gap 150: d2 by the rule (no aura while slowed)",
      env.slowed(env.SPD_LEAD) and env._air_pick() == "d2" and env.air_d2_rule == 1)
env = air_env(150, under=300)
env.air = None
env._air_cur = None
check("no air read (env.air None, no jump watched): the rule does nothing", env._air_pick() is None)

# ---- the anti-air lead (--aa-lead)
check("Env.AA_LEAD is 10 (class)", Env.AA_LEAD == 10)
e3 = Env(Script(lambda k: fighter(SC, 0.0), lambda k: fighter("char_reptile_a", 150.0)), RecPad(), net_delay=3)
check("net delay 3: AA_LEAD 13 as before", e3.AA_LEAD == 13, e3.AA_LEAD)
e3.set_aa_lead(14)
check("set_aa_lead(14) with net delay 3: 17", e3.AA_LEAD == 17, e3.AA_LEAD)
e3.set_aa_lead(10)
check("set_aa_lead(10) with net delay 3: back to 13", e3.AA_LEAD == 13, e3.AA_LEAD)
e0 = Env(Script(lambda k: fighter(SC, 0.0), lambda k: fighter("char_reptile_a", 150.0)), RecPad())
e0.set_aa_lead(14)
check("set_aa_lead(14) without a net delay: 14", e0.AA_LEAD == 14, e0.AA_LEAD)
src = open(_os.path.join(_ROOT, "mkx", "env.py"), encoding="utf-8").read()
check("both anti-air fire times use self.AA_LEAD", src.count("fire_at = self._spd(need) + self.AA_LEAD + ") == 2)
import train  # noqa: E402
a0, a1 = train.parse_args(["--weights", "x.npz"]), train.parse_args(["--weights", "x.npz", "--aa-lead", "14"])
check("train.py: --aa-lead defaults to 10, takes 14", a0.aa_lead == 10 and a1.aa_lead == 14, (a0.aa_lead, a1.aa_lead))
a2 = train.parse_args(["--weights", "x.npz", "--air-d2-under", "300"])
check("train.py: --air-d2-under defaults to None (12-18: 300 online / takeover, 0 on copies), takes 300",
      a0.air_d2_under is None and a2.air_d2_under == 300.0)
_src = open(_os.path.join(_ROOT, "train.py"), encoding="utf-8").read()
check("train.py: the default resolves to 300 online / takeover, 0 on copies",
      "_d2u = 300.0 if (args.online or args.takeover) else 0.0" in _src)

print()
print("all ok" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
