"""Checks for the Speedster rule with fake game states (no game needed):

    python tools/test_speedster.py

Env.speedster + PolicyBot.SPEEDSTER (train.py --speedster on): Reptile (Nimble)'s Speedster (pFuncSpeedster
0x6094831a, EX 0x297c069) slows the bot's start-ups from 50 frames after his cast starts (EX 30) to 287 (EX 262),
unless his hit reaction ends it first (before the onset: no slow at all). While slowed (SPD_LEAD = 6 frames
ahead): only guards, d2 (under D2_BAN as everywhere), the EX teleport and the X-ray are picked; no flame-aura
anti-air; the bot's start-ups count 1.5x in the punish, interrupt and anti-air timing. Off: nothing changes.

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



RP = "char_reptile_a"
SPD, SPDX = 0x6094831A, 0x0297C069


def reptile(cast_at=10, h=SPD, length=61, hit=None, y=150.0):
    """him: the cast from cast_at for `length` frames (0x5200 with its hash), hit reaction on frames hit=(a, b)"""
    def at(k):
        if hit and hit[0] <= k < hit[1]:
            return fighter(RP, y, 0x4600, 0, 0)
        if cast_at <= k < cast_at + length:
            return fighter(RP, y, 0x5200, 1, h)
        return fighter(RP, y, 0x0000, 0, 0)
    return at


def env_spd(opp_at, on=True, n=700):
    r = Script(lambda k: fighter(SC, 0.0), opp_at, n=n)
    env = Env(r, RecPad())
    env.speedster = on
    env.sync()
    env.next_frame()
    return env, r


def slow_at(env, r, ks, lead=0):
    out = {}
    for k in ks:
        to(env, r, k)
        out[k] = env.slowed(lead)
    return out


check("Env.speedster off by default", Env(Script(lambda k: fighter(SC, 0.0), lambda k: fighter(RP, 150.0)), RecPad()).speedster is False)
check("PolicyBot.SPEEDSTER off by default (class)", PolicyBot.SPEEDSTER is False)
check("the hashes are Reptile's Speedster (func pFuncSpeedster) and its EX (pFuncSpeedsterEX)",
      movedata._hashes(RP).get(SPD, {}).get("func") == "pFuncSpeedster"
      and movedata._hashes(RP).get(SPDX, {}).get("func") == "pFuncSpeedsterEX",
      (movedata._hashes(RP).get(SPD, {}).get("func"), movedata._hashes(RP).get(SPDX, {}).get("func")))

# ---- the window (cast at k=10)
env, r = env_spd(reptile(), on=False)
o = slow_at(env, r, (70, 200))
check("flag off: never slowed, nothing counted, start-ups as they are",
      not any(o.values()) and env.speedster_casts == 0 and env._spd(10) == 10, (o, env.speedster_casts))
env, r = env_spd(reptile())
o = slow_at(env, r, (40, 59, 60, 70, 200, 296, 297, 300))
check("plain cast at 10: counted once", env.speedster_casts == 1, env.speedster_casts)
check("plain: not slowed before the onset (k=40, 59), slowed from 60 (10+50) to 296, over at 297 (10+287)",
      not o[40] and not o[59] and o[60] and o[70] and o[200] and o[296] and not o[297] and not o[300], o)
env, r = env_spd(reptile())
o = slow_at(env, r, (53, 54), lead=6)
check("SPD_LEAD: slowed(6) from 6 frames before the onset (k=54, not 53)", not o[53] and o[54], o)
env, r = env_spd(reptile())
to(env, r, 100)
check("slowed: start-ups 1.5x rounded up (10 -> 15, 7 -> 11, 20 -> 30)",
      (env._spd(10), env._spd(7), env._spd(20)) == (15, 11, 30), (env._spd(10), env._spd(7), env._spd(20)))
to(env, r, 320)
check("after the window: start-ups as they are again", env._spd(10) == 10)
env, r = env_spd(reptile(h=SPDX, length=31))
o = slow_at(env, r, (35, 39, 40, 100, 271, 272))
check("EX cast at 10: slowed from 40 (10+30) to 271, over at 272 (10+262)",
      not o[35] and not o[39] and o[40] and o[100] and o[271] and not o[272] and env.speedster_casts == 1, o)

# ---- his hit ends it
env, r = env_spd(reptile(hit=(100, 130)))
o = slow_at(env, r, (90, 99, 101, 150))
check("hit in the window (k=100): slowed until then, over after; counted as hit",
      o[90] and o[99] and not o[101] and not o[150] and env.speedster_hit == 1, (o, env.speedster_hit))
env, r = env_spd(reptile(hit=(40, 70), length=30))
o = slow_at(env, r, (60, 80, 150))
check("hit during the cast, before the onset (k=40): no slow at all", not any(o.values()) and env.speedster_hit == 1,
      (o, env.speedster_hit))


def two_casts(k):
    if 10 <= k < 71:
        return fighter(RP, 150.0, 0x5200, 1, SPD)
    if 400 <= k < 461:
        return fighter(RP, 150.0, 0x5200, 1, SPD)
    return fighter(RP, 150.0)


env, r = env_spd(two_casts, n=900)
o = slow_at(env, r, (350, 449, 450, 600))
check("a second cast later (k=400): counted, slowed again from 450", env.speedster_casts == 2 and not o[350]
      and not o[449] and o[450] and o[600], (env.speedster_casts, o))

# ---- the reaction delay: the bot sees his cast 3 frames late; the window stays on his real frames
r = Script(lambda k: fighter(SC, 0.0), reptile(), n=700)
env = Env(r, RecPad(), reaction_delay=3)
env.speedster = True
env.sync()
env.next_frame()
o = slow_at(env, r, (59, 60, 296, 297))
check("reaction delay 3: the same window (60..296) on his frames", not o[59] and o[60] and o[296] and not o[297], o)

# ---- the picks
SPN = ("guard", "block", "block_low", "d2", "ex_teleport", "xray")
check("the kept picks are all in the Hellfire set", all(n in names for n in SPN), [n for n in SPN if n not in names])
env, r = env_spd(reptile())
to(env, r, 100)
ok = new_bot(SPEEDSTER=True).allowed(env)
base = new_bot().allowed(env)
base_names = set(names) if base is None else {names[i] for i in np.flatnonzero(base)}
check("slowed, rule on: only the kept picks the bot could make anyway (the X-ray needs the meter: 1 bar here)",
      ok is not None and {names[i] for i in np.flatnonzero(ok)} == set(SPN) & base_names and "xray" not in base_names,
      (sorted(names[i] for i in np.flatnonzero(ok)) if ok is not None else None, "xray" in base_names))
bot = new_bot(Prefers("spear"), SPEEDSTER=True)
got = names[bot.act(env)]
check("act(): the network wants the spear while slowed -> guard, counted",
      got == "guard" and bot.masked_speedster == 1 and bot.speedster_applied >= 1,
      (got, bot.masked_speedster, bot.speedster_applied))
bot = new_bot(Prefers("ex_teleport"), SPEEDSTER=True)
check("act(): the EX teleport stays allowed while slowed", names[bot.act(env)] == "ex_teleport")
bot = new_bot(Prefers("d2"), SPEEDSTER=True, D2_BAN=True, D2_BAN_AIR_OK=True)
check("act(): d2 under the d2 ban, him on the ground, slowed -> guard (the ban as everywhere)",
      names[bot.act(env)] == "guard")
bot = new_bot(Prefers("d2"), SPEEDSTER=True)
check("act(): d2 without the ban, slowed -> d2", names[bot.act(env)] == "d2")
bot = new_bot(Prefers("spear"))
check("act(), rule off, slowed: the spear goes through", names[bot.act(env)] == "spear")
env2, r2 = env_spd(reptile())
to(env2, r2, 30)
bot = new_bot(Prefers("spear"), SPEEDSTER=True)
check("act(), rule on, during his cast before the slow (k=30): the spear goes through",
      names[bot.act(env2)] == "spear" and bot.speedster_applied == 0)
env3, r3 = env_spd(reptile(), on=False)
to(env3, r3, 100)
bot = new_bot(Prefers("spear"), SPEEDSTER=True)
check("bot rule on but Env.speedster off: nothing applies (the spear goes through)", names[bot.act(env3)] == "spear")

# ---- the anti-air choice: no flame aura while slowed


class FakeAir:
    def __init__(self):
        self.asked = []

    def pick(self, gap, answers):
        self.asked.append(tuple(answers))
        return answers[0]


def air_choice(slowed_now):
    env, r = env_spd(reptile(cast_at=10 if slowed_now else 500), n=900)
    to(env, r, 100)
    env.air = FakeAir()
    env.antiair_aura = (macros[names.index("flame_aura")], 16, 200.0)
    env.aura_left = lambda *a, **k: 0
    env._jump = (env._mono - 2,)
    env._air_cur = {"done": False, "t0": env._jump[0], "pick": None, "aura": False, "gap": 120.0}
    return env._air_pick(), env.air.asked


got, asked = air_choice(False)
check("not slowed: the air read may answer with the aura (aura, d2, guard)", asked and asked[0][0] == "aura", asked)
got, asked = air_choice(True)
check("slowed: the air read answers with d2 or guard only", asked and asked[0] == ("d2", "guard") and got == "d2", asked)

# ---- the punish timing: a punisher with start-up 10 that just fits stops fitting while slowed
env, r = env_spd(reptile(), n=900)
to(env, r, 30)
m1 = macros[names.index("1")]
env.punishers = [(m1, 10, 999.0)]
env._blocked = None
me, opp = env.seen()
w = 10 + env.PUNISH_LAG + env._press_pre(m1.steps[0])
check("not slowed (k=30): a start-up 10 punisher fits a window of exactly its need", env._punish_could(me, opp, w))
to(env, r, 100)
me, opp = env.seen()
w = 10 + env.PUNISH_LAG + env._press_pre(m1.steps[0])
check("slowed (k=100): the same window is 5 short (15 needed)", not env._punish_could(me, opp, w)
      and env._punish_could(me, opp, w + 5), (w,))

print()
print("all ok" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
