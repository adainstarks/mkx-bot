"""Checks for the 12-13 evening rules with fake game states (no game needed):

    python tools/test_1213_rules.py

PolicyBot.TELE_CLOSE (train.py --tele-close): no ex_teleport / teleport / R_tele while his attack is in
its start-up or active frames under 200 away; they stay allowed from 200 on, in his recovery and when he
is not attacking. Env.return_hold + PolicyBot.RETURN_HOLD (train.py --return-hold): Kitana's EX glaive is
tracked from under projectiles.MIN_GAP, its guard lasts past the bot's first contact with it to its
return (or projectiles.RETURN_HOLD frames), and meanwhile the bot picks only guard / block / block_low /
wait / crouch. Both off: nothing changes (her plain glaive is not a returning throw either way).
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import numpy as np  # noqa: E402

from mkx import movedata, projectiles  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, KIT = "char_scorpion_a", "char_kitana_m"
macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]
TELES = [names.index(n) for n in ("ex_teleport", "teleport", "R_tele") if n in names]


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(name, y, action=0x0000, phase=0, move_hash=0):
    return Fighter(name=name, life=1.0, meter=1.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=phase, move_hash=move_hash)


class Script:
    """me_at(k) / opp_at(k): the bot and him at script frame k (k = 0 on the env's first frame)."""

    def __init__(self, me_at, opp_at, n=400):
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


def teles_ok(ok):
    return ok is None or all(ok[i] for i in TELES)


# ---- the close teleport rule
check("TELE_CLOSE off by default (class)", PolicyBot.TELE_CLOSE is False)
check("the three teleports are in the Hellfire set", len(TELES) == 3, len(TELES))
for y0, act, ph, want in ((150.0, 0x5200, 1, False), (190.0, 0x5300, 2, False), (199.0, 0x5200, 1, False),
                          (200.0, 0x5200, 1, True), (260.0, 0x5200, 1, True), (150.0, 0x5200, 3, True),
                          (150.0, 0x0000, 0, True)):
    env, r = new_env(lambda k: fighter(SC, 0.0), lambda k, y0=y0, a=act, p=ph: fighter(KIT, y0, a, p))
    got = teles_ok(new_bot(TELE_CLOSE=True).allowed(env))
    check(f"rule on, him {y0:.0f} away, action {act:#06x} phase {ph}: teleports "
          f"{'allowed' if want else 'not allowed'}", got == want)
env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(KIT, 150.0, 0x5200, 1))
check("rule off, him 150 away in start-up: teleports allowed (nothing else rules them out here)",
      teles_ok(new_bot().allowed(env)))
for want_pick in ("ex_teleport", "teleport", "R_tele"):
    bot = new_bot(Prefers(want_pick), TELE_CLOSE=True)
    env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(KIT, 150.0, 0x5200, 1))
    got = names[bot.act(env)]
    check(f"act(): the network wants {want_pick} 150 away in his start-up -> guard, counted",
          got == "guard" and bot.masked_tele_close == 1 and bot.tele_close_applied >= 1,
          (got, bot.masked_tele_close, bot.tele_close_applied))
bot = new_bot(Prefers("ex_teleport"))
env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(KIT, 150.0, 0x5200, 1))
check("act(), rule off: the network's ex_teleport goes through", names[bot.act(env)] == "ex_teleport")
bot = new_bot(Prefers("ex_teleport"), TELE_CLOSE=True)
env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(KIT, 300.0, 0x5200, 1))
check("act(), rule on, 300 away: ex_teleport goes through", names[bot.act(env)] == "ex_teleport")

# ---- the return hold
hs = movedata._hashes(KIT)
EXG = [h for h, e in hs.items() if projectiles.move_name(e).startswith("pFuncGlaiveTossEX")]
PLAIN = [h for h, e in hs.items() if projectiles.move_name(e) == "pFuncGlaiveToss"]
check("Kitana's EX glaive and plain glaive hashes found", bool(EXG) and bool(PLAIN), (len(EXG), len(PLAIN)))
EX, PL = (EXG or [0])[0], (PLAIN or [0])[0]
check("the EX glaive is a tracked projectile and comes back", projectiles.table(KIT).get(EX) is not None
      and projectiles.returns(KIT, EX))
check("the plain glaive is a tracked projectile that does not come back",
      projectiles.table(KIT).get(PL) is not None and not projectiles.returns(KIT, PL))
THROW, ANIM, OUT, RET = 10, 47, (25, 40), (70, 80)    # his throw at k=10 for 47 frames; contacts (blockstun)


def kit(y0, h, throw=THROW):
    return lambda k: fighter(KIT, y0, 0x5200 if throw <= k < throw + ANIM else 0x0000,
                             1 if throw <= k < throw + ANIM else 0, h if throw <= k < throw + ANIM else 0)


def bot_side(contacts=(OUT, RET)):
    return lambda k: fighter(SC, 0.0, 0x4A00 if any(a <= k < b for a, b in contacts) else 0x0000)


def run(y0, h, hold, ks, contacts=(OUT, RET)):
    env, r = new_env(bot_side(contacts), kit(y0, h), return_hold=hold)
    out = {}
    for k in ks:
        to(env, r, k)
        out[k] = (env.return_due(), env.projectile_out(), env.attack_coming())
    return env, out


env, o = run(140.0, EX, True, (45, 60, 72))
check("hold on, EX glaive from 140 (under MIN_GAP): tracked, still due after the first contact (k=45)",
      o[45][0] and o[45][1], o[45])
check("hold on: k=60, she is idle and the bot free: still due, passive moves guard (attack_coming)",
      o[60][0] and o[60][2], o[60])
check("hold on: after the return's contact (k=72): over", not o[72][0] and not o[72][1], o[72])
check("hold on: counted 1 tracked, 1 return met", env.return_tracked == 1 and env.return_contacts == 1,
      (env.return_tracked, env.return_contacts))
env, o = run(140.0, EX, False, (45, 60))
check("hold off, from 140: not tracked at all (as before)", not o[45][1] and not o[60][2], o)
env, o = run(160.0, EX, False, (45, 60))
check("hold off, from 160: tracking ends at the first contact, nothing guards at k=60 (the 12-13 bug)",
      not o[45][1] and not o[60][2], o)
env, o = run(160.0, EX, True, (60,))
check("hold on, from 160: k=60 guarded", o[60][0] and o[60][2], o)
env, o = run(160.0, EX, True, (75, 85), contacts=())
check("hold on, no contact at all: due to 70 frames after the throw (k=75 yes, k=85 no)",
      o[75][0] and not o[85][0] and not o[85][1], o)
env, o = run(160.0, PL, True, (45, 60))
check("hold on, plain glaive from 160: ends at its first contact as before", not o[45][1] and not o[60][2], o)

env, r = new_env(bot_side(), kit(150.0, EX), return_hold=True)
to(env, r, 60)
ok = new_bot(RETURN_HOLD=True).allowed(env)
allowed = {n for n, a in zip(names, ok)} if ok is None else {n for n, a in zip(names, ok) if a}
check("RETURN_HOLD on, due: only the hold picks allowed", ok is not None and allowed <= set(PolicyBot.RETURN_HOLD_PICKS)
      and "guard" in allowed, sorted(allowed))
check("RETURN_HOLD off by default (class)", PolicyBot.RETURN_HOLD is False)
for want_pick in ("2", "ex_teleport", "walk_f", "b+3,2"):
    env, r = new_env(bot_side(), kit(150.0, EX), return_hold=True)
    to(env, r, 60)
    bot = new_bot(Prefers(want_pick), RETURN_HOLD=True)
    got = names[bot.act(env)]
    check(f"act(): the network wants {want_pick} while the glaive is due -> guard, counted",
          got == "guard" and bot.masked_return_hold == 1, (got, bot.masked_return_hold))
env, r = new_env(bot_side(), kit(150.0, EX), return_hold=True)
to(env, r, 60)
check("act(), bot rule off: the network's 2 goes through", names[new_bot(Prefers("2")).act(env)] == "2")
env, r = new_env(bot_side(), kit(150.0, EX), return_hold=True)
to(env, r, 90)
check("act(), long after the return: the network's 2 goes through",
      names[new_bot(Prefers("2"), RETURN_HOLD=True).act(env)] == "2")

print(f"\n{len(FAILS)} failed" if FAILS else "\nall ok")
_sys.exit(1 if FAILS else 0)
