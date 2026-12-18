"""Checks for the predicted-timing picks (12-08;
mkx/env.py Env._predict_hold, OkiTables.predict_lie,
oki_gate.predict_plan, actions.press_lead, the per-knockdown arm in
PolicyBot.oki_timing_mask, train.py --predict-time) with fake game states:
no game needed.

    python tools/test_predict_time.py

A pick read on frame R lands its first hit on R + input delay + plan[0]; to
land it on his get-up start G + a it goes on R* = G + lead, lead = a - delay -
plan[0]. With lead < 0, R* comes before his get-up shows: G is predicted from
the most common lying length (the fake tables here: 60 frames 20 times, 75
frames 5 times). He lies from frame 500, so G = 560 when the prediction is
right; the pick comes at frame 505 (he has lain 6 frames).
"""
import copy
import os as _os
import sys as _sys
from types import SimpleNamespace

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import numpy as np  # noqa: E402

import train  # noqa: E402
from mkx import actions  # noqa: E402
from mkx.actions import Macro, Step, action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.oki_gate import (LIE, RISE, LieTracker, OkiGate, OkiTables, load_meaty,  # noqa: E402
                          predict_plan)
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC = "char_scorpion_a"
FK = int(Btn.FK)
ATTACK = int(Btn.FP | Btn.BP | Btn.FK | Btn.BK)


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


TB = OkiTables({"lie": {"training": {"-": {"60": 20, "75": 5}}, "online": {"-": {"45": 30}}},
                "active": {}, "otg": {}})
press3 = Macro("test_3", [Step(frames=3, buttons=Btn.FK)])
other3 = Macro("test_other", [Step(frames=3, buttons=Btn.FK)])


def downed_env(d0=500, d1=560, then=RISE, arm=True, plan=(9, -2), delay=3, tables=TB, pop="training",
               cause="-", name="test_3"):
    env = Env(Downed(d0, d1, then), RecPad())
    env.oki = LieTracker()
    env.predict_plan = {name: plan}
    env.predict_tables = tables
    env.predict_pop = pop
    env.predict_delay = delay
    env.sync()
    env.next_frame()
    while not env.oki.down:
        env.next_frame()
    for _ in range(5):            # he has lain a few frames when the pick comes
        env.next_frame()
    if arm:
        env.predict_arm = (env.oki.knockdowns, env.oki.start)
        env.predict_cause = cause
    return env


def first_press(env, mask=FK):
    return next((i for i, s in enumerate(env.pad.sets) if s[1] & mask), None)


def counts(env):
    return (env.predict_picks, env.predict_planned, env.predict_rise, env.predict_now, env.predict_dropped)


# ------------------------------------------------------------------ OkiTables.predict_lie
check("predict_lie: the most common length still possible and its share",
      TB.predict_lie("training", "-", 6), (60, 0.8))
check("... once he has lain 60, only the 75s are left", TB.predict_lie("training", "-", 60), (75, 1.0))
check("... fewer than MIN_LEFT lengths left (he lay 80): None", TB.predict_lie("training", "-", 80), None)
check("... an unknown population: None", TB.predict_lie("nobody", "-", 6), None)
check("... the population's own lengths ('online': 45)", TB.predict_lie("online", "-", 6), (45, 1.0))
TB2 = OkiTables({"lie": {"training": {"A": {"30": 6, "40": 6}, "B": {"50": 40}}}, "active": {}, "otg": {}})
check("... a tie goes to the shorter length", TB2.predict_lie("training", "A", 0), (30, 0.5))
check("... a cause with fewer than MIN_CAUSE knockdowns: all of the population's",
      TB2.predict_lie("training", "rare", 0), (50, 40 / 52))
tb = OkiTables.load()
check("the real oki tables: an online takedown is predicted at 51 frames, the CPU's at 66",
      (tb.predict_lie("online", "TakedownHit", 10)[0], tb.predict_lie("training", "TakedownHit", 10)[0]), (51, 66))

# ------------------------------------------------------------------ actions.press_lead, predict_plan
macros = action_set(SC, "Hellfire")
by = {m.name: m for m in macros}
check("press_lead: 0 for a macro that presses a button first (1,2,3~tele)", actions.press_lead(by["1,2,3~tele"]), 0)
motion = [m for m in macros if actions.press_lead(m) > 0 and any(s.buttons & ATTACK for s in m.steps)]
check("... a special's motion before its button counts (frames_to_hit = press_lead + start-up there)",
      bool(motion) and all(actions.frames_to_hit(m, 10) == actions.press_lead(m) + 10 for m in motion),
      [(m.name, actions.press_lead(m)) for m in motion[:4]])
g = OkiGate.for_macros(tb, macros)
meaty = load_meaty()
check("the meaty targets are there (tools/build_meaty_targets.py)", meaty is not None and bool(meaty.get("targets")))
plan = predict_plan(SC, "Hellfire", macros, g.hold_names, meaty)
check("predict_plan: 1,2,3~tele = (start-up 9, its measured target -2)", plan.get("1,2,3~tele"), (9, -2))
check("... a macro without a measured target aims its first hit at +9 (d1: start-up 6)", plan.get("d1"), (6, 9))
check("... only held macros (no Hell Fire, no OTG moves, no movement)",
      set(plan) <= g.hold_names and not ({"flame_aura", "b+1,2", "spear", "teleport", "walk_f"} & set(plan)),
      sorted(set(plan) - g.hold_names))
check("... every entry: press_lead + the move table's start-up",
      all(k == actions.press_lead(by[n]) + actions.starter_startup(SC, "Hellfire", n) for n, (k, _) in plan.items()))

# ------------------------------------------------------------------ Env._predict_hold
env = downed_env()
f0 = env.state.frame
check("setup: he lies, 6 frames lain at the pick (frame 505), armed for this knockdown",
      (env.seen()[1].action, env.oki.lain, f0, env.predict_arm), (LIE, 6, 505, (1, 500)))
out = env.run(press3)
k = first_press(env)
check("planned: lead = -2 - 3 - 9 = -14, R* = 560 - 14 = 546: nothing pressed until then, then 3 its 3 frames",
      k == 546 - f0 and all(s == (0, 0) for s in env.pad.sets[:k]) and env.pad.sets[k:k + 3] == [(0, FK)] * 3,
      (k, env.pad.sets[max(0, (k or 0) - 2):(k or 0) + 3]))
check("... counted: one pick, gone on the prediction, not aborted", (counts(env), out.aborted),
      ((1, 1, 0, 0, 0), False))
e = env.predict_log[-1] if env.predict_log else None
check("... logged: (500, lain 6, cause '-', predicted 60, share 0.8, move, a -2, lead -14, 'planned', waited 41, lying)",
      e, (500, 6, "-", 60, 0.8, "test_3", -2, -14, "planned", 41, LIE))

env = downed_env(d1=545)
out = env.run(press3)
check("he gets up at 545, before the planned 546: the pick goes on the frame after his get-up is read",
      (first_press(env), counts(env), env.predict_log[-1][8], env.predict_log[-1][10]),
      (545 - f0, (1, 0, 1, 0, 0), "rise", RISE))

env = downed_env(plan=(7, 12))
out = env.run(press3)
check("a target after his get-up (3: start-up 7, a 12, lead +2): waits for it, then 2 more frames",
      (first_press(env), counts(env), env.predict_log[-1][7:9]), (562 - f0, (1, 0, 1, 0, 0), (2, "rise")))

env = downed_env(d1=575)
out = env.run(press3)
check("he lies 75 (the long lie), predicted 60: it goes on the prediction while he lies (a human's meaty would too)",
      (first_press(env), counts(env), env.predict_log[-1][8], env.predict_log[-1][10], out.aborted),
      (546 - f0, (1, 1, 0, 0, 0), "planned", LIE, False))

env = downed_env(d1=575, plan=(7, 12))
env.run(press3)
check("... with a target after his get-up nothing is gambled: it waits for the real one (575 + 2)",
      (first_press(env), env.predict_log[-1][8]), (577 - f0, "rise"))

env = downed_env(d1=540, then=0x5200)
out = env.run(press3)
check("a wake-up attack at 540, before the press: dropped (aborted), nothing pressed",
      (out.aborted, first_press(env), counts(env), env.predict_log[-1][8:]),
      (True, None, (1, 0, 0, 0, 1), ("dropped", 540 - f0, 0x5200)))

env = downed_env(d1=540, then=0x0901)
out = env.run(press3)
check("straight from lying into a crouch-block: dropped", (out.aborted, first_press(env), env.predict_dropped),
      (True, None, 1))

env = downed_env(d1=540, then=0x2003)
out = env.run(press3)
check("free (0x2003) without his get-up seen: dropped", (out.aborted, env.predict_dropped), (True, 1))

env = downed_env(plan=(9, -60))
env.run(press3)
check("the moment had passed at the pick (lead -72): it goes at once, 'now', nothing waited",
      (first_press(env), counts(env), env.predict_log[-1][8:10]), (0, (1, 0, 0, 1, 0), ("now", 0)))

env = downed_env(tables=OkiTables({"lie": {"training": {"-": {"3": 20}}}, "active": {}, "otg": {}}))
env.run(press3)
check("no prediction left (every length shorter than his lying): waits for the get-up like the rise rule",
      (first_press(env), env.predict_log[-1][3], env.predict_log[-1][8]), (560 - f0, -1, "rise"))

env = downed_env(d1=700, plan=(7, 12))
out = env.run(press3)
check("waiting runs out after RISE_WAIT_MAX frames: dropped",
      (out.aborted, env.predict_dropped, env.predict_log[-1][9]), (True, 1, Env.RISE_WAIT_MAX))

for label, kw, mac in (("not armed", {"arm": False}, press3),
                       ("a macro not in the plan", {}, other3)):
    env = downed_env(**kw)
    env.run(mac)
    check(f"no hold: {label}", (first_press(env), env.predict_picks), (0, 0))
env = downed_env()
env.predict_arm = (9, 9)
env.run(press3)
check("no hold: armed for another knockdown", (first_press(env), env.predict_picks), (0, 0))
env = downed_env(d0=500, d1=503)
check("(setup: getting up at 503, the pick at 505 sees him rising)", env.seen()[1].action, RISE)
env.run(press3)
check("no hold: he is already getting up at the pick", (first_press(env), env.predict_picks), (0, 0))
env = downed_env()
env.sync()
check("sync() clears the arm", env.predict_arm, None)

env = downed_env(plan=plan["1,2,3~tele"], name="1,2,3~tele")
env.run(by["1,2,3~tele"])
check("the real 1,2,3~tele: its first press goes 14 frames before the predicted get-up (546)",
      first_press(env, ATTACK), 546 - f0)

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
                       fighters=lambda s=None: (st["me"], st["opp"]), oki=lying(32), rise_arm=None,
                       predict_arm=None, predict_cause=None)
bot = PolicyBot(macros, policy=None)
bot.oki_gate = g
bot.predict_share, bot.rise_share, bot.oki_share = 1.0, 1.0, 1.0
m = bot.oki_timing_mask(fenv, st["me"], st["opp"])
check("predict share 1: the predicted arm, no gate mask, the rule's arm off",
      (m, bot._oki_arm, fenv.rise_arm), (None, "predict", None))
check("... env.predict_arm = this knockdown, env.predict_cause = the bot's cause name",
      (fenv.predict_arm, fenv.predict_cause), ((fenv.oki.knockdowns, fenv.oki.start), bot._oki_cause))
check("... logged ('kd', first frame, gate off, 'predict')", bot.oki_log[-1], ("kd", 1000, False, "predict"))

bot = PolicyBot(macros, policy=None)
bot.oki_gate = g
bot.predict_share, bot.rise_share, bot.oki_share = 0.25, 1 / 3, 0.5
arms = []
for i in range(4000):
    fenv.oki = lying(32, start=5000 + 1000 * i)
    bot.oki_timing_mask(fenv, st["me"], st["opp"])
    arms.append(bot._oki_arm)
    kd = (fenv.oki.knockdowns, fenv.oki.start)
    if (bot._oki_arm == "predict") != (fenv.predict_arm == kd) or (bot._oki_arm == "rise") != (fenv.rise_arm == kd):
        arms[-1] = "bad"
share = {a: arms.count(a) / len(arms) for a in ("predict", "rise", "gate", "none", "bad")}
check("predict 0.25 + rise 1/3 + gate 0.5: a quarter each, env armed for the right one each time",
      all(abs(share[a] - 0.25) < 0.03 for a in ("predict", "rise", "gate", "none")) and share["bad"] == 0, share)

bot = PolicyBot(macros, policy=None)
bot.oki_gate = g
bot.predict_share, bot.rise_share, bot.oki_share = 0.0, 0.5, 0.5
ref = copy.deepcopy(bot._oki_rng)
same = True
for i in range(500):
    fenv.oki = lying(32, start=900000 + 1000 * i)
    bot.oki_timing_mask(fenv, st["me"], st["opp"])
    rise = bool(ref.random() < 0.5)
    on = not rise and bool(ref.random() < 0.5)
    same &= bot._oki_arm == ("rise" if rise else "gate" if on else "none")
check("predict share 0: the same coins as before it existed (no draw for it; rise, gate, none as the old code)", same)

noarm = SimpleNamespace(**{k: v for k, v in vars(fenv).items() if k not in ("predict_arm", "predict_cause")})
noarm.oki = lying(32, start=99999)
bot.predict_share = 1.0
check("an env without predict_arm (the learner's): no error, the arm drawn",
      (bot.oki_timing_mask(noarm, st["me"], st["opp"]), bot._oki_arm), (None, "predict"))

# ------------------------------------------------------------------ train.py flags
a = train.parse_args(["--predict-time", "--predict-time-share", "0.25"])
check("train.py: --predict-time and --predict-time-share", (a.predict_time, a.predict_time_share), (True, 0.25))
a = train.parse_args([])
check("... off by default (share 1.0 when on)", (a.predict_time, a.predict_time_share), (False, 1.0))

print("ALL PASS" if not FAILS else f"FAILURES: {len(FAILS)}: {FAILS}")
_sys.exit(1 if FAILS else 0)
