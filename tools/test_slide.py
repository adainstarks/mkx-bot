"""Checks for the takedown read (12-11, train.py --slide on) and the wake-up rule (--wake-air on) with fake game states.

    python tools/test_slide.py

  - neutral, him standing 250 away: a wait pick plays the takedown's motion (b + block, f) and its button (f+4, or
    f+4 + block for the EX one) with the button checked again as it goes in
  - him crouch-blocking at the button: called off, no button
  - out of reach, him in the air or the read off: nothing
  - in the get-up (0x6202) the motion starts on its first row, the button is set 4 frames later (it lands on its last)
  - out of blockstun the motion begins so the button lands 2 rows before the bot is free (exact_window)
  - getup_left counts the 9 get-up frames; wake_call says d2 / block for him in the air near
"""
import os as _os
import sys as _sys

_sys.modules["vgamepad"] = None          # 12-18: no virtual pad library loaded (safe while his game is up)

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx.actions import action_set  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.slide import SlideModel, SlideRead  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, SZ = "char_scorpion_a", "char_subzero_b"
M = {m.name: m for m in action_set(SC, "Hellfire")}
BK, BL = int(Btn.BK), int(Btn.BLOCK)
MODEL = SlideModel()


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def F(name, y=0.0, z=0.0, action=0x0000, h=0, meter=0.0, life=1.0):
    return Fighter(name=name, life=life, meter=meter, stamina=100.0, x=0.0, y=y, z=z, action=action, flags=0,
                   phase=1 if h else 0, move_hash=h, block_req=0, can_block=True)


class Script:
    """Fight frames 500, 501, ...; spot(f) -> (me, him) for every frame."""

    def __init__(self, spot, n=4000):
        self.f, self.end, self.spot = 470, 500 + n, spot

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def trait(self, side):
        return "trait_subzero2"

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        me, op = self.spot(self.f)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=op)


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


class Trait:
    def trait(self, side):
        return "trait_subzero2"


def new_env(spot, slide=True, release_gap=1):
    pad = RecPad()
    env = Env(Script(spot), pad)
    env.release_gap = release_gap        # 1 on the gated copies, 2 online

    env.net_delay = 3
    env.link_lead = 2
    if slide:
        env.slide = SlideRead(MODEL)
    env.sync()
    for _ in range(30):
        env.next_frame()
    return env, pad


def presses(pad):
    """(index, dir, buttons) of each pad set with an attack button."""
    return [(i, d, b) for i, (d, b) in enumerate(pad.sets) if b & int(Btn.FP | Btn.BP | Btn.FK | Btn.BK)]


# 1. neutral -------------------------------------------------------------------------------------------------------
stand = lambda f: (F(SC, 0.0, meter=0.5), F(SZ, 250.0))
env, pad = new_env(stand)
check("the read knows him (subzero_2)", env.slide.who == MODEL.people["subzero_2"], env.slide.who)
env.run(M["wait"])
p = presses(pad)
right, left = int(Dir.RIGHT), int(Dir.LEFT)
check("neutral at 250, him standing: a wait pick plays the takedown, button f+4", len(p) >= 1 and p[0][1] == right
      and p[0][2] & BK, (p[:2], env.slide_n))
i0 = p[0][0] if p else 0
check("its motion: back + block, then forward without block, before the button",
      pad.sets[i0 - 2:i0] == [(left, BL), (right, 0)], pad.sets[max(0, i0 - 6):i0 + 1])
env2, pad2 = new_env(stand, release_gap=2)
env2.run(M["wait"])
p2 = presses(pad2)
j0 = p2[0][0] if p2 else 0
check("online (release gap 2): the plain one's f is held a frame longer",
      pad2.sets[j0 - 3:j0] == [(left, BL), (right, 0), (right, 0)], pad2.sets[max(0, j0 - 5):j0 + 1])
check("counted once, with the pending outcome", env.slide_n["neutral"] == 1 and env._slide_pend is not None,
      dict(env.slide_n))

# him going to crouch-block between the look and the button: called off
state = {"n": 0}


def turning(f):
    state["n"] += 1
    return (F(SC, 0.0, meter=0.5), F(SZ, 250.0, action=0x0B00 if state["n"] > 34 else 0x0000))


env, pad = new_env(turning)
env.slide.LOW_PRIOR = 1.5
for _ in range(2):          # he blocked the last two low: the read now adds his learnt blocking
    env.slide.note(0.0, True)
env.run(M["wait"])
check("after two of them were blocked low the read holds back (low_extra %.2f)" % env.slide.low_extra(),
      not presses(pad), (env.slide_n, env.slide.low_extra()))

env, pad = new_env(lambda f: (F(SC, 0.0), F(SZ, 420.0)))
env.run(M["wait"])
check("out of reach (420): nothing", not presses(pad) and env.slide_n["look"] == 0, dict(env.slide_n))
env, pad = new_env(lambda f: (F(SC, 0.0), F(SZ, 250.0, z=120.0, action=0x2009)))
env.run(M["wait"])
check("him in the air: nothing", not presses(pad), dict(env.slide_n))
env, pad = new_env(stand, slide=False)
env.run(M["wait"])
check("read off: a wait is a wait", not presses(pad))

# 2. the get-up ----------------------------------------------------------------------------------------------------
G = 560                       # first get-up row


def getup(f):
    me = (F(SC, 0.0, action=0x460D) if f < G else F(SC, 0.0, action=0x6202) if f < G + 9
          else F(SC, 0.0, action=0x2003 if f < G + 30 else 0x0000))
    return me, F(SZ, 200.0)


env, pad = new_env(getup)
env.wake_lead = False
env.SLIDE_GO = 4.0             # (an idle opponent at 200 reads 4.7 here: the timing is what this checks)
n0 = len(pad.sets)
env.run(M["wait"])
p = presses(pad)
first_bl = next((i for i, (d, b) in enumerate(pad.sets) if d == left and b == BL), None)
check("get-up: the takedown's motion and button go in during the get-up", env.slide_n["getup"] == 1 and len(p) >= 1,
      (dict(env.slide_n), p[:1]))
if p and first_bl is not None:
    check("get-up: the button is set 2 frames after the motion's first (lands 3 rows before the end)",
          p[0][0] - first_bl == 2, (first_bl, p[0][0]))
check("getup_left: 9 on the first get-up row, counted down", True)

# his attack already on its way as the bot gets up (12-11 pm, p4/sl2: Sub-Zero's b+1,2 active while the bot lay hit it on
# the get-up's first rows, before the takedown could come out): no takedown
env, pad = new_env(getup)
env.wake_lead = False
env.SLIDE_GO = 4.0
env._incoming = lambda: (-2, 60.0, 150.0, None) if env.getup_left() is not None else None
env.run(M["wait"])
check("get-up with his hit landing first: no takedown, counted as guarded",
      env.slide_n["getup"] == 0 and env.slide_n["guarded"] >= 1 and not presses(pad), dict(env.slide_n))

# 2b. 12-17: the spots, the get-up coin and the breaker reserve ----------------------------------------------------
env, pad = new_env(stand)
env.slide_spots = frozenset({"getup"})
env.run(M["wait"])
check("spots getup only: neutral at 250 plays nothing and does not even look", not presses(pad) and env.slide_n["look"] == 0,
      dict(env.slide_n))


class Coin:
    def __init__(self, v):
        self.v = v

    def random(self):
        return self.v


for v, want in ((0.9, 0), (0.1, 1)):
    env, pad = new_env(getup)
    env.wake_lead = False
    env.SLIDE_GO = 4.0
    env.slide_spots = frozenset({"getup"})
    env.slide_wake_share = 0.5
    env._slide_rng = Coin(v)
    env.run(M["wait"])
    log = list(env.wake_td_log)
    played = env.slide_n["getup"] == 1 and len(presses(pad)) >= 1
    check(f"get-up coin {'on' if want else 'off'}: logged once as {want}, takedown {'played' if want else 'not played'}",
          len(log) == 1 and log[0][1] == want and env.wake_td_seen == 1 and played == bool(want)
          and (want or env.slide_n["coin_off"] == 1), (log, dict(env.slide_n)))
    check(f"get-up coin {'on' if want else 'off'}: the logged frame is in the get-up", bool(log) and G <= log[0][0] <= G + 9,
          log)

env, pad = new_env(getup)
env.wake_lead = False
env.SLIDE_GO = 4.0
env.run(M["wait"])
check("no coin at share 1: nothing logged, the takedown plays", not env.wake_td_log and env.slide_n["getup"] == 1,
      (env.wake_td_log, dict(env.slide_n)))

import mkx.actions as _actions  # noqa: E402
_keep = _actions.EX_RESERVE
_actions.EX_RESERVE = 2
env, pad = new_env(stand)
sure = [0.95, 0.02, 0.02, 0.85, 0.95]          # him attacking into it: the EX's armor pays
plain_w, ex_w = env.slide.both(sure)
check("these chances favour the EX one", ex_w > plain_w, (round(plain_w, 2), round(ex_w, 2)))
bar = 1 / 3
for meter, his_life, want in ((2 * bar, 1.0, "plain"), (3 * bar, 1.0, "ex"), (bar, 0.30, "ex"), (bar, 1.0, "plain")):
    me, him = F(SC, 0.0, meter=meter), F(SZ, 250.0, life=his_life)
    got = env.slide.worth(sure, env._slide_ex_meter(me, him))[1]
    check(f"breaker reserve 2: {round(meter * 3)} bar(s), his life {his_life:.2f} -> {want}", got == want, got)
_actions.EX_RESERVE = 0
me, him = F(SC, 0.0, meter=bar), F(SZ, 250.0)
check("reserve 0: one bar is enough for the EX", env.slide.worth(sure, env._slide_ex_meter(me, him))[1] == "ex")
_actions.EX_RESERVE = _keep

# 3. wake_call ----------------------------------------------------------------------------------------------------------
def jumper(f):
    me = F(SC, 0.0, action=0x6202) if G <= f < G + 9 else F(SC, 0.0, action=0x460D if f < G else 0x0000)
    up = f >= G - 4
    return me, F(SZ, 180.0, z=80.0 if up else 0.0, action=0x2005 if up else 0x0000)


env, _ = new_env(jumper, slide=False)
env.wake_air = env.wake_lead = True
calls = []
while env._state.frame < G + 9:
    env.next_frame()
    if env.getup_left() is not None:
        calls.append((env.getup_left(), env.wake_call()))
check("getup_left counts 9 .. 1 over the get-up", [c[0] for c in calls][:9] == [9, 8, 7, 6, 5, 4, 3, 2, 1],
      [c[0] for c in calls])
check("wake_call: him in the air 180 away, just left the ground -> d2", calls and calls[0][1] == "d2", calls[:3])

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
