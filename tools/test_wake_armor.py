"""Checks for the get-up armor against Jason's loop (12-18, Env.WAKE_ARMOR, train.py --wake-armor) and the takedown's
motion-hold fix, with fake game states. No virtual pad is made (a recording pad), and vgamepad is kept out of the
import, so it is safe while his game is up.

    python tools/test_wake_armor.py

  - Jason's b+1 timed to hit 1 frame after the bot's get-up, a bar it may spend: the EX takedown (b + block, f,
    f+4 + block), its press landing (net delay 3) 1-6 rows before the get-up's end; the wake guard blocks standing
    while it may come (no fresh down)
  - the bar: with 2 bars and the 2-bar reserve nothing (the guard crouches as before); 3 bars, or closing (his life
    30%), or --wake-armor-bar any: it plays
  - not Jason, his Bear Hug (a grab: the jump), his hit landing before the armor, an attack not timed on the get-up,
    out of reach, the rule off: no takedown
  - the motion hold: a fresh down right before (d,b would read) holds nothing back any more: the takedown is called
    off, the guard comes back, and f is never held alone for more than 2 frames (online 12-17 it was held ~15)
"""
import os as _os
import sys as _sys

_sys.modules["vgamepad"] = None          # no virtual pad can be made by anything this imports
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import mkx.actions as _actions  # noqa: E402
from mkx import movedata  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, JA, SZ = "char_scorpion_a", "char_jason_a", "char_subzero_b"
M = {m.name: m for m in action_set(SC, "Hellfire")}
BL, BK = int(Btn.BLOCK), int(Btn.BK)
ATT = int(Btn.FP | Btn.BP | Btn.FK | Btn.BK)
RIGHT, LEFT, DOWN = int(Dir.RIGHT), int(Dir.LEFT), int(Dir.DOWN)
BAR = 1 / 3


def h_of(char, func):
    return next(int(k) for k, e in movedata._hashes(char).items() if e.get("func") == func)


B1 = h_of(JA, "attack1away")          # his b+1
BEAR = h_of(JA, "pFuncBearHug")
SZ_POKE = next(int(k) for k, e in movedata._hashes(SZ).items() if e.get("level") == "mid" and e.get("startup"))


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def F(name, y=0.0, z=0.0, action=0x0000, h=0, meter=0.0, life=1.0):
    return Fighter(name=name, life=life, meter=meter, stamina=100.0, x=0.0, y=y, z=z, action=action, flags=0,
                   phase=1 if h else 0, move_hash=h, block_req=0, can_block=True)


G = 560                       # the bot's first get-up row (0x6202 for 9 frames, free from G + 9)
KD = 520                      # knocked down (0x460D) from here


class Script:
    def __init__(self, spot, n=900):
        self.f, self.end, self.spot = 470, 500 + n, spot

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def trait(self, side):
        return "trait_jason1"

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
        self.script = None

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((int(direction), int(buttons), self.script.f if self.script else -1))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


def me_at(f, meter):
    if f < KD:
        return F(SC, 0.0, meter=meter)
    if f < G:
        return F(SC, 0.0, action=0x460D, meter=meter)
    if f < G + 9:
        return F(SC, 0.0, action=0x6202, meter=meter)
    return F(SC, 0.0, action=0x0000, meter=meter)


def loop_spot(meter=2 * BAR, his=JA, move=B1, start=G - 3, gap=170.0, life=1.0, z=0.0, end=G + 24):
    """His move from `start` to `end` (phase 1), standing `gap` away."""
    def spot(f):
        on = start <= f < end
        him = F(his, gap, z=z, action=0x5200 if on else 0x0000, h=move if on else 0, life=life)
        return me_at(f, meter), him
    return spot


def new_env(spot, hit_at=None, armor=True, any_bar=False, reserve=2):
    _actions.EX_RESERVE = reserve
    pad = RecPad()
    sc = Script(spot)
    pad.script = sc
    env = Env(sc, pad)
    env.release_gap = 2              # online
    env.net_delay = 3
    env.INT_LAG = Env.INT_LAG + 3
    env.link_lead = 2
    env.wake_guard = True
    env.WAKE_ARMOR = armor
    env.WAKE_ARMOR_ANY = any_bar
    if hit_at is not None:           # his first active frame (the sensory is not what this checks)
        env._incoming = lambda: ((hit_at - env._state.frame, 170.0, 200.0, None)
                                 if env.fighters()[1].move_hash else None)
    env.sync()
    while env._state.frame < KD - 10:
        env.next_frame()
    return env, pad


def play(env, until=G + 40):
    while env._state.frame < until:
        env.run(M["wait"])


def presses(pad):
    """Each attack press (its first frame: a held TAP is one press)."""
    out, prev = [], 0
    for d, b, f in pad.sets:
        if b & ATT and not prev & ATT:
            out.append((d, b, f))
        prev = b
    return out


def longest_f_alone(pad, f_dir):
    run = best = 0
    for d, b, _ in pad.sets:
        run = run + 1 if (d == f_dir and b == 0) else 0
        best = max(best, run)
    return best


# The bot faces right (it is at 0, he is at 170): f = RIGHT, b = LEFT.
# 1. the loop: his b+1 timed for the bot's first free frame +1 -------------------------------------------------------
HIT = G + 10
for meter, any_bar, life, want, what in ((2 * BAR, False, 1.0, False, "2 bars, reserve 2"),
                                         (3 * BAR, False, 1.0, True, "3 bars, reserve 2"),
                                         (BAR, False, 0.30, True, "1 bar, his life 30% (closing)"),
                                         (2 * BAR, True, 1.0, True, "2 bars, any bar"),
                                         (BAR, True, 1.0, True, "1 bar, any bar"),
                                         (0.2, True, 1.0, False, "0.6 bar, any bar")):
    env, pad = new_env(loop_spot(meter=meter, life=life), hit_at=HIT, any_bar=any_bar)
    play(env)
    p = presses(pad)
    ex = [x for x in p if x[0] == RIGHT and x[1] & BK and x[1] & BL]
    if want:
        ok = len(ex) == 1 and env.wake_armor_n["ex"] == 1
        check(f"{what}: the EX takedown (f+4+block) once", ok, (p, dict(env.wake_armor_n)))
        if ex:
            f_press = ex[0][2]
            land = f_press + 3                      # net delay 3: the row it lands on
            left_at_land = G + 9 - land
            check(f"{what}: its press lands {left_at_land} rows before the get-up's end (1-6)", 1 <= left_at_land <= 6,
                  (f_press, land))
            check(f"{what}: ... and on or before his hit's frame minus 1 (armor first)", land <= HIT - 1, (land, HIT))
            i = next(k for k, s in enumerate(pad.sets) if s[2] == f_press and s[1] & BK)
            check(f"{what}: its motion: back + block, forward, then the button", pad.sets[i - 2:i] ==
                  [(LEFT, BL, f_press - 2), (RIGHT, 0, f_press - 1)], pad.sets[max(0, i - 4):i + 1])
            stand = [s for s in pad.sets if KD <= s[2] < f_press - 2 and s[1] == BL]
            down = [s for s in pad.sets if KD <= s[2] < f_press - 2 and s[0] & DOWN]
            check(f"{what}: the wake guard blocked standing before it (no fresh down)", stand and not down,
                  pad.sets[:12])
            check(f"{what}: the pending outcome is the get-up armor's", env._slide_pend is not None
                  and env._slide_pend["src"] == "wake_armor" or any(x[1] == "wake_armor" for x in env.slide_log),
                  (env._slide_pend, env.slide_log[-1:]))
    else:
        guard = [s for s in pad.sets if G <= s[2] < G + 9]
        check(f"{what}: no takedown, the guard as before (crouch block in the get-up)",
              not ex and env.wake_armor_n["ex"] == 0 and guard and all(s == (DOWN, BL, s[2]) for s in guard),
              (p, guard[:4], dict(env.wake_armor_n)))

# 2. not for it ------------------------------------------------------------------------------------------------------
cases = (
    ("Sub-Zero's poke timed the same way", dict(his=SZ, move=SZ_POKE), HIT, {}),
    ("his Bear Hug (a grab: the jump, not the armor)", dict(move=BEAR), HIT, {}),
    ("his hit landing on the get-up's 4th row (before the armor)", dict(), G + 3, {}),
    ("his hit 20 frames after the get-up (not timed on it)", dict(start=G + 6, end=G + 40), G + 29, {}),
    ("him 420 away", dict(gap=420.0), HIT, {}),
    ("him in the air", dict(z=90.0), HIT, {}),
    ("the rule off", dict(), HIT, dict(armor=False)),
)
for what, kw, hit_at, ekw in cases:
    env, pad = new_env(loop_spot(meter=1.0, **kw), hit_at=hit_at, any_bar=True, **ekw)
    play(env)
    p = presses(pad)
    td = [x for x in p if x[0] == RIGHT and x[1] & BK]
    check(f"{what}: no takedown", not td and env.wake_armor_n["ex"] == 0, (p[:3], dict(env.wake_armor_n)))
    if what.startswith("his Bear Hug"):
        ups = [s for s in pad.sets if s[0] & int(Dir.UP)]
        check("his Bear Hug: the grab jump holds up instead", bool(ups), pad.sets[-12:])

# the window: with no net delay (copies) the press must still land in rows 1-6 before the end
env, pad = new_env(loop_spot(meter=1.0), hit_at=HIT, any_bar=True)
env.net_delay, env.INT_LAG = 0, Env.INT_LAG
play(env)
ex = [x for x in presses(pad) if x[0] == RIGHT and x[1] & BK]
check("net delay 0: one EX takedown, its press on a row 1-6 before the get-up's end",
      len(ex) == 1 and 1 <= G + 9 - ex[0][2] <= 6, (ex, dict(env.wake_armor_n)))

# 3. the motion hold no longer walks the bot forward ----------------------------------------------------------------
# a fresh down right before the motion (the guard crouched on the get-up's first row): d, b, f, 4 would read d,b,4.
env, pad = new_env(loop_spot(meter=1.0), hit_at=HIT, any_bar=True)
real = env._wake_guard
state = {"n": 0}


def guard_crouch_once():
    me, _ = env.fighters()
    if me.action == 0x6202 and state["n"] == 0:
        state["n"] = 1
        return (Dir.DOWN, Btn.BLOCK)
    return real()


env._wake_guard = guard_crouch_once
env.WAKE_ARMOR_WINDOW = (1, 6)
# look only from the 2nd get-up row, after the crouch
orig = env._wake_armor
env._wake_armor = lambda fr, acc, ob: orig(fr, acc, ob) if env.getup_left() is not None and env.getup_left() <= 8 else False
play(env)
p = presses(pad)
check("fresh down before it: the takedown is called off (no button), counted as held",
      not [x for x in p if x[1] & BK] and env.slide_n["held"] == 1, (p[:3], dict(env.slide_n), dict(env.wake_armor_n)))
check("... f is never held alone for more than 2 frames", longest_f_alone(pad, RIGHT) <= 2,
      longest_f_alone(pad, RIGHT))
last = {}
for s_ in pad.sets:
    last[s_[2]] = s_                 # what the pad holds through each frame (a release then a guard on one frame)
after = [last[f] for f in range(G + 3, G + 9) if f in last]
check("... and the guard is back for the rest of the get-up", after and all(s[1] & BL for s in after), after)

# the read's own get-up takedown (not Jason): the same hold, held f ~15 frames before; now called off
from mkx.slide import SlideModel, SlideRead  # noqa: E402

env, pad = new_env(loop_spot(meter=1.0, his=SZ, move=SZ_POKE, start=G - 1), hit_at=HIT, armor=False)
env.slide = SlideRead(SlideModel())
env.slide_spots = frozenset({"getup"})
env.slide.look = lambda kind: [0.95, 0.02, 0.02, 0.5, 0.5]
env.slide.worth = lambda q, m: (9.0, "ex")
env.slide.both = lambda q: (9.0, 9.0)
play(env)
p = presses(pad)
check("read's get-up takedown after the guard's fresh down: no button, held counted",
      not [x for x in p if x[1] & BK] and env.slide_n["held"] == 1, (p[:3], dict(env.slide_n)))
check("... f never held alone for more than 2 frames (was ~15 online 12-17)", longest_f_alone(pad, RIGHT) <= 2,
      longest_f_alone(pad, RIGHT))

# and with no fresh down (the guard had held down since he started, 20+ frames) it still plays
env, pad = new_env(loop_spot(meter=1.0, his=SZ, move=SZ_POKE, start=KD), hit_at=HIT, armor=False)
env.slide = SlideRead(SlideModel())
env.slide_spots = frozenset({"getup"})
env.slide.look = lambda kind: [0.95, 0.02, 0.02, 0.5, 0.5]
env.slide.worth = lambda q, m: (9.0, "ex")
env.slide.both = lambda q: (9.0, 9.0)
play(env)
ex = [x for x in presses(pad) if x[0] == RIGHT and x[1] & BK]
check("read's get-up takedown with an old down: plays, no hold", len(ex) == 1 and env.slide_n["held"] == 0,
      (ex, dict(env.slide_n)))

_actions.EX_RESERVE = 2
print()
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
