"""Checks for the Bear Hug jump (12-18, Env.GRAB_JUMP, train.py --grab-jump) with fake game states. No virtual pad
is made (a recording pad), and vgamepad is kept out of the import, so it is safe while his game is up.

    python tools/test_grab_jump.py

  - the bot in blockstun as his Bear Hug starts: up with no buttons through the blockstun (the stun wait's block
    is not pressed), so the jump comes on its first free frame
  - the bot free in a guard pick: up until his grab is over, no block
  - in its get-up: up instead of the wake guard
  - not his Bear Hug (Back Breaker, a poke, another character), in hitstun, in the air, or the rule off: as before
"""
import os as _os
import sys as _sys

_sys.modules["vgamepad"] = None          # no virtual pad can be made by anything this imports
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx import movedata  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, JA, SZ = "char_scorpion_a", "char_jason_a", "char_subzero_b"
M = {m.name: m for m in action_set(SC, "Hellfire")}
UP, BL = int(Dir.UP), int(Btn.BLOCK)


def h_of(func):
    return next(int(k) for k, e in movedata._hashes(JA).items() if e.get("func") == func)


BEAR, BEAREX, BACKB = h_of("pFuncBearHug"), h_of("pFuncBearHugEX"), h_of("pFuncBackBreaker")
HIT = h_of("Hit_BearHug") if any(e.get("func") == "Hit_BearHug" for e in movedata._hashes(JA).values()) else 0


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def F(name, y=0.0, action=0x0000, h=0, flags=0, meter=0.0):
    return Fighter(name=name, life=1.0, meter=meter, stamina=100.0, x=0.0, y=y, z=0.0, action=action, flags=flags,
                   phase=1 if h else 0, move_hash=h, block_req=0, can_block=True)


class Script:
    def __init__(self, spot, n=600):
        self.f, self.end, self.spot = 470, 500 + n, spot

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def trait(self, side):
        return "trait_jason2"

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


def new_env(spot, on=True, wake_guard=False):
    pad = RecPad()
    env = Env(Script(spot), pad)
    env.release_gap = 2
    env.net_delay = 3
    env.link_lead = 2
    env.GRAB_JUMP = on
    if wake_guard:
        env.wake_guard = True
    env.sync()
    for _ in range(30):
        env.next_frame()
    return env, pad


def window(env, pad, f0, f1):
    """the pad sets made while the script was on frames f0..f1 (sets are one a frame here)"""
    return pad.sets


S = 540          # his move starts on this frame


def grab(f, h=BEAR, me_action=lambda f: 0x0000, opp=JA, me_flags=lambda f: 0, end=17):
    him = F(opp, 160.0, 0x5200, h) if S <= f < S + end else F(opp, 160.0, 0x0000, 0)
    return F(SC, 0.0, me_action(f), flags=me_flags(f)), him


def run_until(env, pad, macro, until=S + 40):
    try:
        while env.reader.f < until:
            env.run(macro)
    except RuntimeError:
        pass
    return pad.sets


def ups(sets):
    return sum(1 for d, b in sets if d == UP and b == 0)


def blocks(sets):
    return sum(1 for d, b in sets if b & BL)


# 1. blockstun (his b+1 blocked, the Bear Hug cancelled out of it): up through the blockstun, no block -------------
stun = lambda f: 0x4B00 if f < S + 13 else 0x0B00
env, pad = new_env(lambda f: grab(f, me_action=stun))
k0 = len(pad.sets)
sets = run_until(env, pad, M["guard"])[k0:]
check("blockstun + Bear Hug: up held (no buttons)", ups(sets) >= 12, (ups(sets), env.grab_jumps, sets[:20]))
check("blockstun + Bear Hug: counted once", env.grab_jumps == 1, env.grab_jumps)
# the frames before his move starts are a normal stun wait (block), the ones inside it up
env0, pad0 = new_env(lambda f: grab(f, me_action=stun), on=False)
k1 = len(pad0.sets)
sets0 = run_until(env0, pad0, M["guard"])[k1:]
check("rule off: the blockstun is blocked as before, no up", ups(sets0) == 0 and blocks(sets0) >= 12,
      (ups(sets0), blocks(sets0)))

# 2. free, in a guard pick: up until his grab is over, no block while it is coming --------------------------------
env, pad = new_env(lambda f: grab(f))
k0 = len(pad.sets)
sets = run_until(env, pad, M["guard"], until=S + 16)[k0:]
check("free + Bear Hug in a guard: up held", ups(sets) >= 10, (ups(sets), sets[-20:]))
env, pad = new_env(lambda f: grab(f, h=BEAREX))
k0 = len(pad.sets)
sets = run_until(env, pad, M["guard"], until=S + 16)[k0:]
check("free + EX Bear Hug in a guard: up held", ups(sets) >= 10, (ups(sets),))

# 3. get-up (0x6202) as it starts: up instead of the wake guard ---------------------------------------------------
gu = lambda f: 0x6202 if f < S + 9 else 0x2003
env, pad = new_env(lambda f: grab(f, me_action=gu), wake_guard=True)
k0 = len(pad.sets)
sets = run_until(env, pad, M["guard"], until=S + 16)[k0:]
check("get-up + Bear Hug: up held", ups(sets) >= 8, (ups(sets), sets[-20:]))

# 4. not his Bear Hug: as before ---------------------------------------------------------------------------------
for name, kw in (("Back Breaker", dict(h=BACKB)), ("another character's move", dict(opp=SZ, h=BEAR)),
                 ("in hitstun", dict(me_action=lambda f: 0x4600)),
                 ("in the air", dict(me_flags=lambda f: 0x8, me_action=lambda f: 0x2004))):
    env, pad = new_env(lambda f, kw=kw: grab(f, **kw))
    k0 = len(pad.sets)
    sets = run_until(env, pad, M["guard"], until=S + 16)[k0:]
    check(f"{name}: no grab jump", env.grab_jumps == 0 and env.grab_jump_frames == 0,
          (env.grab_jumps, env.grab_jump_frames, ups(sets)))

print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
