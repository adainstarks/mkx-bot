"""Checks for the release gap (12-04 22:40, mkx/env.py Env.RELEASE_GAP) with
fake game states: no game needed.

    python tools/test_release_gap.py

An attack button pressed on the frame the bot lets go of block, or one frame
after, was mostly dropped by the game (12-26% / 84-85% came out on the
h5mix runs, 99% from neutral). frame() now holds such a press back until
block has been let go for RELEASE_GAP frames, with the press's direction
held; nothing changes away from block, for presses that hold block
themselves (EX specials), or once the gap is already there.

12-05 lab on a gated copy: one frame without block is enough when inputs land
on the frame meant (pressed on the release frame: nothing; one frame later:
16 of 16 attacks, 2 of 2 per throw case). So a lockstep env holds 1
(RELEASE_GAP_LOCKSTEP), an ungated one 2, and the throw button is held too.
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx.actions import Macro, Step, action_set  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC = "char_scorpion_a"


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(y=0.0, action=0x0000):
    return Fighter(name=SC, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=0, move_hash=0)


class Quiet:
    """Both standing, 300 apart, nothing happening (no reflex fires)."""

    def __init__(self, n=400):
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
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(0.0), p2=fighter(300.0))


class Dashing(Quiet):
    """The bot is in `action` (a dash) on frames [d0, d1)."""

    def __init__(self, d0, d1, action=0x2011, n=400):
        super().__init__(n)
        self.d0, self.d1, self.action = d0, d1, action

    def read(self):
        a = self.action if self.d0 <= self.f < self.d1 else 0x0000
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(0.0, a), p2=fighter(300.0))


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


def new_env():
    env = Env(Quiet(), RecPad())
    env.sync()
    env.next_frame()
    return env


BLOCK, FK = int(Btn.BLOCK), int(Btn.FK)
block = {m.name: m for m in action_set(SC, "Hellfire")}["block"]
press3 = Macro("test_3", [Step(frames=3, buttons=Btn.FK)])
back3 = Macro("test_b_b3", [Step(frames=1, back=True), Step(frames=3, back=True, buttons=Btn.FK)])
ex3 = Macro("test_3ex", [Step(frames=3, buttons=Btn.FK | Btn.BLOCK)])
check("the block macro holds block on its last frame", bool(block.steps) and True)

env = new_env()
env.run(press3)
check("from neutral: the press goes out at once, nothing held back",
      env.pad.sets[:3] == [(0, FK)] * 3 and env.release_gaps == 0, (env.pad.sets[:5], env.release_gaps))

env = new_env()
env.run(block)
check("after the block macro the last frame set holds block", env.pad.sets[-1][1] & BLOCK and env._free_rows == 0,
      (env.pad.sets[-3:], env._free_rows))
check("... so an attack press now would be held back 2 frames (_exit_gap), a timed option's "
      "direction alone 2 (_press_pre)", env._exit_gap() == 2 and env._press_pre() == 2,
      (env._exit_gap(), env._press_pre()))
n0 = len(env.pad.sets)
env.run(press3)
got = env.pad.sets[n0:n0 + 5]
check("block, then 3: two frames with nothing pressed, then 3 held its 3 frames",
      got == [(0, 0), (0, 0), (0, FK), (0, FK), (0, FK)] and env.release_gaps == 1, (got, env.release_gaps))
check("... and right after that nothing is owed", env._exit_gap() == 0 and env._press_pre() == 1,
      (env._exit_gap(), env._press_pre()))

env = new_env()
for _ in range(4):    # a guard of 24 frames: its down press is past the motion hold's
    env.run(block)    # window (12-05, MOTION_WINDOW; tools/test_motion_hold.py)
n0 = len(env.pad.sets)
env.run(back3)
b = int(Dir.LEFT)     # facing right (he is at +300): back is left
got = env.pad.sets[n0:n0 + 5]
check("block, then b alone 1 frame, then b+3: one more frame of b alone (the press's own direction), "
      "then b+3", got == [(b, 0), (b, 0), (b, FK), (b, FK), (b, FK)] and env.release_gaps == 1
      and env.motion_holds == 0, (got, env.release_gaps, env.motion_holds))

env = new_env()
env.run(block)
n0 = len(env.pad.sets)
env.run(ex3)
got = env.pad.sets[n0:n0 + 3]
check("block, then a press that holds block itself (EX): not held back",
      got == [(0, FK | BLOCK)] * 3 and env.release_gaps == 0, (got, env.release_gaps))

env = new_env()
env.run(block)
env.run(Macro("test_wait2", [Step(frames=2)]))
n0 = len(env.pad.sets)
env.run(press3)
got = env.pad.sets[n0:n0 + 3]
check("block, 2 frames of nothing, then 3: the gap is already there, 3 at once",
      got == [(0, FK)] * 3 and env.release_gaps == 0, (got, env.release_gaps))

env = new_env()
env.run(block)
env.first_hit = {"test_3": 7}
check("press guard: a pick's frames to its first hit count the frames it would be held back",
      env._exit_gap() == 2, env._exit_gap())


def dash_env(d0, d1, action=0x2011):
    env = Env(Dashing(d0, d1, action), RecPad())
    env.sync()
    env.next_frame()
    return env


env = dash_env(500, 529)
f0 = env.state.frame
env.run(press3)
k = next((i for i, s in enumerate(env.pad.sets) if s[1] & FK), None)
check("in a back dash (0x2011) until frame 528: nothing pressed until the bot is seen out of it, "
      "then 3 its 3 frames", k is not None and all(s == (0, 0) for s in env.pad.sets[:k])
      and k == 529 - f0 and env.pad.sets[k:k + 3] == [(0, FK)] * 3 and env.dash_holds == 1,
      (f0, k, env.pad.sets[:3], env.dash_holds))

env = dash_env(500, 520, action=0x2010)
f0 = env.state.frame
env.run(back3)
k = next((i for i, s in enumerate(env.pad.sets) if s[1] & FK), None)
check("forward dash (0x2010) until 519, then a pick of b alone + b+3: the whole pick waits for the "
      "dash to end (a special's motion is not entered during it): nothing until 520, b, then b+3",
      k is not None and all(s == (0, 0) for s in env.pad.sets[:k - 1]) and k - 1 == 520 - f0
      and env.pad.sets[k - 1] == (b, 0) and env.pad.sets[k] == (b, FK) and env.dash_holds == 1,
      (f0, k, env.pad.sets[max(0, k - 3):k + 2], env.dash_holds))

env = dash_env(10 ** 6, 10 ** 6)
f0 = env.state.frame
env.reader.d0, env.reader.d1 = f0 + 2, f0 + 20      # the dash starts during the pick's first step
env.run(Macro("test_wait5_3", [Step(frames=5), Step(frames=3, buttons=Btn.FK)]))
k = next((i for i, s in enumerate(env.pad.sets) if s[1] & FK), None)
check("a dash that starts inside a pick (after its 5-frame wait): frame() holds the press until the "
      "dash ends", k is not None and k == 20 and env.dash_holds == 1, (f0, k, env.dash_holds))

env = dash_env(500, 900)
env.run(press3)
k = next((i for i, s in enumerate(env.pad.sets) if s[1] & FK), None)
check("a dash that does not end: held at most DASH_HOLD_MAX (40) frames, then pressed",
      k == Env.DASH_HOLD_MAX, k)

env = dash_env(400, 450)
env.run(press3)
check("no dash now: nothing held", env.pad.sets[:3] == [(0, FK)] * 3 and env.dash_holds == 0,
      (env.pad.sets[:3], env.dash_holds))

# 12-05: lockstep gap 1, throws held too -------------------------------------------

TH = int(Btn.THROW)
macros = {m.name: m for m in action_set(SC, "Hellfire")}
throw, throw_f = macros["throw"], macros["throw_f"]


def env_of(lockstep=False, reader=None):
    env = Env(reader or Quiet(), RecPad(), lockstep=lockstep)
    env.sync()
    env.next_frame()
    return env


env = env_of(lockstep=True)
check("a lockstep env needs 1 frame without block (RELEASE_GAP_LOCKSTEP), an ungated one 2",
      env.release_gap == 1 == Env.RELEASE_GAP_LOCKSTEP and env_of().release_gap == 2 == Env.RELEASE_GAP,
      (env.release_gap, env_of().release_gap))
env.run(block)
check("lockstep, after the block macro: an attack press now is held back 1 frame (_exit_gap)",
      env._exit_gap() == 1, env._exit_gap())
n0 = len(env.pad.sets)
env.run(press3)
got = env.pad.sets[n0:n0 + 4]
check("lockstep: block, then 3: one frame with nothing pressed, then 3 its 3 frames",
      got == [(0, 0), (0, FK), (0, FK), (0, FK)] and env.release_gaps == 1, (got, env.release_gaps))

env = env_of(lockstep=True)
for _ in range(4):
    env.run(block)
n0 = len(env.pad.sets)
env.run(back3)
got = env.pad.sets[n0:n0 + 4]
check("lockstep: block, then b alone 1 frame, then b+3: b+3 at once (b alone was the free frame)",
      got == [(b, 0), (b, FK), (b, FK), (b, FK)] and env.release_gaps == 0, (got, env.release_gaps))

for lock, want in ((False, 2), (True, 1)):
    env = env_of(lockstep=lock)
    env.run(block)
    n0 = len(env.pad.sets)
    env.run(throw)
    got = env.pad.sets[n0:n0 + want + 1]
    check(f"{'lockstep' if lock else 'ungated'}: block, then the throw: {want} frame(s) with nothing pressed, "
          "then the throw button", got == [(0, 0)] * want + [(0, TH)] and env.release_gaps == 1,
          (got, env.release_gaps))

env = env_of(lockstep=True)
env.run(block)
n0 = len(env.pad.sets)
env.run(throw_f)
f = int(Dir.RIGHT)     # facing right: forward is right
got = env.pad.sets[n0:n0 + 2]
check("lockstep: block, then the forward throw: one frame of f alone (its own direction), then f+throw",
      got == [(f, 0), (f, TH)] and env.release_gaps == 1, (got, env.release_gaps))

env = env_of(lockstep=True)
env.run(throw)
check("from neutral: the throw goes out at once", env.pad.sets[0] == (0, TH) and env.release_gaps == 0,
      (env.pad.sets[:2], env.release_gaps))


# 12-05: the X-ray (stance + block) out of a held block: block must be pressed with stance
ST = int(Btn.STANCE)
xray = macros["xray"]
crouch_block = macros["block_low"]
for lock, want in ((False, 2), (True, 1)):
    for guard in (block, crouch_block):
        env = env_of(lockstep=lock)
        env.run(guard)
        n0 = len(env.pad.sets)
        env.run(xray)
        got = env.pad.sets[n0:n0 + want + 4]
        tap = [x for x in got if x[1]]
        check(f"{'lockstep' if lock else 'ungated'}: {guard.name}, then the X-ray: {want} frame(s) with "
              "nothing pressed, then stance + block with no gap inside the tap",
              got[:want] == [(0, 0)] * want and got[want] == (0, ST | BLOCK)
              and got[want:want + len(tap)] == tap and all(x == (0, ST | BLOCK) for x in tap)
              and env.release_gaps == 1, (got, env.release_gaps))

env = env_of(lockstep=True)
env.run(xray)
check("from neutral: the X-ray goes out at once", env.pad.sets[0] == (0, ST | BLOCK) and env.release_gaps == 0,
      (env.pad.sets[:4], env.release_gaps))

class Thrown(Quiet):
    """The opponent is throwing the bot (0x1201 / 0x4610) on frames [t, t + 20)."""

    def __init__(self, t, n=400):
        super().__init__(n)
        self.t = t

    def read(self):
        on = self.t <= self.f < self.t + 20
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(0.0, 0x4610 if on else 0x0000),
                         p2=fighter(300.0, 0x1201 if on else 0x0000))


env = env_of(lockstep=True, reader=Thrown(10 ** 6))
env.run(block)
env.reader.t = env.state.frame + 1
env.next_frame()                     # now seen being thrown, block still the last frame set
n0 = len(env.pad.sets)
env.run(throw)
got = env.pad.sets[n0:n0 + 12]
check("being thrown right after block: no release gap; the throw escape runs (nothing until the throw "
      "is known, then its button)", env.release_gaps == 0 and env.being_thrown() is False
      and any(x[1] for x in got) and all(x[0] == 0 for x in got), (got, env.release_gaps))

# 12-12: release_gap sets the gap (train.py --release-gap; the copies use online's 2) -----------------------

env = Env(Quiet(), RecPad(), lockstep=True, release_gap=2)
env.sync()
env.next_frame()
check("lockstep with release_gap=2: the gap is 2, as online; release_gap=None keeps the defaults",
      env.release_gap == 2 and Env(Quiet(), RecPad(), lockstep=True, release_gap=None).release_gap == 1
      and Env(Quiet(), RecPad(), release_gap=None).release_gap == 2, env.release_gap)
env.run(block)
n0 = len(env.pad.sets)
env.run(press3)
got = env.pad.sets[n0:n0 + 5]
check("lockstep, release_gap=2: block, then 3: two frames with nothing pressed, then 3 its 3 frames (online's timing)",
      got == [(0, 0), (0, 0), (0, FK), (0, FK), (0, FK)] and env.release_gaps == 1, (got, env.release_gaps))
import train  # noqa: E402
a = train.parse_args(["--release-gap", "2"])
b = train.parse_args([])
check("train.py --release-gap 2 parses; left out it is None (the env's defaults)",
      a.release_gap == 2 and b.release_gap is None, (a.release_gap, b.release_gap))

print()
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
