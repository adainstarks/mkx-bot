"""Checks for the motion hold (12-05 00:10, mkx/env.py Env.MOTION_WINDOW) with
fake game states: no game needed.

    python tools/test_motion_hold.py

The game reads d,b,X when X comes at most 17 frames after down was pressed,
with back pressed after the down (lab, tools/misread_lab.py): the guard's
crouch, then b+3 came out as Teleport, b+1 as Fire Ball. frame() now holds a
press whose motion would begin with a direction left over from before its
macro until the window is past (its direction held alone); a macro's own
directions (Teleport, routes) are its own motion and are not held.

12-05: re-measured frame-exact (lockstep gate): 17 works, 18 does not; the
hold keeps one frame of margin (MOTION_MARGIN), so presses wait to 19 frames
after the leftover direction. And a special's motion whose first direction is
already held (the guard's down, walking back) gets one neutral frame first
(_fresh_motion): the game needs that direction PRESSED within the window
(lab: crouch 30 then d,b,b+1 held on = b+1; with one neutral frame = Fire Ball).
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx.actions import Macro, Step, action_set, route_steps  # noqa: E402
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

    def __init__(self, n=900):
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


M = {m.name: m for m in action_set(SC, "Hellfire")}
D, B, F = int(Dir.DOWN), int(Dir.LEFT), int(Dir.RIGHT)     # facing right: back = left
BLOCK, FP, BP, FK, BK = int(Btn.BLOCK), int(Btn.FP), int(Btn.BP), int(Btn.FK), int(Btn.BK)


def first(sets, pred, start=0):
    return next((i for i in range(start, len(sets)) if pred(sets[i])), None)


def run_after_block(macro, blocks=1):
    """The block macro `blocks` times (crouching guard, 6 frames each), then macro."""
    env = new_env()
    for _ in range(blocks):
        env.run(M["block"])
    n0 = len(env.pad.sets)
    env.run(macro)
    return env, n0


# 1. the misread case: guard (6 frames), then b3
env, n0 = run_after_block(M["b3"])
s = env.pad.sets
d0 = first(s, lambda x: x[0] & D)
k = first(s, lambda x: x[1] & FK, n0)
check("guard 6 frames, then b3: block held 6, then back alone until 19 frames after the down press, "
      "then b+3", s[:6] == [(D, D_BL := BLOCK)] * 6 and k is not None and k - d0 == 19
      and all(x == (B, 0) for x in s[n0:k]) and s[k] == (B, FK),
      (d0, k, s[n0:n0 + 2], s[k] if k else None))
check("... counted: one motion hold of 13 frames (the release gap's 2 inside it)",
      env.motion_holds == 1 and env.motion_hold_frames == 13 and env.release_gaps == 1,
      (env.motion_holds, env.motion_hold_frames, env.release_gaps))

# 2. b1 the same (Fire Ball), b2 (Hell Fire), b4 (Burner)
for name, btn in (("b1", FP), ("b2", BP), ("b4", BK)):
    env, n0 = run_after_block(M[name])
    k = first(env.pad.sets, lambda x: x[1] & btn, n0)
    check(f"guard, then {name}: held to 19 frames after the down press", k is not None and k == 19
          and env.motion_holds == 1, (k, env.motion_holds))

# 3. a long guard: the down was pressed more than 17 frames ago
env, n0 = run_after_block(M["b3"], blocks=4)
got = env.pad.sets[n0:n0 + 3]
check("guard 24 frames (one down press), then b3: only the release gap (b, b, b+3)",
      got == [(B, 0), (B, 0), (B, FK)] and env.motion_holds == 0 and env.release_gaps == 1,
      (got, env.motion_holds, env.release_gaps))

# 4. the bot's own Teleport after a guard: not held
for name in ("teleport", "ex_teleport"):
    env, n0 = run_after_block(M[name])
    got = env.pad.sets[n0:n0 + 6]
    btn = FK | (BLOCK if name.startswith("ex") else 0)
    check(f"guard, then {name} (d,d,b,b,b+3): one neutral frame (the guard held down), then its own "
          "down, nothing held",
          got == [(0, 0), (D, 0), (D, 0), (B, 0), (B, 0), (B, btn)] and env.motion_holds == 0
          and env.fresh_dirs == 1,
          (got, env.motion_holds))

# 5. a route's own special after a guard; a route whose FIRST press has no own down yet
env, n0 = run_after_block(Macro("R_test_tele", route_steps("~d,b,3")))
got = env.pad.sets[n0:n0 + 6]
check("guard, then a route ~d,b,3: a neutral frame, then its own motion, nothing held",
      got == [(0, 0), (D, 0), (D, 0), (B, 0), (B, 0), (B, FK)] and env.motion_holds == 0,
      (got, env.motion_holds))
env, n0 = run_after_block(Macro("R_test_b3_fb", route_steps("b+3 w5 ~d,b,1")))
k = first(env.pad.sets, lambda x: x[1] & FK, n0)
kf = first(env.pad.sets, lambda x: x[1] & FP, n0)
check("guard, then a route b+3 w5 ~d,b,1: the b+3 is held (the down is the guard's), the fireball "
      "(its own down) is not", k == 19 and kf is not None and env.motion_holds == 1
      and env.pad.sets[kf - 4:kf] == [(D, 0), (D, 0), (B, 0), (B, 0)], (k, kf, env.motion_holds))

# 6. plain 3 after guard + walking back: d, b, then 3 = Teleport in the lab
env = new_env()
env.run(M["block"])
env.run(M["walk_b"])
n0 = len(env.pad.sets)
env.run(M["3"])
k = first(env.pad.sets, lambda x: x[1] & FK, n0)
check("guard, walk back 6, then 3: held (nothing pressed) to 19 frames after the down press",
      k == 19 and all(x == (0, 0) for x in env.pad.sets[n0:k]) and env.motion_holds == 1,
      (k, env.pad.sets[n0:n0 + 2], env.motion_holds))

# 7. f4 / f1 after walking back: b,f,4 = Takedown, b,f,1 = Spear in the lab
for name, btn in (("f4", BK), ("f1", FP)):
    env = new_env()
    env.run(M["walk_b"])
    n0 = len(env.pad.sets)
    env.run(M[name])
    k = first(env.pad.sets, lambda x: x[1] & btn, n0)
    check(f"walk back 6, then {name}: forward alone until 19 frames after the back press",
          k == 19 and all(x == (F, 0) for x in env.pad.sets[n0:k]) and env.motion_holds == 1,
          (k, env.pad.sets[n0:n0 + 2], env.motion_holds))
env = new_env()
env.run(M["walk_b"])
n0 = len(env.pad.sets)
env.run(M["f2"])
got = env.pad.sets[n0:n0 + 2]
check("walk back, then f2 (no b,f,2 special for Scorpion): pressed at once",
      got == [(F, BP), (F, BP)] and env.motion_holds == 0, (got, env.motion_holds))
env = new_env()
env.run(M["walk_b"])
n0 = len(env.pad.sets)
env.run(M["spear"])
got = env.pad.sets[n0:n0 + 6]
check("walk back, then the spear (b,b,f,f,f+1): a neutral frame (back was held), then its own back, "
      "nothing held",
      got == [(0, 0), (B, 0), (B, 0), (F, 0), (F, 0), (F, FP)] and env.motion_holds == 0,
      (got, env.motion_holds))

# 8. no back after the down: d2 (anti-air) and d1 after a guard
for name, btn in (("d2", BP), ("d1", FP)):
    env, n0 = run_after_block(M[name])
    got = env.pad.sets[n0:n0 + 3]
    check(f"guard, then {name}: only the release gap (down held), no motion hold",
          got == [(D, 0), (D, 0), (D, btn)] and env.motion_holds == 0, (got, env.motion_holds))

# 9. a standing block (no down) then b3; a jump (u+b) after a guard then 3 in the air
env = new_env()
env.run(Macro("test_stand_block", (Step(frames=6, buttons=Btn.BLOCK),)))
n0 = len(env.pad.sets)
env.run(M["b3"])
got = env.pad.sets[n0:n0 + 3]
check("standing block, then b3: only the release gap", got == [(B, 0), (B, 0), (B, FK)]
      and env.motion_holds == 0, (got, env.motion_holds))
env = new_env()
env.run(M["block"])
# the plain back jump (12-06: the policy's jump_b carries a kick when he is in reach)
env.run(Macro("jump_b", tuple(route_steps("jb"))))
n0 = len(env.pad.sets)
env.run(M["3"])
got = env.pad.sets[n0:n0 + 1]
check("guard, jump back (u+b), then 3: the jump starts no ground motion, pressed at once",
      got == [(0, FK)] and env.motion_holds == 0, (got, env.motion_holds))

# 10. the timed options count it: _press_pre / _exit_gap with the first step
env = new_env()
env.run(M["block"])
pb3, pd1 = env._press_pre(M["b3"].steps[0]), env._press_pre(M["d1"].steps[0])
eb3 = env._exit_gap(M["b3"].steps[0])
check("right after a 6-frame guard: a b+3 punisher needs 13 frames of its direction first, d+1 the "
      "release gap's 2; the press guard adds 13 to b3", pb3 == 13 and pd1 == 2 and eb3 == 13
      and env._exit_gap() == 2, (pb3, pd1, eb3, env._exit_gap()))

# 11. a new session forgets the stick history
env = new_env()
env.run(M["block"])
env.sync()
n0 = len(env.pad.sets)
env.run(M["b3"])
got = env.pad.sets[n0:n0 + 3]
check("sync() between: no motion hold (the release gap still)", got == [(B, 0), (B, 0), (B, FK)]
      and env.motion_holds == 0, (got, env.motion_holds))

# 12. a later down press restarts the window; the last one decides
env = new_env()
env.run(M["block"])                                   # down at 0
env.run(Macro("test_wait3", (Step(frames=3),)))        # neutral 6..8
env.run(M["d1"])                                      # down again at 9 (own to d1), held to 14
n0 = len(env.pad.sets)
env.run(M["b3"])
d_last = max(i for i, x in enumerate(env.pad.sets[:n0]) if x[0] & D and not env.pad.sets[i - 1][0] & D)
k = first(env.pad.sets, lambda x: x[1] & FK, n0)
check("guard, wait, d1 (a second down press), then b3: held to 19 frames after the LAST down press",
      d_last == 9 and k is not None and k - d_last == 19 and env.motion_holds == 1,
      (d_last, k, env.motion_holds))

print()
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
