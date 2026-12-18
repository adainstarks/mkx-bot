"""12-16 throw guard (Env.THROW_GUARD, train.py --throw-guard) and escape timing (Env.ESCAPE_AT, --escape-at),
with fake game states: no game needed.

    python tools/test_1216_throwguard.py
"""
import os as _os
import subprocess as _sp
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
FP, FK, BLOCK = int(Btn.FP), int(Btn.FK), int(Btn.BLOCK)
START, BACK_T = 0xFB5F2494, 0xD78D242F


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(y=0.0, action=0x0000, h=0):
    return Fighter(name=SC, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=0, move_hash=h)


class HisThrow:
    """He (P2, 60 away) is in his throw start-up on frames [t, t + 10); then with grab=True he holds the bot
    (0x1201 / 0x4610, his hash the back throw's) for 30 frames, else he stands. The bot (P1) is in `mine` meanwhile."""

    def __init__(self, t=10 ** 9, grab=True, mine=0x0000, n=600):
        self.f, self.end, self.t, self.grab, self.mine = 499, 500 + n, t, grab, mine

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        t, f = self.t, self.f
        if t <= f < t + 10:
            p1, p2 = fighter(0.0, self.mine), fighter(60.0, 0x5200, START)
        elif self.grab and t + 10 <= f < t + 40:
            p1, p2 = fighter(0.0, 0x4610), fighter(60.0, 0x1201, BACK_T)
        else:
            p1, p2 = fighter(0.0), fighter(60.0)
        return GameState(frame=f, ticks=f, timer=99, p1=p1, p2=p2)


class RecPad:
    kind = "test"

    def __init__(self, reader):
        self.sets, self.reader = [], reader

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((int(direction), int(buttons), self.reader.f))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


def env_of(guard=False, at=3, **kw):
    r = HisThrow(**kw)
    env = Env(r, RecPad(r))
    env.THROW_GUARD, env.ESCAPE_AT = guard, at
    env.sync()
    env.next_frame()
    return env


press3 = Macro("test_3", [Step(frames=3, buttons=Btn.FK)])
block = {m.name: m for m in action_set(SC, "Hellfire")}["block"]


def start_now(env):
    """His start-up begins on the next frame read."""
    env.reader.t = env.state.frame + 1
    env.next_frame()


def run(env, macro):
    try:
        env.run(macro)
    except RuntimeError:
        pass


# 1. off: the press goes into his start-up at once -----------------------------------------------------------------
env = env_of(grab=False)
start_now(env)
n0 = len(env.pad.sets)
run(env, press3)
got = env.pad.sets[n0:n0 + 3]
check("guard off: 3 pressed at once into his throw start-up", [x[1] for x in got] == [FK] * 3 and env.throw_guards == 0,
      got)

# 2. on, a whiffed throw: block until his start-up ends, then the press ---------------------------------------------
env = env_of(guard=True, grab=False)
start_now(env)
t = env.reader.t
n0 = len(env.pad.sets)
run(env, press3)
got = env.pad.sets[n0:n0 + 16]
during = [x for x in got if x[2] < t + 10]
after = [x for x in got if x[2] >= t + 10]
first_fk = next((x[2] for x in got if x[1] & FK), None)
check("guard on, whiffed throw: block (no button) through his start-up, then 3 after it",
      during and all(x[1] == BLOCK and x[0] == 0 for x in during) and first_fk is not None and first_fk >= t + 10
      and env.throw_guards == 1 and env.throw_guard_frames >= 8, (got, env.throw_guards, env.throw_guard_frames))

# 3. on, the throw grabs: no attack press at all, the escape button (1 for the back throw) comes ---------------------
env = env_of(guard=True, grab=True)
start_now(env)
t = env.reader.t
n0 = len(env.pad.sets)
run(env, press3)
for _ in range(6):
    run(env, block)
got = [x for x in env.pad.sets[n0:] if x[2] < t + 40]
check("guard on, the throw grabs: 3 never pressed; block in his start-up, then the escape button 1",
      not any(x[1] & FK for x in got) and any(x[1] == FP for x in got if x[2] >= t + 10)
      and all(x[1] in (BLOCK, 0) for x in got if x[2] < t + 10), got[:24])

# 4. on, but the bot is in an attack of its own (0x5201): no guard, the press goes (a string's next hit) -------------
env = env_of(guard=True, grab=False, mine=0x5201)
start_now(env)
n0 = len(env.pad.sets)
run(env, press3)
got = env.pad.sets[n0:n0 + 3]
check("guard on, the bot already in an attack: the press goes at once", any(x[1] & FK for x in got)
      and env.throw_guards == 0, got)


# 5. escape timing: the press ESCAPE_AT frames into the bot's own count when the hash names the throw ----------------
def first_escape(at, h=BACK_T):
    env = env_of(at=at, grab=True)
    env.reader_hash = h
    start_now(env)
    t = env.reader.t
    for _ in range(8):
        run(env, block)
    return next((x[2] - (t + 10) for x in env.pad.sets if x[2] >= t + 10 and x[1] & (FP | int(Btn.BP))), None)


got = {a: first_escape(a) for a in (3, 2, 1, 0)}
check("escape press: held frame 3 by default (the fake's grab frame 3), and as many frames sooner as --escape-at says",
      got == {3: 3, 2: 2, 1: 1, 0: 0}, got)


# 6. the flags ---------------------------------------------------------------------------------------------------
import train  # noqa: E402
a = train.parse_args(["--throw-guard", "on", "--escape-at", "2"])
b = train.parse_args([])
check("--throw-guard / --escape-at parse; off and 3 (as before) by default",
      a.throw_guard == "on" and a.escape_at == 2 and b.throw_guard == "off" and b.escape_at == 3)
h = _sp.run([_sys.executable, "train.py", "--help"], capture_output=True, text=True, timeout=300)
check("train.py --help prints both", h.returncode == 0 and "--throw-guard" in h.stdout and "--escape-at" in h.stdout,
      h.stderr[-300:])
print("FAILS:", len(FAILS))
_sys.exit(1 if FAILS else 0)
