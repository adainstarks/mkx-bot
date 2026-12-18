"""Checks for the flame aura anti-air (12-09, mkx/env.py Env.antiair_aura, train.py --aa-aura on)
with fake game states: no game needed.

    python tools/test_aa_aura.py

P2 jumps at the bot (Kitana's forward jump path, 40 frames in the air, mkx/jumps.py) while it
guards. With antiair_aura the reflex starts the aura's motion (d, b, then b+4) when his landing is
22 + AA_AURA_LEAD frames away (12 at net delay 0: 34 frames, his jump's 6th frame; its b+4 on
the 12th), once, and only:
for his own forward jump seen from its take-off (not a back jump, a juggle, or a jump first seen in
mid-air), with no aura burning, from within its reach (300) then. Without it, or when it does not
apply, the d2 keeps its old timing (land_in <= 9 + AA_LEAD).
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx import jumps  # noqa: E402
from mkx.actions import AURA_AA_REACH, action_set, antiair_option, aura_antiair  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import FLAG_AIRBORNE, Fighter, GameState  # noqa: E402

FAILS = []
SC, OPP = "char_scorpion_a", "char_kitana_a"
M = {m.name: m for m in action_set(SC, "Hellfire")}
AA = antiair_option(SC, "Hellfire", list(M.values()))
AURA = aura_antiair(SC, "Hellfire")
D2_BTN, BK = int(M["d2"].steps[0].buttons), int(Btn.BK)


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def me():
    return Fighter(name=SC, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=0.0, z=0.0,
                   action=0x0000, flags=0, phase=0, move_hash=0)


class Jumper:
    """The bot stands at 0; he stands at y0 and at frame j0 jumps at it, 40 frames in the air:
    act0 on the jump's first 20 frames (0x2004 his forward jump, 0x2006 a back jump, 0x4600 a
    juggle, 0x2005 = first seen in mid-air), 0x2005 after (for 0x2004)."""

    def __init__(self, y0, act0=0x2004, n=400):
        self.y0, self.j0, self.act0 = y0, 10 ** 6, act0
        self.f, self.end = 499, 500 + n

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def jf(self):
        return self.f - self.j0

    def opp(self):
        f = self.jf()
        if f < 0 or f >= 40:
            y = self.y0 if f < 0 else self.y0 - jumps.at(OPP, 40)[0]
            return Fighter(name=OPP, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0,
                           action=0x0000, flags=0, phase=0, move_hash=0)
        tr, z = jumps.at(OPP, f)
        a = self.act0 if (f < 20 or self.act0 != 0x2004) else 0x2005
        return Fighter(name=OPP, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=self.y0 - tr,
                       z=max(z, 2.0), action=a, flags=FLAG_AIRBORNE, phase=0, move_hash=0)

    def read(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me(), p2=self.opp())


class FakeSens:
    def __init__(self, reader):
        self.r = reader

    def land_in(self, idx):
        f = self.r.jf()
        return float(40 - f) if 0 <= f < 40 else None

    def recovery(self, idx, now):
        return None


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


def trial(y0, act0=0x2004, aura=True, burning=False, lead=3):
    """He jumps `lead` frames after the start; the bot guards until he is down. Returns (jump frame
    of the first aura button (b+4), of the first d2 press, env)."""
    r = Jumper(y0, act0=act0)
    env = Env(r, RecPad())
    env.sync()
    env.next_frame()
    env.antiair = AA
    env.antiair_aura = AURA if aura else None
    env._sensory = FakeSens(r)
    if burning:
        env._aura_from = env._mono - 100           # an aura started 100 frames ago: 339 to go
    r.j0 = env.state.frame + lead
    f0 = r.f + 1
    try:
        while r.jf() < 45:
            env.run(M["guard"])
    except RuntimeError:
        pass
    a_jf = d_jf = None
    for i, (d, b) in enumerate(env.pad.sets):
        if a_jf is None and b & BK:
            a_jf = f0 + i - r.j0
        if d_jf is None and b & D2_BTN:
            d_jf = f0 + i - r.j0
    return a_jf, d_jf, env


check("aura option: 22 frames to its first hit, reach 300", AURA is not None and AURA[1] == 22
      and AURA[2] == AURA_AA_REACH == 300.0, AURA and AURA[1:])
check("off by default (class)", Env.antiair_aura is None and Env.AA_AURA_LEAD == 12)

a, d, env = trial(230)
check("forward jump from 230: fired at land_in 34 (jump frame 6), its b+4 on jump frame 12 (d 2, b 2 after the guard frame)",
      a == 12 and env.aa_aura_fired == 1 and env.aa_log[-1][0] == 34, (a, env.aa_aura_fired, env.aa_log[-1:]))
check("... no d2 after it (one anti-air a jump)", d is None, d)
a, d, env = trial(230, aura=False)
check("without the aura option: the d2 at its old timing (land_in 19 + the release gap: jump frame 21-23), no aura",
      a is None and d is not None and 21 <= d <= 23, (a, d))
a, d, env = trial(230, burning=True)
check("an aura burning: no aura anti-air; the d2 at its old timing instead",
      a is None and env.aa_aura_fired == 0 and d is not None, (a, d, env.aa_aura_fired))
a, d, env = trial(400)
check("from 400 (past its reach at the take-off): no aura", a is None and env.aa_aura_fired == 0, (a, env.aa_aura_fired))
a, d, env = trial(230, act0=0x2006)
check("back jump (0x2006): nothing", a is None and d is None, (a, d))
a, d, env = trial(230, act0=0x4600)
check("juggle (0x4600 in the air): nothing", a is None and d is None, (a, d))
a, d, env = trial(230, act0=0x2005)
check("a jump first seen in mid-air (not tracked from its take-off): no aura, the d2 instead",
      a is None and d is not None, (a, d))
env2 = Env(Jumper(230), RecPad(), net_delay=3)
check("net delay 3: the aura's lead grows by it (as AA_LEAD)", env2.AA_AURA_LEAD == 15 and env2.AA_LEAD == 13,
      (env2.AA_AURA_LEAD, env2.AA_LEAD))

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
