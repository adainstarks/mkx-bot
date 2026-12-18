"""Checks for the anti-air by his spot (12-05, mkx/env.py Env.aa_box) with fake
game states: no game needed.

    python tools/test_aa_box.py

P2 (Kitana's forward jump path from data/moves/jump_paths.json: ~5.5 units a
frame toward the bot, up to ~290 high, 40 frames in the air) jumps at the bot
standing at 0. With aa_box the d2 goes out once he will be 80 or closer in front
(and 120+ up) on its first active frame (the press + net_delay to its first
frame, + 7 to its first hit: d2's start-up 8);
a policy d2 picked earlier is held (block) until then; a jump that never comes
into the box keeps the old timing (land_in <= need + AA_LEAD); juggles (he is in
a hit reaction) and jumps cut by a hit are left alone.
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx import jumps  # noqa: E402
from mkx.actions import Macro, Step, action_set, antiair_option  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import FLAG_AIRBORNE, Fighter, GameState  # noqa: E402

FAILS = []
SC, OPP = "char_scorpion_a", "char_kitana_a"
M = {m.name: m for m in action_set(SC, "Hellfire")}
AA = antiair_option(SC, "Hellfire", list(M.values()))
D2_BTN = int(M["d2"].steps[0].buttons)
WAIT1 = Macro("test_wait1", [Step(frames=1)])
FIRST_HIT = 7        # press -> its first hit at net_delay 0 (d2: start-up 8)


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def me():
    return Fighter(name=SC, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=0.0, z=0.0,
                   action=0x0000, flags=0, phase=0, move_hash=0)


class Jumper:
    """The bot stands at 0; he stands at y0 (> 0) and at frame j0 jumps at it
    (act0 on the jump's first frame: 0x2004 = his own forward jump, 0x4600 =
    launched, a juggle), 40 frames in the air; from frame `cut` he is in a hit
    reaction (still in the air)."""

    def __init__(self, y0, j0=10 ** 6, act0=0x2004, cut=None, n=400):
        self.y0, self.j0, self.act0, self.cut = y0, j0, act0, cut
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
        return self.f - self.j0          # frames into his jump

    def opp(self):
        f = self.jf()
        if f < 0 or f >= 40:
            y = self.y0 if f < 0 else self.y0 - jumps.at(OPP, 40)[0]
            return Fighter(name=OPP, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0,
                           action=0x0000, flags=0, phase=0, move_hash=0)
        tr, z = jumps.at(OPP, f)
        a = self.act0 if (f < 20 or self.act0 != 0x2004) else 0x2005
        if self.cut is not None and self.f >= self.cut:
            a = 0x4600
        return Fighter(name=OPP, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=self.y0 - tr,
                       z=max(z, 2.0), action=a, flags=FLAG_AIRBORNE, phase=0, move_hash=0)

    def read(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me(), p2=self.opp())


class FakeSens:
    """land_in from the script (40 frames in the air)."""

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
        self.frames = []

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


def new_env(y0, act0=0x2004, cut_at=None, box=True, lead=3):
    """Env with the anti-air on; he jumps `lead` frames after the env's first frame."""
    r = Jumper(y0, act0=act0)
    env = Env(r, RecPad())
    env.sync()
    env.next_frame()
    env.antiair = AA
    env.aa_box = box
    env._sensory = FakeSens(r)
    r.j0 = env.state.frame + lead
    if cut_at is not None:
        r.cut = r.j0 + cut_at
    return env, r


def first_d2(env, r, n0=0):
    """(jump frame of the first d2 press, its direction) in the pad's sets from n0 on."""
    f_first = r.f - len(env.pad.sets) + 1          # frame of sets[0]
    for i, (d, b) in enumerate(env.pad.sets[n0:], n0):
        if b & D2_BTN:
            return f_first + i - r.j0, d
    return None, None


def to_jump_frame(env, r, k):
    """Step until he is k frames into his jump; a pick run next starts on frame k + 1."""
    while r.jf() < k:
        env.run(WAIT1)


check("anti-air option is d2, 9 frames to its first hit", AA is not None and AA[0].name == "d2" and AA[1] == 9, AA)

# tracking his jump
env, r = new_env(200)
to_jump_frame(env, r, 5)
check("his forward jump is tracked from the frame he left the ground: way toward the bot, spot 200",
      env._jump is not None and env._jump[1] == 200.0 and env._jump[2] == -1.0
      and env._mono - env._jump[0] == r.jf(), (env._jump, env._mono, r.jf()))
to_jump_frame(env, r, 41)
check("... and dropped once he lands", env._jump is None, env._jump)
env, r = new_env(200, act0=0x4600)
to_jump_frame(env, r, 5)
check("launched (a juggle, hit reaction in the air): not tracked, so combo-ender d2s are left alone",
      env._jump is None, env._jump)

# the policy picks d2 4 frames into his jump from 200
env, r = new_env(200)
to_jump_frame(env, r, 4)
n0 = len(env.pad.sets)
pre_due = env._aa_due(env._press_pre(M["d2"].steps[0]))
env.run(M["d2"])
jf, d = first_d2(env, r, n0)
spot = None
if jf is not None:
    tr, z = jumps.at(OPP, jf + FIRST_HIT)
    spot = (round(200 - tr), round(z))
check("pick 4 frames in from 200: 'ahead', held (block) and pressed once he will be in the box",
      pre_due == "ahead" and env.aa_holds == 1 and env.aa_hold_fired == 1 and jf is not None
      and 70 <= spot[0] <= 80 and spot[1] >= 120 and d == int(Dir.DOWN), (pre_due, jf, spot, env.aa_holds))
held = env.pad.sets[n0:n0 + 6]
check("... the frames before it hold block (crouching)", all(b & int(Btn.BLOCK) for _, b in held[:4]), held)

env, r = new_env(200, box=False)
to_jump_frame(env, r, 4)
n0 = len(env.pad.sets)
env.run(M["d2"])
jf_off, _ = first_d2(env, r, n0)
check("without aa_box the same pick presses at once, on its first frame (old behavior)",
      jf_off == 5 and env.aa_holds == 0,
      (jf_off, env.aa_holds))

env, r = new_env(200)
n0 = len(env.pad.sets)
env.run(M["d2"])
check("d2 picked with him standing: pressed at once", first_d2(env, r, n0)[0] is not None
      and first_d2(env, r, n0)[0] < 0 and env.aa_holds == 0, (first_d2(env, r, n0), env.aa_holds))

env, r = new_env(200, act0=0x4600)
to_jump_frame(env, r, 4)
n0 = len(env.pad.sets)
env.run(M["d2"])
check("d2 picked in a juggle (combo ender): pressed at once", first_d2(env, r, n0)[0] == 5
      and env.aa_holds == 0, (first_d2(env, r, n0), env.aa_holds))

env, r = new_env(60)
to_jump_frame(env, r, 1)
n0 = len(env.pad.sets)
env.run(M["d2"])
check("close jump from 60 (he comes down past the bot): already in the box, pressed at once",
      first_d2(env, r, n0)[0] == 2 and env.aa_holds == 0, (first_d2(env, r, n0), env.aa_holds))

env, r = new_env(200, cut_at=8)
to_jump_frame(env, r, 4)
n0 = len(env.pad.sets)
env.run(M["d2"])
check("hit out of his jump 8 frames in during the hold: the pick is dropped, no d2",
      first_d2(env, r, n0)[0] is None and env.aa_hold_dropped == 1, (first_d2(env, r, n0), env.aa_hold_dropped))

env, r = new_env(330)
to_jump_frame(env, r, 4)
n0 = len(env.pad.sets)
due = env._aa_due(env._press_pre(M["d2"].steps[0]))
env.run(M["d2"])
jf, _ = first_d2(env, r, n0)
check("jump from 330 lands short of the box: 'short', held to the old timing (land_in <= 20 with "
      "block held), pressed 2 frames later", due == "short" and jf is not None and 21 <= jf <= 23
      and env.aa_hold_fired == 1, (due, jf, env.aa_hold_fired))

# the reflex, from a guard
for box, want in ((True, "box"), (False, "old")):
    env, r = new_env(200, box=box)
    to_jump_frame(env, r, 2)
    n0 = len(env.pad.sets)
    while r.jf() < 36 and first_d2(env, r, n0)[0] is None:
        env.run(M["block"])
    jf, _ = first_d2(env, r, n0)
    spot = None if jf is None else (round(200 - jumps.at(OPP, jf + FIRST_HIT)[0]), round(jumps.at(OPP, jf + FIRST_HIT)[1]))
    if want == "box":
        check("reflex with aa_box, guarding from 200: fires once he will be in the box (first active "
              "frame 70-80 in front)", jf is not None and 70 <= spot[0] <= 80 and env.aa_box_fires == 1
              and env.antiairs == 1, (jf, spot, env.aa_box_fires, env.antiairs))
        jf_box = jf
    else:
        check("reflex without aa_box: the old timing, later (land_in 18-20, then the release gap)",
              jf is not None and jf > jf_box and 20 <= jf <= 24 and env.aa_box_fires == 0,
              (jf, spot, jf_box))

env, r = new_env(330)
to_jump_frame(env, r, 2)
n0 = len(env.pad.sets)
while r.jf() < 38:
    env.run(M["block"])
check("reflex with aa_box, short jump from 330: old rule, out of reach at its moment: no anti-air",
      first_d2(env, r, n0)[0] is None and env.antiairs == 0, (first_d2(env, r, n0), env.antiairs))

print("\n" + ("all passed" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
_sys.exit(1 if FAILS else 0)
