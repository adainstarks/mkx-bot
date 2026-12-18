"""Checks for the early anti-air hold (12-12, mkx/env.py Env.aa_early, train.py --aa-early) with fake game
states: no game needed.

    python tools/test_aa_early.py

P2 (Kitana's forward jump path, 40 frames in the air) jumps at the bot standing at 0. With aa_early = 11 a d2
the policy picks fewer than 11 frames after his take-off is held (block) and pressed so that the press log has
it 11 frames after he left the ground (the frame the online check counted); picked later, on the ground, in a
juggle, in a back jump, or with aa_early 0 it goes out at once as before; a jump cut by a hit during the hold
drops it.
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


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def me():
    return Fighter(name=SC, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=0.0, z=0.0,
                   action=0x0000, flags=0, phase=0, move_hash=0)


class Jumper:
    """The bot stands at 0; he stands at y0 and at frame j0 jumps (act0 on the jump: 0x2004 his forward jump,
    0x2006 a back jump, 0x4600 launched: a juggle), 40 frames in the air; from frame `cut` he is in a hit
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
        return self.f - self.j0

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


def new_env(y0, act0=0x2004, cut_at=None, early=11, lead=3):
    r = Jumper(y0, act0=act0)
    env = Env(r, RecPad())
    env.aa_early = early
    env.sync()
    env.next_frame()
    env.antiair = AA
    env._sensory = FakeSens(r)
    r.j0 = env.state.frame + lead
    if cut_at is not None:
        r.cut = r.j0 + cut_at
    return env, r


def to_jump_frame(env, r, k):
    while r.jf() < k:
        env.run(WAIT1)


def d2_logged(env, r, n0):
    """(jump frame the press log has for the first d2 press from entry n0 on, its source), or (None, None)."""
    for p in env.press_log[n0:]:
        if p[2] == "d2" and p[3] == 0:
            return int(p[0]) - r.j0, p[1]
    return None, None


check("off by default; 11 frames when on", Env.aa_early == 0 and Env.AA_EARLY == 11, (Env.aa_early, Env.AA_EARLY))
check("anti-air option is d2", AA is not None and AA[0].name == "d2", AA)

env, r = new_env(200)
to_jump_frame(env, r, 5)
check("his take-off is followed: 5 frames since", env._up_t0 is not None and env._mono - env._up_t0 == 5,
      (env._up_t0, env._mono))
to_jump_frame(env, r, 41)
check("... and forgotten once he lands", env._up_t0 is None, env._up_t0)

# old timing for reference: aa_early off, pick 4 frames into his jump
env, r = new_env(200, early=0)
to_jump_frame(env, r, 4)
n0 = len(env.press_log)
env.run(M["d2"])
jf_off, src_off = d2_logged(env, r, n0)
check("off: the pick presses at once", jf_off is not None and jf_off <= 6 and env.aa_holds == 0, (jf_off, src_off))

for k in (0, 4, 9):
    env, r = new_env(200)
    to_jump_frame(env, r, k)
    n0, s0 = len(env.press_log), len(env.pad.sets)
    env.run(M["d2"])
    jf, src = d2_logged(env, r, n0)
    held = env.pad.sets[s0:s0 + 3]
    want = (11,) if k < 8 else (11, 12, 13)     # from 9 in, the block's release gap alone runs past 11
    check(f"picked {k} frames in: held and pressed {want[0]}{'-13' if k >= 8 else ''} frames after his take-off (press log)",
          jf in want and src == "pick_aa" and env.aa_holds == 1 and env.aa_hold_fired == 1,
          (jf, src, env.aa_holds, env.aa_hold_fired))
    if k == 0:
        check("... blocking meanwhile", all(b & int(Btn.BLOCK) for _, b in held), held)

for k in (11, 15):
    env, r = new_env(200)
    to_jump_frame(env, r, k)
    n0 = len(env.press_log)
    env.run(M["d2"])
    jf, src = d2_logged(env, r, n0)
    check(f"picked {k} frames in: pressed at once", jf is not None and jf <= k + 2 and env.aa_holds == 0,
          (jf, src, env.aa_holds))

env, r = new_env(200)
n0 = len(env.press_log)
env.run(M["d2"])
check("picked with him standing: pressed at once", d2_logged(env, r, n0)[0] is not None and env.aa_holds == 0,
      (d2_logged(env, r, n0), env.aa_holds))

for act, what in ((0x4600, "a juggle (combo ender)"), (0x2006, "his back jump")):
    env, r = new_env(200, act0=act)
    to_jump_frame(env, r, 4)
    n0 = len(env.press_log)
    env.run(M["d2"])
    jf, src = d2_logged(env, r, n0)
    check(f"picked 4 frames into {what}: pressed at once", jf is not None and jf <= 6 and env.aa_holds == 0,
          (jf, src, env.aa_holds))

env, r = new_env(200, cut_at=7)
to_jump_frame(env, r, 3)
n0 = len(env.press_log)
env.run(M["d2"])
check("hit out of his jump 7 frames in during the hold: dropped, no d2",
      d2_logged(env, r, n0)[0] is None and env.aa_hold_dropped == 1 and env.aa_hold_fired == 0,
      (d2_logged(env, r, n0), env.aa_hold_dropped))

env, r = new_env(200)
to_jump_frame(env, r, 4)
env._getup = env._mono
n0 = len(env.press_log)
env.run(M["d2"])
check("the bot getting up (the wake rules time that d2): pressed at once", env.aa_holds == 0
      and d2_logged(env, r, n0)[0] is not None, (d2_logged(env, r, n0), env.aa_holds))

src = open(_os.path.join(_ROOT, "mkx", "env.py"), encoding="utf-8").read()
check("the hold comes before the aa_box hold in the pick's chain",
      0 < src.index("self._aa_early_hold(frame, acc, old_block)") < src.index("and self._aa_pick(frame, acc, old_block)"))
tsrc = open(_os.path.join(_ROOT, "train.py"), encoding="utf-8").read()
check("train.py: --aa-early auto = on with --online, recorded in meta",
      '"--aa-early"' in tsrc and 'args.aa_early == "auto" and bool(args.online)' in tsrc and 'meta["aa_early"]' in tsrc)

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
