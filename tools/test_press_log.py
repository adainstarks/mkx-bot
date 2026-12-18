"""Checks for the press log (12-05, mkx/env.py Env.press_log, mkx/intent.py)
with fake game states: no game needed.

    python tools/test_press_log.py

Every attack / throw / X-ray button the bot sets is logged with the pick or
reflex it came from and the move it means by its macro's own inputs: the
normal for its direction, the next hit of the macro's string, or the special
its own stick steps make (as the game reads a motion).
"""
import json
import os as _os
import sys as _sys
import tempfile
from pathlib import Path

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import numpy as np  # noqa: E402

from mkx.actions import action_set  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.runner import Recorder  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC = "char_scorpion_a"
M = {m.name: m for m in action_set(SC, "Hellfire")}


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(y=0.0, action=0x0000, life=1.0):
    return Fighter(name=SC, life=life, meter=1.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=0, move_hash=0)


class Quiet:
    """Both standing 300 apart (bot on the left unless flip), nothing happening."""

    def __init__(self, n=4000, flip=False, opp_action=0x0000):
        self.f, self.end, self.flip, self.opp_action = 499, 500 + n, flip, opp_action

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        a, b = (300.0, 0.0) if self.flip else (0.0, 300.0)
        # "being hit" scripts: his life goes down every frame (hit-confirms
        # want this macro to have hurt him)
        life = max(0.3, 1.0 - 0.002 * (self.f - 500)) if self.opp_action else 1.0
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(a),
                         p2=fighter(b, self.opp_action, life))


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


def new_env(**kw):
    env = Env(Quiet(**kw), RecPad())
    env.variation = "Hellfire"
    env.sync()
    env.next_frame()
    return env


def keys_of(env, picks):
    env.press_log.clear()
    for p in picks:
        env.run(M[p])
    return [(e[1], e[2], e[3], e[4], e[5]) for e in env.press_log]


def expect(name, picks, want, **kw):
    got = keys_of(new_env(**kw), picks)
    ok = [(g[3], g[4]) for g in got] == want and all(g[0] == "pick" for g in got)
    check(name, ok, f"got {got}" if not ok else "")


for flip in (False, True):
    side = " (facing left)" if flip else ""
    expect("1" + side, ["1"], [("SC_ATTACK1", "normal")], flip=flip)
    expect("d2" + side, ["d2"], [("SC_ATTACK2DOWN", "normal")], flip=flip)
    expect("b1" + side, ["b1"], [("SC_ATTACK1AWAY", "normal")], flip=flip)
    expect("f4" + side, ["f4"], [("SC_ATTACK4TOWARDS", "normal")], flip=flip)
    expect("f1 = plain 1 (no forward 1)" + side, ["f1"], [("SC_ATTACK1", "normal")], flip=flip)
    expect("b+3,2,f+2" + side, ["b+3,2,f+2"],
           [("SC_ATTACK3AWAY", "normal"), ("SC_ATTACK3AWAY_2", "string"),
            ("SC_ATTACK3AWAY_2_2TOWARDS", "string")], flip=flip)
    expect("2,1,4" + side, ["2,1,4"],
           [("SC_ATTACK2", "normal"), ("SC_ATTACK2_1", "string"), ("SC_ATTACK2_1_4", "string")],
           flip=flip)
    expect("b+1,2,1" + side, ["b+1,2,1"],
           [("SC_ATTACK1AWAY", "normal"), ("SC_ATTACK1AWAY_2", "string"),
            ("SC_ATTACK1AWAY_2_1", "string")], flip=flip)
    expect("teleport" + side, ["teleport"], [("SC_Teleport", "special")], flip=flip)
    expect("ex_teleport" + side, ["ex_teleport"], [("SC_TeleportEX", "special")], flip=flip)
    expect("fireball" + side, ["fireball"], [("SC_Fireball_TRAIT2", "special")], flip=flip)
    expect("ex_fireball" + side, ["ex_fireball"], [("SC_FireballEX_TRAIT2", "special")], flip=flip)
    expect("hellfire" + side, ["hellfire"], [("SC_HellFire_TRAIT2", "special")], flip=flip)
    expect("flame_aura" + side, ["flame_aura"], [("SC_Burner_TRAIT2", "special")], flip=flip)
    expect("spear" + side, ["spear"], [("SC_Spear", "special")], flip=flip)
    expect("ex_spear" + side, ["ex_spear"], [("SC_SpearEX", "special")], flip=flip)
    expect("takedown" + side, ["takedown"], [("SC_Takedown", "special")], flip=flip)
    expect("throw" + side, ["throw"], [("THROWAWAY", "throw")], flip=flip)
    expect("throw_f" + side, ["throw_f"], [("THROWTOWARDS", "throw")], flip=flip)
    expect("xray" + side, ["xray"], [("SC_SUPERMOVE", "xray")], flip=flip)
    # another macro's stick is not this press's motion (the motion hold keeps
    # the game from reading it either)
    expect("walk_b then f4: still f+4" + side, ["walk_b", "f4"],
           [("SC_ATTACK4TOWARDS", "normal")], flip=flip)
    expect("crouch then b3: still b+3" + side, ["crouch", "b3"],
           [("SC_ATTACK3AWAY", "normal")], flip=flip)
    expect("two picks of 1: two plain 1s" + side, ["1", "1"],
           [("SC_ATTACK1", "normal"), ("SC_ATTACK1", "normal")], flip=flip)

# a route with a cancel after its confirm: he is in hitstun the whole time.
# 12-06: the single cancels play their follow-up after the special (actions.CONVERT)
def expect_head(name, picks, want, **kw):
    got = keys_of(new_env(**kw), picks)
    ok = ([(g[3], g[4]) for g in got][:len(want)] == want and len(got) > len(want)
          and all(g[0] == "pick" for g in got))
    check(name, ok, f"got {got}" if not ok else "")


# cause AC (12-06): a route goes on past a special only once the special has started.
# Here the bot's fighter never shows a move, so the route stops right after the special's
# press (test_input_fixes.py aura_case: with the aura showing, the route goes on).
def expect_exact(name, picks, want, **kw):
    got = keys_of(new_env(**kw), picks)
    ok = [(g[3], g[4]) for g in got] == want and all(g[0] == "pick" for g in got)
    check(name, ok, f"got {got}" if not ok else "")


expect_exact("2,1~aura on hit: 2, 2_1, Flame Aura; the aura never shows here, so the route stops (AC)",
             ["2,1~aura"], [("SC_ATTACK2", "normal"), ("SC_ATTACK2_1", "string"),
                            ("SC_Burner_TRAIT2", "special")], opp_action=0x4600)
expect_exact("b+3~spear on hit: b+3, Spear; the spear never shows here, so the route stops (AC)",
             ["b+3~spear"], [("SC_ATTACK3AWAY", "normal"), ("SC_Spear", "special")], opp_action=0x4600)

# frames: the logged frame is the row the press shows in
env = new_env()
env.press_log.clear()
rows = []
env.run(M["1"], on_frame=lambda s, d, b: rows.append((s.frame, d, b)))
first = next(r for r in rows if r[2] & 1)
check("logged frame = the row whose pad shows the press", env.press_log[0][0] == first[0],
      f"{env.press_log[0][0]} vs {first[0]}")
check("only rising edges are logged (1 held 3 frames = 1 press)", len(env.press_log) == 1,
      str(env.press_log))

# the recorder writes them into the chunk
with tempfile.TemporaryDirectory() as td:
    rec = Recorder(Path(td) / "run", {"t": 1}, chunk=10_000)
    env = new_env()
    env.press_log.clear()
    out = env.run(M["2,1,4"], on_frame=rec.frame)
    rec.presses.extend(env.press_log)
    env.press_log.clear()
    rec.decision(np.zeros(3, np.float32), 0, out)
    rec.flush()
    with np.load(Path(td) / "run" / "chunk_0000.npz") as c:
        pr = json.loads(str(c["presses"]))
    check("recorder saves the presses with the chunk", [p[4] for p in pr] ==
          ["SC_ATTACK2", "SC_ATTACK2_1", "SC_ATTACK2_1_4"], str(pr))
    check("recorder clears them after a flush", rec.presses == [])

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
_sys.exit(1 if FAILS else 0)
