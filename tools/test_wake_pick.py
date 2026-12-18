"""Checks for the get-up pick (12-12, train.py --wake-pick N) with fake game states.

    python tools/test_wake_pick.py

  - off: the first pick after a knockdown is made on the first free row (the rise), as before
  - --wake-pick 4: it is made with 4 rows of the get-up left (the get-up is 9 rows)
  - a guard picked there holds block from that row to the end of the get-up (PLAN 12-12 10:2x: a guard has to be held
    3+ rows before the end to stop a meaty attack), standing against him attacking in the air
  - any other pick is pressed with link_lead (2) rows left, the row --wake-air's early pick (wake_lead) presses it on
  - with wake_lead on as well, the get-up pick comes first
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
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, SZ = "char_scorpion_a", "char_subzero_b"
M = {m.name: m for m in action_set(SC, "Hellfire")}
FP, BL = int(Btn.FP), int(Btn.BLOCK)
G = 560                       # first get-up row; 0x6202 on G .. G+8, the rise (free) from G+9


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def F(name, y=0.0, z=0.0, action=0x0000, h=0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=z, action=action, flags=0,
                   phase=1 if h else 0, move_hash=h, block_req=0, can_block=True)


class Script:
    def __init__(self, spot, n=2000):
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
        self.sets, self.env = [], None

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        st = self.env._state if self.env is not None else None
        self.sets.append((st.frame if st is not None else None, int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


def me_at(f):
    return F(SC, 0.0, action=0x460D if f < G else 0x6202 if f < G + 9 else 0x2003 if f < G + 30 else 0x0000)


def idle(f):
    return me_at(f), F(SZ, 200.0)


def air_attack(f):            # him in a jump attack near the bot from G+2 on (an overhead: stand)
    return me_at(f), F(SZ, 120.0, z=80.0, action=0x5201 if f >= G + 2 else 0x2005, h=0xA1 if f >= G + 2 else 0)


def new_env(spot, wake_pick=0, wake_lead=False):
    pad = RecPad()
    env = Env(Script(spot), pad)
    pad.env = env
    env.release_gap = 2
    env.net_delay = 3
    env.link_lead = 2
    env.wake_pick = wake_pick
    env.wake_lead = wake_lead
    env.sync()
    for _ in range(30):
        env.next_frame()
    return env, pad


def after(pad, f0, btn):
    return [f for f, d, b in pad.sets if f is not None and f >= f0 and b & btn]


env, pad = new_env(idle)
env.run(M["wait"])
check("off: the first pick after the knockdown is made on the first free row (G+9)", env._state.frame == G + 9
      and env.wake_picks == 0, (env._state.frame - G, env.wake_picks))

env, pad = new_env(idle, wake_lead=True)
env.run(M["wait"])
check("wake_lead alone: made with link_lead (2) rows of the get-up left (G+7)", env._state.frame == G + 7,
      env._state.frame - G)
n0 = len(pad.sets)
env.run(M["1"])
fp_lead = after(pad, G, FP)
check("... and its 1 is set on that row", fp_lead[:1] == [G + 7], [f - G for f in fp_lead[:2]])

env, pad = new_env(idle, wake_pick=4)
env.run(M["wait"])
check("--wake-pick 4: made with 4 rows of the get-up left (G+5), one pick counted", env._state.frame == G + 5
      and env.wake_picks == 1 and env._wake_pending == 4, (env._state.frame - G, env.wake_picks, env._wake_pending))
env.run(M["1"])
fp = after(pad, G, FP)
check("... an attack picked there waits and is set where wake_lead sets it (G+7)", fp[:1] == [G + 7],
      [f - G for f in fp[:2]])
check("... nothing pending afterwards", env._wake_pending is None and env.wake_pick_guards == 0,
      (env._wake_pending, env.wake_pick_guards))

for name in ("block", "block_low"):
    env, pad = new_env(idle, wake_pick=4)
    env.run(M["wait"])
    n0 = len(pad.sets)
    env.run(M[name])
    rows = {f: (d, b) for f, d, b in pad.sets[n0:] if f is not None}
    held = [f - G for f in range(G + 5, G + 9) if rows.get(f, (0, 0))[1] & BL]
    check(f"--wake-pick 4, {name}: block set on every get-up row from G+5 to G+8 (held 4 rows before free)",
          held == [5, 6, 7, 8] and env.wake_pick_guards == 1, (held, env.wake_pick_guards))
    check(f"... then its own guard step plays from the first free row (block still set at G+9)",
          bool(rows.get(G + 9, (0, 0))[1] & BL), rows.get(G + 9))

env, pad = new_env(air_attack, wake_pick=4)
env.run(M["wait"])
n0 = len(pad.sets)
env.run(M["block"])
rows = {f: (d, b) for f, d, b in pad.sets[n0:] if f is not None}
check("him attacking in the air near: the get-up guard is standing (no down) on G+5..G+8",
      all(rows.get(f, (9, 0))[0] & int(Dir.DOWN) == 0 and rows.get(f, (0, 0))[1] & BL for f in range(G + 5, G + 9)),
      [rows.get(f) for f in range(G + 5, G + 9)])

env, pad = new_env(idle, wake_pick=4, wake_lead=True)
env.run(M["wait"])
check("--wake-pick 4 with wake_lead on: the get-up pick comes first (G+5)", env._state.frame == G + 5
      and env.wake_picks == 1 and env.wake_early == 0, (env._state.frame - G, env.wake_picks, env.wake_early))

env, pad = new_env(idle, wake_pick=2)
env.run(M["wait"])
check("--wake-pick 2 (not above link_lead): off, the pick on the first free row", env._state.frame == G + 9
      and env.wake_picks == 0, (env._state.frame - G, env.wake_picks))

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
