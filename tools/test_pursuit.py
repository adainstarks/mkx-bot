"""Checks for the 12-06 Pursuit fix with fake game states: no game needed.

    python tools/test_pursuit.py

Jason's Pursuit (Relentless, plain and EX) swaps the bot's inputs (RemapPad
presses through that) and, while it lasts, none of the bot's dashes or runs
come out (worstmm 07:54-14:20 vs Very Hard Jason: forward dash 0 of 33 picks,
run 1 of 49, back dash 1 of 25 before he was hit; 97% at other times). The
swap table is the debuff: it flips 25-29 frames into his Pursuit and back as
he is hit or after ~370 frames. So, while the table is not the identity and
he is not in a hit reaction (Env.pursuit_on):
  - moves that begin with a dash, run or fireball run cancel are not picked
    (PolicyBot.pursuit_mask: dash_f, dash_b, run, fbc, 2,1~fbc)
  - Env drops one that still reaches a dash or run before anything hit him
    (pursuit_drops), and {...} alternatives that would are passed over
    (pursuit_skips)
  - runs inside combos (after a hit) are untouched: the hit ends Pursuit
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

from mkx.actions import Macro, Step, action_set, route_steps  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir, RemapPad  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC = "char_scorpion_a"
MACROS = action_set(SC, "Hellfire")
M = {m.name: m for m in MACROS}
NAMES = [m.name for m in MACROS]
F, B = int(Dir.RIGHT), int(Dir.LEFT)         # facing right: forward = right
BLOCK = int(Btn.BLOCK)
IDENTITY = RemapPad.IDENTITY
# pattern seen on copy 1 (12-06 08:26): directions mirrored, 1<->2, 3<->4
SCRAMBLED = (0x2, 0x1, 0x8, 0x4, 0x40, 0x80, 0x10, 0x20)
DASHY = {"dash_f", "dash_b", "run", "fbc", "2,1~fbc"}


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(action=0x0000, y=0.0, stamina=100.0, meter=0.0):
    return Fighter(name=SC, life=1.0, meter=meter, stamina=stamina, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=0, move_hash=0)


class Script:
    """Fight frames 500, 501, ...: the bot standing at 0, the opponent 300
    away in action opp_action(frame)."""

    def __init__(self, opp_action=None, n=3000):
        self.f, self.end = 499, 500 + n
        self.opp_action = opp_action or (lambda f: 0x0000)

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(),
                         p2=fighter(action=self.opp_action(self.f), y=300.0))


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


class Table:
    """The game's swap table as table_fn sees it; .value can change."""

    def __init__(self, value=IDENTITY, fail=False):
        self.value, self.fail, self.reads = value, fail, 0

    def __call__(self):
        self.reads += 1
        if self.fail:
            raise OSError("read failed")
        return self.value


def new_env(table=None, opp_action=None, remap=True):
    rec = RecPad()
    pad = RemapPad(rec, table or Table()) if remap else rec
    env = Env(Script(opp_action), pad)
    env.sync()
    env.next_frame()
    return env, rec, pad


# 1. which moves start with a dash or run (before anything hit him) ---------------------------
got = {m.name for m in MACROS if Env.neutral_dash(m.steps)}
check("neutral_dash: dash_f, dash_b, run, fbc, 2,1~fbc and nothing else", got == DASHY, sorted(got))
check("neutral_dash: R_123's run comes after its hit-confirm (not counted)", not Env.neutral_dash(M["R_123"].steps))
check("neutral_dash: the jump-in's FBC runs come after its confirms (not counted)", not Env.neutral_dash(M["jump_f"].steps))
check("neutral_dash: a run after a block-confirm counts (he blocked: Pursuit still on)",
      Env.neutral_dash(route_steps("2,1 ?b24 run8 2")))
check("neutral_dash: a run after a hit-confirm does not", not Env.neutral_dash(route_steps("2,1 ?24 run8 2")))

# 2. RemapPad.scrambled and Env.pursuit_on ------------------------------------------------------
t = Table(IDENTITY)
rp = RemapPad(RecPad(), t)
check("scrambled: identity -> False", rp.scrambled() is False)
t.value = SCRAMBLED
check("scrambled: swapped -> True", rp.scrambled() is True)
t.fail = True
check("scrambled: read fails -> False, counted", rp.scrambled() is False and rp.read_fails == 1)

env, _, _ = new_env(Table(IDENTITY))
check("pursuit_on: identity table -> off", env.pursuit_on() is False)
tab = Table(SCRAMBLED)
env, _, _ = new_env(tab)
check("pursuit_on: swapped table -> on", env.pursuit_on() is True)
n = tab.reads
env.pursuit_on(); env.pursuit_on()
check("pursuit_on: the table is read once a frame", tab.reads == n, (n, tab.reads))
tab.value = IDENTITY
env.next_frame()
check("pursuit_on: next frame, identity again -> off", env.pursuit_on() is False)
for act, label in ((0x4601, "hit reaction 0x46"), (0x4201, "0x42")):
    env, _, _ = new_env(Table(SCRAMBLED), opp_action=lambda f, a=act: a)
    check(f"pursuit_on: swapped but he is in a {label} (a hit ends it) -> off", env.pursuit_on() is False)
env, _, _ = new_env(Table(SCRAMBLED), opp_action=lambda f: 0x4A01)
check("pursuit_on: swapped and he is blocking (0x4A) -> still on", env.pursuit_on() is True)
env, _, _ = new_env(remap=False)
check("pursuit_on: no RemapPad in the chain -> off", env.pursuit_on() is False)
env, _, _ = new_env(Table(SCRAMBLED, fail=True))
check("pursuit_on: table read fails -> off", env.pursuit_on() is False)


# 3. the pick mask ------------------------------------------------------------------------------
class Prefers:
    def __init__(self, first):
        self.first = first

    def q(self, obs):
        q = np.zeros(len(MACROS))
        q[NAMES.index(self.first)] = 2.0
        q[NAMES.index("wait")] = 1.0
        return q


bot = PolicyBot(MACROS, policy=None)
for on in (True, False):
    fake = SimpleNamespace(pursuit_on=lambda o=on: o)
    mk = bot.pursuit_mask(fake)
    got = set() if mk is None else {NAMES[i] for i in np.flatnonzero(~mk)}
    check(f"pursuit_mask, Pursuit {'on' if on else 'off'}: ruled out {sorted(got)}", got == (DASHY if on else set()))
check("pursuit_mask: an env without pursuit_on rules out nothing", bot.pursuit_mask(SimpleNamespace()) is None)
me = fighter(stamina=100.0, meter=1.0)
state = {"on": True}
fake = SimpleNamespace(seen=lambda: (me, fighter(y=100.0)), obs=lambda: np.zeros(4), aura_left=lambda lead=0: 0,
                       net_delay=0, pursuit_on=lambda: state["on"])
for name in ("dash_f", "run", "dash_b"):
    bot = PolicyBot(MACROS, policy=Prefers(name))
    pick = NAMES[bot.act(fake)]
    check(f"act(): {name} wanted under Pursuit -> its next choice, counted", pick == "wait"
          and (bot.masked_pursuit, bot.masked_top) == (1, 1), (pick, bot.masked_pursuit, bot.masked_top))
state["on"] = False
bot = PolicyBot(MACROS, policy=Prefers("dash_f"))
check("act(): ... with Pursuit over -> the dash", NAMES[bot.act(fake)] == "dash_f" and bot.masked_pursuit == 0)

# 4. Env drops a dash / run that still comes, passes over {...} alternatives ---------------------
for name, side in (("dash_f", F), ("dash_b", B), ("run", F)):
    env, rec, _ = new_env(Table(SCRAMBLED))
    out = env.run(M[name])
    check(f"env: {name} under Pursuit is dropped at its start (no horizontal press), counted",
          out.aborted and env.pursuit_drops == 1 and not any(d & (F | B) for d, _ in rec.sets),
          (out.aborted, env.pursuit_drops, rec.sets[:4]))
env, rec, _ = new_env(Table(IDENTITY))
out = env.run(M["dash_f"])
check("env: dash_f with the identity table plays", not out.aborted and env.pursuit_drops == 0 and env.dash_taps == 1,
      (out.aborted, env.pursuit_drops, env.dash_taps))
env, rec, _ = new_env(Table(SCRAMBLED), opp_action=lambda f: 0x4601)
out = env.run(M["dash_f"])
check("env: dash_f under a swapped table while he is in a hit reaction plays (the hit ends Pursuit)",
      not out.aborted and env.pursuit_drops == 0, (out.aborted, env.pursuit_drops))
env, rec, _ = new_env(Table(SCRAMBLED))
out = env.run(M["fbc"])
check("env: fbc under Pursuit stops at the run (no f+1+block pressed), counted",
      out.aborted and env.pursuit_drops == 1 and not any(b & BLOCK for _, b in rec.sets), (out.aborted, rec.sets))
# {run8 1|2}: under Pursuit the run alternative is passed over and 2 is played
alt = Macro("t_best", route_steps("{run8 1|2}"))
env, rec, _ = new_env(Table(SCRAMBLED))
out = env.run(alt)
fp, bp = int(Btn.FP), int(Btn.BP)
# (2 is the back punch; this table feeds its slot from the front punch switch, so RemapPad presses that)
check("env: {run8 1|2} under Pursuit plays 2 (run alternative passed over, counted)",
      env.pursuit_skips == 1 and env.best_counts == {"t_best:1": 1} and any(b & fp for _, b in rec.sets)
      and not any(d & (F | B) for d, _ in rec.sets),
      (env.pursuit_skips, env.best_counts, rec.sets[:6]))
env, rec, _ = new_env(Table(IDENTITY))
out = env.run(alt)
check("env: {run8 1|2} with the identity table runs", env.pursuit_skips == 0 and any(d & F for d, _ in rec.sets),
      (env.pursuit_skips, env.best_counts))
# the press through the swap table: the bot's forward walk lands as the table's swap (RemapPad)
env, rec, _ = new_env(Table(SCRAMBLED))
env.run(M["walk_f"])
check("env: walk_f under Pursuit still plays, as the swapped switch (left)", any(d & B for d, _ in rec.sets)
      and not any(d & F for d, _ in rec.sets), rec.sets[:3])

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
