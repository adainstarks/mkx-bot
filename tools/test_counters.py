"""Checks for the counters for the loss study's players (12-08, mkx/counters.py,
train.py --counters; option C of the A + B + C tournament), no game needed:
- C1 Tremor (any costume): inside his f+1 range while he is free on the ground,
  'wait' and 'walk_f' turned away, everything else kept; not beyond the range,
  not while he attacks or is in the air
- C2 Shinnok: from 150 out while he is free on the ground, 'dash_f' and 'run'
  turned away, walking forward kept; not closer, not while he attacks
- C3 Shinnok's Air Teleport: from its first frame only the blocks until he is
  free on the ground again (or 120 frames); counted once per teleport; the fight
  frame going back resets; other characters' moves never start it
- PolicyBot: the counters' mask joins the others, never empties the set, and
  counts the first choice it turned away under its counter
- Env feeds env.counters from the state the bot sees (with --hide-frames, late)
- train.py: the option parses

    python tools/test_counters.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import counters as cmod, movedata  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.counters import Counters  # noqa: E402
from mkx.env import Env, NoFight  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


def hash_func(char, func):
    return next(h for h, e in movedata._hashes(char).items() if e.get("func") == func)


TELE = hash_func("char_shinnok_a", "pFuncAirTeleport")
JATK = hash_func("char_shinnok_a", "attack1jumpup")
LAND = hash_func("char_shinnok_a", "AirTeleportLand")
RB = hash_func("char_shinnok_a", "pFuncRapidBlast")
BOT = "char_scorpion_a"


def F(action=0x0000, move_hash=0, y=0.0, z=0.0, name="char_shinnok_f"):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=z,
                   action=action, flags=0, phase=0, move_hash=move_hash)


ME = F(name=BOT)
macros = action_set(BOT, "Hellfire")
idx = {m.name: i for i, m in enumerate(macros)}
BLOCKS = {"block", "block_low", "guard"}

# -- C1 --------------------------------------------------------------------------------
c = Counters(macros)
ok = c.mask(ME, F(y=150.0, name="char_tremor_c"))
off = {m.name for m, k in zip(macros, ok) if not k} if ok is not None else None
check("C1: Tremor (costume c) free at 150: wait and walk_f turned away", (off, c.last), ({"wait", "walk_f"}, "c1"))
check("C1: at the range edge (205) still on", c.mask(ME, F(y=205.0, name="char_tremor_a")) is not None, True)
check("C1: beyond the range (206) off", c.mask(ME, F(y=206.0, name="char_tremor_a")), None)
check("C1: he is attacking: off", c.mask(ME, F(0x5200, 1, y=150.0, name="char_tremor_a")), None)
check("C1: he is in the air: off", c.mask(ME, F(0x2005, y=150.0, z=60.0, name="char_tremor_a")), None)
check("C1: crouching counts as free", c.mask(ME, F(0x0100, y=150.0, name="char_tremor_a")) is not None, True)
check("C1: counted", c.applied["c1"], 3)

# -- C2 --------------------------------------------------------------------------------
c = Counters(macros)
ok = c.mask(ME, F(y=200.0))
off = {m.name for m, k in zip(macros, ok) if not k} if ok is not None else None
check("C2: Shinnok free at 200: dash_f and run turned away, walking forward kept",
      (off, c.last, bool(ok[idx["walk_f"]])), ({"dash_f", "run"}, "c2", True))
check("C2: far (600) still on", c.mask(ME, F(y=600.0)) is not None, True)
check("C2: closer than 150: off", c.mask(ME, F(y=149.0)), None)
check("C2: he is throwing Rapid Blast: off", c.mask(ME, F(0x5200, RB, y=300.0)), None)
check("C2: another character at 300: off", c.mask(ME, F(y=300.0, name="char_liukang_a")), None)

# -- C3 --------------------------------------------------------------------------------
c = Counters(macros)
for f in range(90, 100):
    c.frame(ME, F(y=200.0), f)
c.frame(ME, F(0x5200, TELE, y=200.0, z=200.0), 100)
ok = c.mask(ME, F(0x5200, TELE, y=200.0, z=200.0))
kept = {m.name for m, k in zip(macros, ok) if k}
check("C3: his Air Teleport: only the blocks kept", (kept, c.last, c.teleports), (BLOCKS, "c3", 1))
for f in range(101, 130):
    c.frame(ME, F(0x5200, TELE if f < 128 else JATK, y=50.0, z=150.0), f)
check("C3: through his air attack, still on, counted once", (c.teleporting, c.teleports), (True, 1))
for f in range(130, 152):
    c.frame(ME, F(0x5200, LAND, y=50.0, z=50.0), f)
check("C3: landing (still off the ground): on", c.teleporting, True)
c.frame(ME, F(0x0000, 0, y=50.0), 156)
check("C3: free on the ground again: over", c.teleporting, False)
check("C3: after it, at 50 nothing acts (C2 starts at 150)", c.mask(ME, F(y=50.0)), None)
c = Counters(macros)
c.frame(ME, F(y=200.0), 99)
c.frame(ME, F(0x5200, TELE, y=200.0, z=200.0), 100)
for f in range(101, 221):
    c.frame(ME, F(0x4600, 7, y=200.0, z=80.0), f)
check("C3: still in the air 120 frames on: on", c.teleporting, True)
c.frame(ME, F(0x4600, 7, y=200.0, z=80.0), 221)
check("C3: 121 frames on: over", c.teleporting, False)
c = Counters(macros)
c.frame(ME, F(y=200.0), 99)
c.frame(ME, F(0x5200, TELE, y=200.0, z=200.0), 100)
c.frame(ME, F(y=200.0), 3)
check("C3: the fight frame going back: reset", c.teleporting, False)
c = Counters(macros)
c.frame(ME, F(y=200.0, name="char_tremor_a"), 99)
c.frame(ME, F(0x5200, TELE, y=200.0, z=200.0, name="char_tremor_a"), 100)
check("C3: the same hash on another character: nothing", (c.teleporting, c.teleports), (False, 0))

# -- PolicyBot -----------------------------------------------------------------------------
bot = PolicyBot(macros, policy=None, epsilon=1.0, reach=None)
for n in ("xray_ok",):
    setattr(bot, n, lambda *a: True)
for n in ("stuff_mask", "fireball_mask", "hellfire_mask", "meter_mask", "stamina_mask", "pursuit_mask",
          "aura_mask", "dead_pick_mask", "oki_timing_mask", "zoner_range_mask", "adapt_mask"):
    setattr(bot, n, lambda *a: None)


class StubEnv:
    counters = None
    pokes = None
    net_delay = 3
    opp = F(y=200.0)

    def seen(self):
        return ME, self.opp

    def obs(self):
        return 0


env = StubEnv()
env.counters = Counters(macros)
al = bot.allowed(env)
check("allowed(): the counters' mask applied (C2)", (bool(al[idx["dash_f"]]), bool(al[idx["walk_f"]])), (False, True))
q = np.zeros(len(macros))
q[idx["dash_f"]] = 1.0
bot.policy, bot.epsilon = SimpleNamespace(q=lambda obs: q), 0.0
bot._mixup = lambda env, q, ok, pick: pick
a = bot.act(env)
check("act(): the first choice (dash_f) turned away, counted under c2", (a != idx["dash_f"], dict(env.counters.masked)),
      (True, {"c2": 1}))
env.counters.frame(ME, F(y=200.0), 99)
env.counters.frame(ME, F(0x5200, TELE, y=200.0, z=200.0), 100)
env.opp = F(0x5200, TELE, y=200.0, z=200.0)
only_atk = np.zeros(len(macros), dtype=bool)
only_atk[idx["3"]] = True
bot.meter_mask = lambda me: only_atk.copy()
al2 = bot.allowed(env)
check("allowed(): would leave nothing -> the counters' mask is dropped", (int(al2.sum()), bool(al2[idx["3"]]), bot._ctr_ok),
      (1, True, None))


# -- Env feeds the counters ----------------------------------------------------------------
class ScriptReader:
    def __init__(self, polls, who):
        self.polls, self.i, self.who, self.p = list(polls), 0, who, None

    def clock(self):
        if self.i >= len(self.polls):
            raise RuntimeError("end of script")
        t, f = self.polls[self.i]
        self.i += 1
        return t, f

    def frame(self):
        return self.clock()[1]

    def ticks(self):
        return self.polls[max(self.i - 1, 0)][0]

    def read(self):
        t, f = self.polls[max(self.i - 1, 0)]
        p1, p2 = self.who(f)
        return GameState(frame=f, ticks=t, timer=99, p1=p1, p2=p2)

    def trait(self, idx):
        return None


class Pad:
    kind = "test"

    def set(self, *a, **k):
        pass

    def release(self):
        pass

    def tap(self, *a, **k):
        pass

    def close(self):
        pass


def who(f):
    return ME, (F(0x5200, TELE, y=200.0, z=200.0) if 1010 <= f < 1040 else F(y=200.0))


def run_env(hide):
    env = Env(ScriptReader([(5000 + k, 1000 + k) for k in range(60)], who), Pad(), hide_frames=hide)
    env.counters = Counters(macros)
    env.sync()
    at = None
    try:
        for _ in range(55):
            s = env.next_frame()
            if at is None and env.counters.teleporting:
                at = s.frame
    except NoFight:
        pass
    return env.counters, at


c0, at0 = run_env(0)
check("env: his Air Teleport seen at frame 1010", (at0, c0.teleports), (1010, 1))
c3, at3 = run_env(3)
check("env with --hide-frames 3: seen 3 frames late", (at3, c3.teleports), (1013, 1))

# -- train.py ------------------------------------------------------------------------------
sys.argv = ["train.py"]
import train  # noqa: E402

check("train: --counters parses", (train.parse_args(["--counters"]).counters, train.parse_args([]).counters), (True, False))
check("module constants", (cmod.C1_RANGE, cmod.C2_NEAR, cmod.TELE_MAX), (205.0, 150.0, 120))

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
