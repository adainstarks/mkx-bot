"""Checks for the knockdown-timing gate (12-08, mkx/oki_gate.py, train.py
--oki-gate), no game needed: the LieTracker (lying frames, skipped frames, the
rise, rollback gaps, the same frame twice, a step back, a new round, the cause
window, dead fighters), OkiTables.rise_left (the 5th percentile of the lengths
still possible, the earlier population, the fall-back, too few lengths),
OkiGate.held_back (the busy margin, Hell Fire and the moves that hit him down
never held, non-attacks never held, only while he lies), the PolicyBot mask
(the next choice taken, the count, off without a tracker or a gate, random
picks), the learner's masker still running, and Env._push / sync feeding and
resetting the tracker. Also the real data/moves/oki_tables.json, when built.

    python tools/test_oki_gate.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import movedata  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.oki_gate import LIE, LieTracker, OkiGate, OkiTables, is_attack  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

RISE = 0x6202
fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


# ---------------------------------------------------------------- LieTracker
tr = LieTracker()
for f in range(100, 110):
    tr.update_me(f, 0xAAAA if f >= 105 else 0)
    tr.update_opp(f, 0x0000, True)
check("standing: not down", (tr.down, tr.knockdowns), (False, 0))
tr.update_me(110, 0xAAAA)
tr.update_opp(110, LIE, True)
check("first lying frame: down, cause = the bot's last move hash, lain 1",
      (tr.down, tr.knockdowns, tr.cause, tr.lain), (True, 1, 0xAAAA, 1))
for f in range(111, 120):
    tr.update_opp(f, LIE, True)
check("10 lying frames", tr.lain, 10)
tr.update_opp(122, LIE, True)                 # the reader skipped 120, 121
check("frames skipped while lying count as lying (step 3)", tr.lain, 13)
tr.update_opp(122, LIE, True)
check("the same frame again: nothing", tr.lain, 13)
tr.update_opp(120, LIE, True)
check("a step back (rollback): nothing", (tr.lain, tr.knockdowns), (13, 1))
tr.update_opp(130, LIE, True)                 # the reader skipped 123-129
check("a skip of 8 frames, lying on both sides: the same knockdown, skipped frames lying",
      (tr.knockdowns, tr.lain), (1, 21))
tr.update_opp(131, 0x0000, True)
tr.update_opp(132, 0x0000, True)
check("2 frames out of the down states (rollback flicker): still down", tr.down, True)
tr.update_opp(133, LIE, True)
check("... back to lying: the same knockdown", (tr.knockdowns, tr.lain), (1, 22))
for f in range(134, 140):
    tr.update_opp(f, RISE, True)
check("rising: still down, lain unchanged", (tr.down, tr.lain), (True, 22))
for f in range(140, 144):
    tr.update_opp(f, 0x0000, True)
check("up for 4 frames: no longer down", tr.down, False)
for f in range(200, 205):
    tr.update_opp(f, LIE, True)
check("next knockdown: counted, lain from 1, no cause (the bot's last hash is 95 frames old)",
      (tr.knockdowns, tr.lain, tr.cause), (2, 5, 0))
tr.update_opp(240, 0x0000, True)
tr.update_opp(262, LIE, True)                 # 22 frames unseen (more than MAX_SKIP)
check("seen down again after a skip longer than MAX_SKIP: a new knockdown", (tr.knockdowns, tr.lain), (3, 1))
tr.update_opp(150, 0x0000, True)              # the fight frame dropped 112: a new round
check("a new round resets", (tr.down, tr.knockdowns, tr.lain), (False, 0, 0))
tr.update_opp(151, LIE, False)
check("dead (life 0): not a knockdown", tr.down, False)

# ---------------------------------------------------------------- OkiTables
data = {"lie": {"online": {"TakedownHit": {"50": 20, "51": 20, "66": 5, "81": 5},
                           "rare": {"10": 5}},
                "training": {"TakedownHit": {"65": 30, "66": 10}, "-": {"40": 40}}},
        "active": {"d3": {"est": 13.0}, "d1": {"est": 12.0}, "1,2,3~tele": {"est": 42.0},
                   "flame_aura": {"est": 10.0}, "ex_hellfire": {"est": 5.0}, "b2": {"est": 30.0}},
        "otg": {"flame_aura": {"otg": True}, "d3": {"otg": False}}}
tb = OkiTables(data)
check("rise_left after a takedown, just down: the earlier population (online 50)",
      tb.rise_left("TakedownHit", 0), 50.0)
check("... lain 52: lengths 66/81 online, 65/66 training -> 65 - 52",
      tb.rise_left("TakedownHit", 52), 13.0)
check("... lain 80: only 81 left online (5 >= MIN_LEFT)", tb.rise_left("TakedownHit", 80), 1.0)
check("... lain 81: nothing longer anywhere -> None", tb.rise_left("TakedownHit", 81), None)
check("a cause with < MIN_CAUSE knockdowns: all lengths (p5 of all 135 = 40)",
      tb.rise_left("rare", 0), 40.0)
check("no cause hash ('-'): its own lengths (training 40)", tb.rise_left("-", 10), 30.0)
check("otg set", tb.otg, {"flame_aura"})

# ---------------------------------------------------------------- OkiGate
names = ["d3", "1,2,3~tele", "flame_aura", "ex_hellfire", "block", "d1", "b2"]
attacks = [True, True, True, True, False, True, True]
g = OkiGate(tb, names, attacks)
check("gate list: Hell Fire, the otg move and non-attacks left out",
      sorted(names[i] for i, _ in g.est), ["1,2,3~tele", "b2", "d1", "d3"])
# lain 32 after a takedown: online lengths > 32 p5 = 50 -> 18 left; training 65 -> 33; earliest 18
check("he lies, 18 frames to his earliest rise: d3 (13) and d1 (12) held, not 1,2,3~tele (42)",
      sorted(names[i] for i in g.held_back(LIE, 0x0000, 32, "TakedownHit")), ["d1", "d3"])
check("... the bot busy (0x52 attack): +2 margin, still held (15 < 18)",
      sorted(names[i] for i in g.held_back(LIE, 0x5201, 32, "TakedownHit")), ["d1", "d3"])
# lain 36: 14 left -> d3 13 < 14 held when free; 15 > 14 not when busy; d1 14 > ... 12+2 = 14 not < 14
check("lain 36 (14 left), free: d3 and d1 held",
      sorted(names[i] for i in g.held_back(LIE, 0x0000, 36, "TakedownHit")), ["d1", "d3"])
check("lain 36, busy: neither (13+2 and 12+2 not before 14)",
      g.held_back(LIE, 0x5201, 36, "TakedownHit"), [])
check("he is rising, not lying: nothing held", g.held_back(RISE, 0x0000, 36, "TakedownHit"), [])
check("no estimate (lain past every length): nothing held", g.held_back(LIE, 0x0000, 81, "TakedownHit"), [])

# ---------------------------------------------------------------- PolicyBot
macros = action_set("char_scorpion_a", "Hellfire")
mnames = [m.name for m in macros]
for n in ("d3", "d1", "1,2,3~tele", "flame_aura", "block"):
    check(f"{n} in the Hellfire move list", n in mnames, True)
check("is_attack: d3 yes, block no", (is_attack(macros[mnames.index("d3")]), is_attack(macros[mnames.index("block")])),
      (True, False))
TAKEDOWN_H = next((h for h, e in movedata._hashes("char_scorpion_a").items() if e.get("func") == "TakedownHit"), 0)
check("a TakedownHit hash in the move data", TAKEDOWN_H != 0, True)


def fighter(action, name="char_scorpion_a", move_hash=0):
    return SimpleNamespace(action=action, y=0.0, life=1.0, stamina=100.0, meter=0.0, phase=0, block_req=0,
                           name=name, move_hash=move_hash)


def lying_tracker(lain, cause=TAKEDOWN_H):
    t = LieTracker()
    t.update_me(999, cause)
    for i in range(lain):
        t.update_opp(1000 + i, LIE, True)
    return t


st = {"me": fighter(0x0000), "opp": fighter(LIE, "char_kitana_a"), "oki": lying_tracker(32)}
env = SimpleNamespace(seen=lambda: (st["me"], st["opp"]), obs=lambda: np.zeros(4), aura_left=lambda lead=0: 0,
                      net_delay=0, free=lambda: True, opponent_in_hitstun=lambda: False,
                      fighters=lambda s=None: (st["me"], st["opp"]))
env.oki = st["oki"]
bot = PolicyBot(macros, policy=None)
check("gate off (no OkiGate): no mask", bot.oki_timing_mask(env, st["me"], st["opp"]), None)
bot.oki_gate = OkiGate.for_macros(tb, macros)
m = bot.oki_timing_mask(env, st["me"], st["opp"])
held = sorted(mnames[i] for i in np.flatnonzero(~m)) if m is not None else None
check("he lies 32 frames after a takedown: d3 and d1 held, nothing else", held, ["d1", "d3"])
check("... the cause resolved from the bot's move hash", bot._oki_cause, "TakedownHit")
noenv = SimpleNamespace(**{k: v for k, v in vars(env).items() if k != "oki"})
check("an env without a tracker (the learner's ReplayEnv): no mask", bot.oki_timing_mask(noenv, st["me"], st["opp"]),
      None)
env.oki = LieTracker()
check("tracker not down: no mask", bot.oki_timing_mask(env, st["me"], st["opp"]), None)
env.oki = st["oki"]


class Policy:
    def q(self, obs):
        q = np.zeros(len(macros))
        q[mnames.index("d3")], q[mnames.index("block")] = 3.0, 1.0
        return q


bot = PolicyBot(macros, policy=Policy())
bot.oki_gate = OkiGate.for_macros(tb, macros)
check("the network wants d3 while he lies: block (the next choice) instead", mnames[bot.act(env)], "block")
check("... counted once", (bot.masked_oki, bot.masked_top), (1, 1))
st["opp"] = fighter(0x0000, "char_kitana_a")
env.oki = LieTracker()
check("he is up: d3", mnames[bot.act(env)], "d3")
check("... not counted", (bot.masked_oki, bot.masked_top), (1, 1))
st["opp"] = fighter(LIE, "char_kitana_a")
env.oki = lying_tracker(32)
bot.epsilon, bot.rng = 1.0, np.random.default_rng(0)
picks = {mnames[bot.act(env)] for _ in range(3000)}
check("random picks while he lies never take d3 / d1", bool(picks & {"d3", "d1"}), False)
check("... but do take 1,2,3~tele and flame_aura", {"1,2,3~tele", "flame_aura"} <= picks, True)

# the A/B coin (train.py --oki-gate-share) and the log
check("log: one knockdown (gate on), one held pick", [e[0] for e in bot.oki_log][:1] + [e[0] for e in bot.oki_log
      if e[0] == "held"][:1], ["kd", "held"])
held_e = next(e for e in bot.oki_log if e[0] == "held")
check("... the held pick: the knockdown's first frame, lain 32, d3", (held_e[1], held_e[2], held_e[3]), (1000, 32, "d3"))
ab = PolicyBot(macros, policy=Policy())
ab.oki_gate = OkiGate.for_macros(tb, macros)
ab.oki_share = 0.0
env.oki = lying_tracker(32)
check("share 0: the gate off for the knockdown, d3 picked", mnames[ab.act(env)], "d3")
check("... logged as a knockdown with the gate off, nothing held", (ab.oki_log, ab.masked_oki),
      ([("kd", 1000, False, "none")], 0))
ab.act(env)
check("... the same knockdown: no second coin", len(ab.oki_log), 1)
ab.oki_share = 0.5
ons = []
for i in range(400):
    t = LieTracker()
    for f in range(32):
        t.update_opp(5000 + 1000 * i + f, LIE, True)
    env.oki = t
    ab.act(env)
    ons.append(ab.oki_log[-1][2] if ab.oki_log[-1][0] == "kd" else None)
check("share 0.5: a coin per knockdown, about half on", 160 <= sum(1 for x in ons if x) <= 240, True)
st["opp"] = fighter(LIE, "char_kitana_a")
env.oki = lying_tracker(32)

# the learner's masker runs PolicyBot.allowed through ReplayEnv (no tracker)
from mkx.dataset import state_from_row  # noqa: E402
from mkx.target_mask import TargetMasker  # noqa: E402
row = np.zeros(25)
row[1], row[9], row[3], row[11], row[12] = 1.0, 1.0, 100.0, 100.0, 300.0
row[14] = LIE
tm = TargetMasker("char_scorpion_a", "Hellfire", mnames, me=0, own_bot=True)
for f in range(3):
    row[0] = 1000 + f
    tm.push(state_from_row(row, ("char_scorpion_a", "char_kitana_a")))
before = tm.mask()
tm.bot.oki_gate = OkiGate.for_macros(tb, macros)
try:
    got = bool((tm.mask() == before).all())
except Exception as e:      # noqa: BLE001
    got = f"{type(e).__name__}: {e}"
check("learner's masker with the gate set: runs, same mask as without (no tracker there)", got, True)


# ---------------------------------------------------------------- Env feeding
class Script:
    """Fight frames 500...: the bot in a takedown hash 500-509, him lying
    510-559, rising 560-565, standing after; from frame 700 on the clock
    starts again at 100 (a new round)."""

    def __init__(self):
        self.f = 499
        self.n = 0

    def frame(self):
        self.n += 1
        self.f = 100 + (self.n - 202) if self.n > 201 else 499 + self.n
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        f = self.f
        new_round = self.n > 201
        lying = (not new_round) and 510 <= f < 560
        rising = (not new_round) and 560 <= f < 566
        me = Fighter(name="char_scorpion_a", life=1.0, meter=0.0, stamina=100.0, x=0.0, y=0.0, z=0.0,
                     action=0x5200 if 500 <= f < 510 and not new_round else 0, flags=0, phase=0,
                     move_hash=TAKEDOWN_H if 500 <= f < 510 and not new_round else 0)
        op = Fighter(name="char_kitana_a", life=0.8, meter=0.0, stamina=100.0, x=0.0, y=200.0, z=0.0,
                     action=LIE if lying else (RISE if rising else 0), flags=0, phase=0, move_hash=0,
                     block_req=-1, can_block=True)
        return GameState(frame=f, ticks=f, timer=99, p1=me, p2=op)


class RecPad:
    kind = "test"

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        pass

    def release(self):
        pass

    def tap(self, *a, **k):
        pass


check("Env.oki off by default", Env.oki, None)
sc = Script()
env = Env(sc, RecPad())
env.oki = LieTracker()
env.sync()
while sc.f < 530:
    env.next_frame()
check("Env feeds the tracker: frame 530, lying since 510", (env.oki.down, env.oki.lain, env.oki.cause),
      (True, 21, TAKEDOWN_H))
while sc.f < 570:
    env.next_frame()
check("... up at 566: not down, one knockdown, 50 frames lain", (env.oki.down, env.oki.knockdowns, env.oki.lain),
      (False, 1, 50))
env.oki.lain = 7
env.sync()
check("sync() resets the tracker", (env.oki.knockdowns, env.oki.lain), (0, 0))
sc2 = Script()
env2 = Env(sc2, RecPad())
env2.oki = LieTracker()
env2.sync()
while sc2.n < 205:
    env2.next_frame()
check("a new round (the fight frame back from 700 to 100): reset, no knockdown carried over",
      (env2.oki.down, env2.oki.knockdowns, sc2.f < 200), (False, 0, True))

# ---------------------------------------------------------------- the real tables
real = OkiTables.load()
if real is None:
    print("(data/moves/oki_tables.json not built: tools/build_oki_tables.py)")
else:
    check("real tables: macros timed", len(real.active) >= 30, True)
    check("real tables: flame_aura and ex_hellfire hit him down (otg)", {"flame_aura", "ex_hellfire"} <= real.otg, True)
    left = real.rise_left("TakedownHit", 0)
    check("real tables: earliest rise after a takedown 45-55 frames", left is not None and 45 <= left <= 55, True)
    rg = OkiGate.for_macros(real, macros)
    check("real tables: d3 in the gate's list", "d3" in {mnames[i] for i, _ in rg.est}, True)

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
