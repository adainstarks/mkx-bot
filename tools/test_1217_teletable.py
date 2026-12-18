"""Checks for the 12-17 teleport table with fake game states (no game needed):

    python tools/test_1217_teletable.py

PolicyBot.TELE_TABLE (train.py --tele-table): no ex_teleport / teleport / R_tele while he is in a move of
data/moves/tele_table.json 250 or more away. Closer, other moves, him not attacking and the rule off: nothing changes.
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import json  # noqa: E402

import numpy as np  # noqa: E402

from mkx import movedata  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC = "char_scorpion_a"
macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]
TELES = [names.index(n) for n in ("ex_teleport", "teleport", "R_tele")]
TABLE = json.load(open("data/moves/tele_table.json"))["moves"]


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(name, y, action=0x0000, phase=0, move_hash=0):
    return Fighter(name=name, life=1.0, meter=1.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=phase, move_hash=move_hash)


class Script:
    def __init__(self, opp, n=50):
        self.opp = opp
        self.f, self.end = 499, 500 + n

    def frame(self):
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(SC, 0.0), p2=self.opp)


class RecPad:
    kind = "test"

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        pass

    def release(self):
        pass

    def tap(self, *a, **k):
        pass


class Prefers:
    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[names.index("guard")] = 1.0
        return q


def new_env(opp):
    env = Env(Script(opp), RecPad())
    env.sync()
    env.next_frame()
    return env


def hash_of(opp, func):
    for h, e in movedata._hashes(opp).items():
        if isinstance(e, dict) and e.get("func") == func and isinstance(h, int):
            return h
    return None


check("off by default", PolicyBot.TELE_TABLE is False)
check("the table has moves, each with opp and func", len(TABLE) >= 10 and all("opp" in m and "func" in m for m in TABLE),
      len(TABLE))
check("tele_table() reads them all", len(PolicyBot.tele_table()) == len({(m["opp"], m["func"]) for m in TABLE}))
picked = [m for m in TABLE if hash_of(m["opp"], m["func"]) is not None][:4]
check("hashes found for at least 3 of the table's moves", len(picked) >= 3, [(m["opp"], m["func"]) for m in picked])
for m in picked:
    h = hash_of(m["opp"], m["func"])
    for y, want_masked in ((300.0, True), (250.0, True), (249.0, False)):
        bot = PolicyBot(macros, policy=None, epsilon=0.0)
        bot.TELE_TABLE = True
        ok = bot.allowed(new_env(fighter(m["opp"], y, 0x5200, 2, h)))
        masked = ok is not None and not any(ok[i] for i in TELES)
        check(f"rule on, {m['opp']} {m['func']} {y:.0f} away: teleports {'held' if want_masked else 'allowed'}",
              masked == want_masked and (bot.tele_table_applied == 1) == want_masked)
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    ok = bot.allowed(new_env(fighter(m["opp"], 300.0, 0x5200, 2, h)))
    check(f"rule off, {m['opp']} {m['func']} 300 away: teleports allowed (nothing else holds them here)",
          ok is None or all(ok[i] for i in TELES))
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    bot.TELE_TABLE = True
    bot.allowed(new_env(fighter(m["opp"], 300.0, 0x0000, 0, h)))
    check(f"rule on, {m['opp']} standing (not in the move): does not apply", bot._tt_ok is None)
bot = PolicyBot(macros, policy=None, epsilon=0.0)
bot.TELE_TABLE = True
bot.allowed(new_env(fighter("char_jaxjr_a", 400.0, 0x5200, 1, 0x29223B15)))
check("rule on, Jacqui's low rocket 400 away (not in the table): does not apply", bot._tt_ok is None)
m = picked[0]
bot = PolicyBot(macros, policy=Prefers("teleport"), epsilon=0.0)
bot.TELE_TABLE = True
got = names[bot.act(new_env(fighter(m["opp"], 300.0, 0x5200, 2, hash_of(m["opp"], m["func"]))))]
check("act(): the network wants teleport into a table move -> guard, counted", got == "guard"
      and bot.masked_tele_table == 1, (got, bot.masked_tele_table))
print("FAILS:", len(FAILS))
