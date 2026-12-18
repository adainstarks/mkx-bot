"""Checks for the 12-07 throws in the stuff gate (PolicyBot.gate_throws,
actions.throw_first_hits, train.py --no-throw-gate): no game needed.

    "C:/Program Files/Python312/python.exe" tools/test_throw_gate.py
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from types import SimpleNamespace  # noqa: E402

from mkx.actions import action_set, attack_first_hits, throw_first_hits  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


SC = "char_scorpion_a"
macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]
tt = throw_first_hits(SC, "Hellfire", macros)
check("throw times from the move table: throw and throw_f 11 (start-up 10 + 1)", tt == {"throw": 11, "throw_f": 11}, tt)
first = attack_first_hits(SC, "Hellfire", macros)
check("attack_first_hits still leaves the throws out (press guard, adaptation unchanged)",
      "throw" not in first and "throw_f" not in first)


class GateEnv:
    """Online (net delay 3): INT_LAG 4. He is in an attack's start-up, `his_in` frames from
    its first active frame (None: his move unknown), 100 away, his reach 200."""
    INT_LAG, DODGE_FROM, net_delay = 4, 15, 3

    def __init__(self, his_in, gap=100.0, block_req=2):
        self.his_in, self.gap, self.block_req = his_in, gap, block_req

    def seen(self):
        me = SimpleNamespace(y=0.0)
        opp = SimpleNamespace(y=self.gap, action=0x5201, phase=1, block_req=self.block_req)
        return me, opp

    def _incoming(self):
        return None if self.his_in is None else (self.his_in, self.gap, 200.0, None)


def throws_ok(bot, env):
    ok = bot.stuff_mask(env)
    return None if ok is None else (bool(ok[names.index("throw")]), bool(ok[names.index("throw_f")]))


bot = PolicyBot(macros, policy=None, first_hit=first)
check("before gate_throws: throws allowed into his start-up", throws_ok(bot, GateEnv(10)) == (True, True))
bot.gate_throws(tt)
check("his hit 10 frames away (limit 6 < 11): both throws ruled out", throws_ok(bot, GateEnv(10)) == (False, False))
check("his hit 15 away (limit 11 = 11): throws allowed (they grab first)", throws_ok(bot, GateEnv(15)) == (True, True))
check("his move unknown (only moves out within 10 - 3 = 7): throws ruled out", throws_ok(bot, GateEnv(None)) == (False, False))
check("his attack out of reach (100 > 200 + 20? no; 300 away): gate off", throws_ok(bot, GateEnv(10, gap=300.0)) is None)
check("his own throw (block_req 11-18): gate off", throws_ok(bot, GateEnv(10, block_req=12)) is None)
bot.gate_throws(tt)
check("gate_throws twice: no duplicate entries", sum(1 for i, _, _ in bot._gate if names[i] in ("throw", "throw_f")) == 2)
off = PolicyBot(macros, policy=None)
off.gate_throws(tt)
check("stuff gate off: gate_throws does nothing", off._gate == [] and off.stuff_mask(GateEnv(10)) is None)
import train  # noqa: E402
check("train.py --no-throw-gate: off by default", (train.parse_args([]).no_throw_gate,
      train.parse_args(["--no-throw-gate"]).no_throw_gate) == (False, True))
src = open("train.py", encoding="utf-8").read()
check("train.py adds the throws only with the gate on", "if gate_times and not args.no_throw_gate:" in src)
print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
