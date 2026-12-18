"""Checks for the zoner range limits (12-06, mkx/zoner_range.py, PolicyBot.
zoner_range_mask, train.py --zoner-range), no game needed: the file's Kitana
limits name real moves; from each limit on the move is out and everything else
untouched; the reach rule still applies; the network's next choice is taken
and counted; random picks respect it; empty and unknown names; the slots
switch; train.py's flag.

    python tools/test_zoner_range.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import zoner_range  # noqa: E402
from mkx.actions import action_set, move_reach  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


macros = action_set("char_scorpion_a", "Hellfire")
names = [m.name for m in macros]
KT = zoner_range.limits_for("char_kitana_a")
check("Kitana limits as measured", KT,
      {"b+3,2,f+2": 300.0, "b+3,2": 275.0, "b+1,2,1": 250.0, "b+1,2": 250.0, "b+1,2~aura": 250.0,
       "R_aura_b12": 250.0, "R_123": 250.0, "R_aura_21_open": 250.0})
check("every listed move is in the Hellfire move list", [n for n in KT if n not in names], [])
check("no limits for Goro", zoner_range.limits_for("char_goro_a"), {})
check("no limits for no name", zoner_range.limits_for(""), {})
import json  # noqa: E402
slots = set(json.loads(zoner_range.FILE.read_text())["slots"])
check("slots switch follows the file (-1 never)",
      [zoner_range.slot_on(s) for s in range(-1, 5)], [False] + [s in slots for s in range(0, 5)])

me = SimpleNamespace(action=0, y=0.0, stamina=100.0, meter=0.0, life=1.0, phase=0, block_req=0,
                     name="char_scorpion_a", move_hash=0, z=0.0)
opp = SimpleNamespace(action=0, y=0.0, life=1.0, phase=0, block_req=0, name="char_kitana_a",
                      move_hash=0, z=0.0)
env = SimpleNamespace(seen=lambda: (me, opp), obs=lambda: np.zeros(4), aura_left=lambda lead=0: 0,
                      net_delay=0, free=lambda: True, opponent_in_hitstun=lambda: False)
bot = PolicyBot(macros, policy=None)
bot.set_zoner_range(KT)
I = {n: names.index(n) for n in KT}


def out_at(gap):
    opp.y = float(gap)
    ok = bot.zoner_range_mask(me, opp)
    return None if ok is None else sorted(names[i] for i in np.flatnonzero(~ok))


B12 = sorted(["b+1,2,1", "b+1,2", "b+1,2~aura", "R_aura_b12", "R_123", "R_aura_21_open"])
check("gap 249: nothing out", out_at(249), None)
check("gap 250: the b+1,2 / 1 / 2,1 openers out", out_at(250), B12)
check("gap 274: still only those", out_at(274), B12)
check("gap 275: b+3,2 too", out_at(275), sorted(B12 + ["b+3,2"]))
check("gap 299: b+3,2,f+2 still allowed", out_at(299), sorted(B12 + ["b+3,2"]))
check("gap 300: all eight out", out_at(300), sorted(KT))
opp.y = -320.0                               # the other side
ok = bot.zoner_range_mask(me, opp)
check("other side, gap 320: all eight out, nothing else", int((~ok).sum()), 8)

rbot = PolicyBot(macros, policy=None, reach=move_reach("char_scorpion_a", "Hellfire", macros))
for gap, want in ((240, True), (260, True)):
    opp.y = float(gap)
    check(f"reach rule alone, gap {gap}: b+1,2 allowed", bool(rbot.allowed(env)[I["b+1,2"]]), want)
rbot.set_zoner_range(KT)
for gap, want in ((240, True), (260, False)):
    opp.y = float(gap)
    check(f"reach rule + limits, gap {gap}: b+1,2 allowed", bool(rbot.allowed(env)[I["b+1,2"]]), want)
opp.y = 290.0
check("gap 290: d2 out by the reach rule, not counted as a limit", bool(rbot.allowed(env)[names.index("d2")]),
      False)
check("gap 290: b+3,2,f+2 allowed (reach 450, limit 300)", bool(rbot.allowed(env)[I["b+3,2,f+2"]]), True)


class Policy:
    def q(self, obs):
        q = np.zeros(len(macros))
        q[I["b+3,2,f+2"]], q[names.index("crouch")] = 3.0, 1.0
        return q


pb = PolicyBot(macros, policy=Policy())
pb.set_zoner_range(KT)
opp.y = 320.0
check("gap 320, network wants b+3,2,f+2: crouch instead", names[pb.act(env)], "crouch")
check("... counted once", (pb.masked_zoner, pb.masked_top), (1, 1))
opp.y = 280.0
check("gap 280: b+3,2,f+2", names[pb.act(env)], "b+3,2,f+2")
check("... not counted", (pb.masked_zoner, pb.masked_top), (1, 1))
XR = names.index("xray")


class Policy2:                               # X-ray first (blocked by its own rule), then the string
    def q(self, obs):
        q = np.zeros(len(macros))
        q[XR], q[I["b+3,2,f+2"]], q[names.index("crouch")] = 5.0, 3.0, 1.0
        return q


p2 = PolicyBot(macros, policy=Policy2())
p2.set_zoner_range(KT)
opp.y = 320.0
check("X-ray first (no meter), then b+3,2,f+2, gap 320: crouch", names[p2.act(env)], "crouch")
check("... counted as a pick the limits changed", (p2.masked_zoner, p2.masked_xray, p2.masked_top), (1, 1, 1))
opp.y = 280.0
check("... gap 280: b+3,2,f+2, not counted", (names[p2.act(env)], p2.masked_zoner), ("b+3,2,f+2", 1))
pb.epsilon, pb.rng = 1.0, np.random.default_rng(0)
opp.y = 320.0
picks = {names[pb.act(env)] for _ in range(4000)}
check("random picks at 320 never take a limited move", sorted(picks & set(KT)), [])
pb.set_zoner_range({})
check("no limits: nothing out at 400", (setattr(opp, "y", 400.0), pb.zoner_range_mask(me, opp))[1], None)
pb.set_zoner_range({"no_such_move": 100, "b+1,2": 250})
check("unknown names skipped", [(names[i], g) for i, g in pb.zoner_range], [("b+1,2", 250.0)])

import train  # noqa: E402
check("train.py --zoner-range: auto by default, on, off",
      (train.parse_args([]).zoner_range, train.parse_args(["--zoner-range", "on"]).zoner_range,
       train.parse_args(["--zoner-range", "off"]).zoner_range), ("auto", "on", "off"))

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
