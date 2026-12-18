"""12-16 rush guard (train.py --rush-guard on; Env.RUSH_GUARD): moves the bot's attacks lose to while they come
(Scorpion's teleports, ...; data/moves/rush_guard.json, built from outcomes on Hamilton): from the frame his move shows
to its "until" frame, the press guard blocks the bot's attack pick out, with no interrupt.
python tools/test_1216_rush.py"""
import json as _json
import os as _os
import sys as _sys
from types import SimpleNamespace as _NS
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from mkx import movedata  # noqa: E402
from mkx.env import Env as _Env  # noqa: E402

FAILS = []
TELE, TELE_EX = 0x7E3A6CDD, 0  # TELE is replaced below from the table


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


TAB = _json.load(open(_os.path.join("data", "moves", "rush_guard.json")))
sc = {v["func"]: int(h, 16) for h, v in TAB.get("char_scorpion_a", {}).items()}
TELE, TELE_EX = sc.get("pFuncTeleport", 0), sc.get("pFuncTeleportEX", 0)
check("table: Scorpion's Teleport and EX Teleport are in it", TELE and TELE_EX)
check("the hashes are those moves in the move data",
      (movedata.by_hash("char_scorpion_a", TELE) or {}).get("func") == "pFuncTeleport"
      and (movedata.by_hash("char_scorpion_a", TELE_EX) or {}).get("func") == "pFuncTeleportEX")
check("table: every entry has 'until' > 0 and the measured rule holds",
      all(v["until"] > 0 and v["hit"] >= 0.6 and v["hit"] >= 2 * v["won"] and v["held_blocked"] >= 0.6
          and v["pressed"] >= 30 and v["held"] >= 10
          for k, t in TAB.items() if k != "_meta" for v in t.values()))
check("table: Ermac's Teleport (the press beats it) is not in it",
      "pFuncTeleport" not in {v["func"] for v in TAB.get("char_ermac_a", {}).values()})
check("off by default", _Env.RUSH_GUARD is False)
_Env._rush_tab = {}
t = _Env._rush_table(_NS(RUSH_FILE=_Env.RUSH_FILE), "char_scorpion_a")
check("table reader: Teleport until 26, EX 46", t.get(TELE) == TAB["char_scorpion_a"]["%08x" % TELE]["until"] == 26
      and t.get(TELE_EX) == 46)
check("table reader: a fighter with none -> {}", _Env._rush_table(_NS(RUSH_FILE=_Env.RUSH_FILE), "char_raiden_a") == {})


def stub(on=True, name="char_scorpion_b", h=0, action=0x5200, phase=1, mono=100, start=95, live=None):
    me = _NS(y=0.0, z=0.0, action=0x0000, free=True, move_hash=0)
    opp = _NS(y=560.0, z=0.0, name=name, move_hash=h, action=action, phase=phase, block_req=-1)
    s = _NS(RUSH_GUARD=on, RUSH_FILE=_Env.RUSH_FILE, RUSH_SEEN=_Env.RUSH_SEEN, _mono=mono,
            _opp_move=(h if live is None else live, start), seen=lambda: (me, opp))
    s._rush_table = lambda base: _Env._rush_table(s, base)
    return s, me, opp


s, me, opp = stub(h=TELE)
check("his Teleport 5 frames out, 560 away: due (costume b reads as a)", _Env.rush_due(s))
s, me, opp = stub(h=TELE, mono=95)
check("... not on its first frame (RUSH_SEEN 1)", not _Env.rush_due(s))
s, me, opp = stub(h=TELE, mono=95 + 26)
check("... due at its until frame (26)", _Env.rush_due(s))
s, me, opp = stub(h=TELE, mono=95 + 27)
check("... over after it", not _Env.rush_due(s))
s, me, opp = stub(h=TELE, phase=3)
check("... not in its recovery (the punish stays)", not _Env.rush_due(s))
s, me, opp = stub(h=TELE, action=0x0000)
check("... not when he is in no attack", not _Env.rush_due(s))
s, me, opp = stub(h=TELE, live=0x12345678)
check("... not while the seen move is behind the live one (hidden frames)", not _Env.rush_due(s))
s, me, opp = stub(h=0x12345678)
check("a move not in the table: no", not _Env.rush_due(s))
s, me, opp = stub(h=TELE, on=False)
check("off: never", not _Env.rush_due(s))


def press(due, inc_his_in=20, need=8, free=True):
    me = _NS(y=0.0, z=0.0, free=free, move_hash=0)
    opp = _NS(y=560.0, z=0.0, name="char_scorpion_a", move_hash=TELE, action=0x5200, phase=1, block_req=1)
    rc = _NS(move=TELE, started=95)
    s = _NS(RUSH_GUARD=True, _armor_now=False, _opp_move=(TELE, 95), _rush_seen=None, rush_guards=0, INT_LAG=1,
            THROW_HOLD=False, ARMOR_GUARD=False, seen=lambda: (me, opp), rush_due=lambda: due,
            _incoming=lambda: (inc_his_in, 560.0, 100.0, rc), _late_skip_seen=None, late_skips=0)
    return _Env._press_guard_due(s, need), s


r, s = press(True)
check("press guard: rush due -> block the pick out, no interrupt, counted once", r is True and s._armor_now is True
      and s.rush_guards == 1)
s.__dict__["_armor_now"] = False
r2 = _Env._press_guard_due(s, 8)
check("... the same move asked again: still blocks, not counted twice", r2 is True and s.rush_guards == 1)
r, s = press(False)
check("press guard: no rush due, his hit later than ours -> the press goes (as before)", r is False and s.rush_guards == 0)
r, s = press(False, inc_his_in=5)
check("press guard: no rush due, his hit first -> guard (as before)", r is True and s._armor_now is False)
r, s = press(True, free=False)
check("press guard: the bot not free -> nothing (as before)", r is False and s.rush_guards == 0)
print("FAILS:", len(FAILS))
