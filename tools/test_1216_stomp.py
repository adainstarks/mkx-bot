"""12-16 Bo' Rai Cho's Sumo Stomp answer (train.py --stomp-stuff on; Env.STOMP_STUFF): takedown under 300, spear to
450, jump past it, instead of the teleport escape. python tools/test_1216_stomp.py"""
import os as _os
import sys as _sys
from types import SimpleNamespace as _NS
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from mkx import movedata  # noqa: E402
from mkx.env import Env as _Env  # noqa: E402

FAILS = []
STOMP, STOMP_EX = 0xD89437C0, 0x2BDC0087


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


check("the hashes are the stomps in the move data",
      (movedata.by_hash("char_boraichodlc_a", STOMP) or {}).get("func") == "pFuncSumoStomp"
      and (movedata.by_hash("char_boraichodlc_a", STOMP_EX) or {}).get("func") == "pFuncSumoStompEX")
check("off by default", _Env.STOMP_STUFF is False)
MAC = {n: _NS(name=n) for n in ("takedown", "spear", "jump")}
TELE = _NS(name="teleport")


def stub(gap, h=STOMP, name="char_boraichodlc_b", on=True, due="flag", macros=MAC):
    me = _NS(y=100.0, z=0.0)
    opp = _NS(y=100.0 + gap, name=name, move_hash=h)
    played = []
    s = _NS(STOMP_STUFF=on, STOMP_MOVES=_Env.STOMP_MOVES, STOMP_ROUTE=_Env.STOMP_ROUTE, stomp_macros=macros,
            stomp_stuffs=0, escapes=0, escapes_meter=0, escapes_dash=0, unblockable_escape=TELE, ub_escape_meter=None,
            ub_escape_dash=None, UB_ESCAPE_METER=frozenset(), EX_BAR=1.0, _escaped=0, _opp_seen_move=(h, 5),
            seen=lambda: (me, opp), _ub_due=lambda: due, _grab_coming=lambda: False,   # 12-18 GRAB_JUMP's check
            _steps=lambda m, frame, acc, old, src="": played.append((m.name, src)))
    s._stomp_route = lambda: _Env._stomp_route(s)
    return s, played


for gap, want in ((120, "takedown"), (299, "takedown"), (300, "spear"), (449, "spear"), (450, "jump"), (700, "jump")):
    s, played = stub(gap)
    ok = _Env._escape(s, 0, {}, []) and played == [(want, "ub_escape")] and s.stomp_stuffs == 1 and s.escapes == 1
    check(f"stomp {gap} away -> {want}", ok)
s, played = stub(200, h=STOMP_EX, name="char_boraichodlc_a")
check("EX stomp too (and the a costume)", _Env._escape(s, 0, {}, []) and played == [("takedown", "ub_escape")])
s, played = stub(200, on=False)
check("off: the teleport as before", _Env._escape(s, 0, {}, []) and played == [("teleport", "ub_escape")] and s.stomp_stuffs == 0)
s, played = stub(200, h=0x12345678)
check("another unblockable of his: the teleport", _Env._escape(s, 0, {}, []) and played == [("teleport", "ub_escape")])
s, played = stub(200, name="char_goro_a")
check("another fighter: the teleport", _Env._escape(s, 0, {}, []) and played == [("teleport", "ub_escape")])
s, played = stub(200, macros={})
check("no macros given: the teleport", _Env._escape(s, 0, {}, []) and played == [("teleport", "ub_escape")])
s, played = stub(200, due="timed")
check("a timed escape (Goro's EARLY_UB) is left alone", _Env._escape(s, 0, {}, []) and played == [("teleport", "ub_escape")])
s, played = stub(200, due=None)
check("nothing due: nothing played", not _Env._escape(s, 0, {}, []) and played == [])
print("FAILS:", len(FAILS))
_sys.exit(1 if FAILS else 0)
