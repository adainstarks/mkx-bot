"""12-16 armor guard (train.py --armor-guard on; Env.ARMOR_GUARD, data/moves/armored_ex.json). Run with the torch
venv: python tools/test_1216_armor.py"""
import os as _os
import sys as _sys
from types import SimpleNamespace as _NS
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from mkx import movedata  # noqa: E402
from mkx.env import Env as _Env  # noqa: E402
import train  # noqa: E402

FAILS = []
ELBOW_EX = 0xce67dadf        # Johnny Cage's pFuncRisingElbowEX (12-16 online: label overhead +22, contact +45)


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


def stub(h=ELBOW_EX, his_in=14, need=8, on=True, armored=("char_johnnycage_a|pFuncRisingElbowEX",), block_req=3):
    me = _NS(free=True, move_hash=0)
    opp = _NS(name="char_johnnycage_a", move_hash=h, block_req=block_req)
    rc = _NS(move=h, started=100)
    s = _NS(ARMOR_GUARD=on, RUSH_GUARD=False, ARMOR_FILE="none.json", THROW_HOLD=False, INT_LAG=2, armor_guards=0, _armor_seen=None,
            _armor_now=False, late_skips=0, _late_skip_seen=None, seen=lambda: (me, opp),
            _incoming=lambda: (his_in, 120.0, 150.0, rc), interrupters=[], dodgers=[])
    _Env._armored_set = set(armored)
    s._armored = lambda o: _Env._armored(s, o)
    return s, need


check("armor guard off by default", _Env.ARMOR_GUARD is False)
check("Johnny Cage's 0xce67dadf is pFuncRisingElbowEX in the move data",
      (movedata.by_hash("char_johnnycage_a", ELBOW_EX) or {}).get("func") == "pFuncRisingElbowEX")
s, need = stub(his_in=14, need=8)
check("off: our hit first (8 + 2 < 14) -> press as before", _Env._press_guard_due(stub(on=False)[0], need) is False)
check("on: his armored EX -> guard even though our hit is first", _Env._press_guard_due(s, need) is True
      and s._armor_now is True and s.armor_guards == 1)
_Env._press_guard_due(s, need)
check("on: counted once per move", s.armor_guards == 1)
check("on: _interrupt is skipped right after (block, no interrupter)", _Env._interrupt(s, None, {}, []) is False
      and s._armor_now is False)
s2, need = stub(h=0x12345678, his_in=14, need=8)
check("on: a move not in the armored set -> the timing rule (press)", _Env._press_guard_due(s2, need) is False)
s3, need = stub(his_in=5, need=8)
check("on: his hit first anyway -> guard", _Env._press_guard_due(s3, need) is True)
s4, need = stub(armored=())
check("on: an empty armored set -> the timing rule", _Env._press_guard_due(s4, need) is False)
_Env._armored_set = None
p = _os.path.join(_ROOT, "data", "moves", "armored_ex.json")
_tab = __import__("json").load(open(p)) if _os.path.exists(p) else {}
check("data/moves/armored_ex.json: 'char|pFunc...EX' keys, Shadow Dropkick in",
      all(k == "_meta" or (k.startswith("char_") and "|pFunc" in k and k.endswith("EX")) for k in _tab)
      and "char_johnnycage_a|pFuncRisingElbowEX" in _tab)
s5, need = stub(armored=("char_johnnycage_a|pFuncRisingElbowEX",))
s5_opp = s5.seen()[1]
s5_opp.name = "char_johnnycage_b"
check("another costume of the same fighter (char_johnnycage_b) counts as Johnny Cage", _Env._press_guard_due(s5, need) is True)
s6, need = stub(armored=("char_raiden_a|pFuncRisingElbowEX",))
check("the same function name for another fighter does not", _Env._press_guard_due(s6, need) is False)
print("FAILS:", len(FAILS))
_sys.exit(1 if FAILS else 0)
