"""12-16 air lows (train.py --air-low on; Env.AIR_LOW): Jacqui's Air Ground Smash (and EX) is a low thrown from the air
whose label reads none to the contact and which the move table has no height for, so the air rule stood the guard
until she landed. With the table (data/moves/air_lows.json) LOW_AIR_CROUCH crouches from her move's first frame.
python tools/test_1216_airlow.py"""
import json as _json
import os as _os
import subprocess as _sp
import sys as _sys
from types import SimpleNamespace as _NS
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from mkx import movedata  # noqa: E402
from mkx.env import Env as _Env  # noqa: E402

FAILS = []
AGP, AGP_EX = 0x874B2168, 0x438CB01F
HOVER = 0x19F75935       # 12-16 Ermac's Hover: the landing hits low


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


check("the hashes are her Air Ground Smash in the move data",
      (movedata.by_hash("char_jaxjr_a", AGP) or {}).get("func") == "pFuncAirGroundPound"
      and (movedata.by_hash("char_jaxjr_a", AGP_EX) or {}).get("func") == "pFuncAirGroundPoundEX")
check("the move table still has no height for them (else the table entry is not needed)",
      (movedata.by_hash("char_jaxjr_a", AGP) or {}).get("level") is None
      and (movedata.by_hash("char_jaxjr_a", AGP_EX) or {}).get("level") is None)
check("off by default", _Env.AIR_LOW is False)
_Env._air_low_tab = {}
tab = _Env._air_low_set(_NS(AIR_LOW_FILE=_Env.AIR_LOW_FILE), "char_jaxjr_a")
check("table: both of her moves", tab == {AGP, AGP_EX})
check("table: another fighter has none", _Env._air_low_set(_NS(AIR_LOW_FILE=_Env.AIR_LOW_FILE), "char_jax_a") == set())
check("table file parses, _meta is not a fighter",
      set(_json.load(open("data/moves/air_lows.json"))) == {"_meta", "char_jaxjr_a", "char_ermac_a"})
check("Ermac's Hover is in the move data with no height", (movedata.by_hash("char_ermac_a", HOVER) or {}).get("func") == "pFuncHover"
      and (movedata.by_hash("char_ermac_a", HOVER) or {}).get("level") != "low")
check("table: Ermac has his Hover only", _Env._air_low_set(_NS(AIR_LOW_FILE=_Env.AIR_LOW_FILE), "char_ermac_a") == {HOVER})


def stub(on=True, low_air=True, name="char_jaxjr_b", h=AGP, z=200.0, req=19, gap=120.0):
    me = _NS(y=0.0, z=0.0, action=0x0A01)
    opp = _NS(y=gap, z=z, name=name, move_hash=h, action=0x5200, block_req=req)
    s = _NS(AIR_LOW=on, AIR_LOW_FILE=_Env.AIR_LOW_FILE, air_low_calls=0, LOW_AIR_CROUCH=low_air, jumpin_stand=True,
            JUMPIN_GAP=_Env.JUMPIN_GAP, read_block_height=True, _table_levels={}, _overheads={}, effect_stands=0,
            _proj_stand=False, seen=lambda: (me, opp))
    s._air_low_set = lambda base: _Env._air_low_set(s, base)
    s._low_now = lambda o: _Env._low_now(s, o)
    s.effect_due = lambda: False
    s.projectile_out = lambda: False
    s._late_overhead = lambda o: False
    s._string_stance = lambda m, o: None
    s._table_overhead = lambda o: False
    return s, me, opp


def threat(**kw):
    s, me, opp = stub(**kw)
    return _Env.overhead_threat(s), s


st, s = threat(on=False)
check("rule off: she is in the air near: the guard stands (as before)", st is True and s.air_low_calls == 0)
st, s = threat(on=False, gap=500.0)
check("rule off, far: stands too (the air rule)", st is True)
st, s = threat()
check("rule on: her Air Ground Smash in the air: crouch (costume b reads as a)", st is False and s.air_low_calls >= 1)
st, s = threat(h=AGP_EX)
check("rule on: the EX too", st is False)
st, s = threat(gap=500.0)
check("rule on, far: crouch", st is False)
st, s = threat(h=0x12345678)
check("rule on: another air move of hers: stand", st is True and s.air_low_calls == 0)
st, s = threat(req=3)
check("rule on: her live label says overhead: stand (the label wins)", st is True)
st, s = threat(low_air=False)
check("rule on but --low-air-crouch off: stand (the rule works through it)", st is True)
st, s = threat(name="char_jax_a")
check("rule on: Jax with the same hash is not in the table: stand", st is True)
st, s = threat(z=0.0)
check("rule on: landed (z 0): crouch as before", st is False)
st, s = threat(name="char_ermac_b", h=HOVER, z=310.0, gap=90.0)
check("rule on: Ermac's Hover high above, near: crouch", st is False and s.air_low_calls >= 1)
st, s = threat(on=False, name="char_ermac_a", h=HOVER, z=150.0, gap=90.0)
check("rule off: Ermac's Hover: the guard stands (as before; hit 86 of 129 landings)", st is True)
st, s = threat(name="char_ermac_a", h=HOVER, z=150.0, gap=90.0, req=3)
check("rule on: Ermac's Hover with a live overhead label: stand (the label wins)", st is True)
st, s = threat(on=False, z=0.0)
check("rule off: landed: crouch as before", st is False)

out = _sp.run([_sys.executable, "train.py", "--help"], capture_output=True, text=True, cwd=_ROOT).stdout
check("train.py has --air-low", "--air-low" in out)

print("FAILS", len(FAILS))
_sys.exit(1 if FAILS else 0)
