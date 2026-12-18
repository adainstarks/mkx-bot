"""12-16 effect overheads (train.py --effect-guard on; Env.EFFECT_GUARD): hits that come from an object his move leaves
behind (Stunt Double Johnny Cage's EX Rising Elbow shadow, Tremor's Rock Showers) land with no height label; the guard
stands from the move's first frame to its window's end (data/moves/effect_overheads.json).
python tools/test_1216_effect.py"""
import os as _os
import sys as _sys
from types import SimpleNamespace as _NS
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from mkx import movedata  # noqa: E402
from mkx.env import Env as _Env  # noqa: E402

FAILS = []
ELBOW_EX, ELBOW2_EX, ELBOW = 0x27CD3B53, 0x245CDD62, 0x6FC9C7E4
ROCKS, ROCKS_EX = 0x2FB30D80, 0x44DFF647


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


check("the hashes are the moves in the move data",
      (movedata.by_hash("char_johnnycage_a", ELBOW_EX) or {}).get("func") == "pFuncMimic1RisingElbowEX"
      and (movedata.by_hash("char_johnnycage_a", ELBOW2_EX) or {}).get("func") == "pFuncMimic2RisingElbowEX"
      and (movedata.by_hash("char_tremor_a", ROCKS) or {}).get("func") == "pFuncRockShower"
      and (movedata.by_hash("char_tremor_a", ROCKS_EX) or {}).get("func") == "pFuncRockShowerEX")
check("off by default", _Env.EFFECT_GUARD is False)
_Env._eff_tab = {}
t = _Env._effect_table(_NS(EFFECT_FILE=_Env.EFFECT_FILE), "char_johnnycage_a")
check("table: both EX shadow elbows at 58, not the plain one", t.get(ELBOW_EX) == 58 and t.get(ELBOW2_EX) == 58
      and ELBOW not in t)
t = _Env._effect_table(_NS(EFFECT_FILE=_Env.EFFECT_FILE), "char_tremor_a")
check("table: both rock showers at 78", t.get(ROCKS) == 78 and t.get(ROCKS_EX) == 78)
check("table: another fighter has none", _Env._effect_table(_NS(EFFECT_FILE=_Env.EFFECT_FILE), "char_scorpion_a") == {})


def stub(on=True, name="char_johnnycage_b"):
    me = _NS(y=0.0, z=0.0, action=0x0901)
    opp = _NS(y=150.0, z=0.0, name=name, move_hash=0, action=0x0000, block_req=-1)
    s = _NS(EFFECT_GUARD=on, EFFECT_FILE=_Env.EFFECT_FILE, _eff_seen_h=0, _eff_t0=0, _eff_until=0, effect_moves=0,
            effect_stands=0, _mono=100, seen=lambda: (me, opp))
    s._effect_table = lambda base: _Env._effect_table(s, base)
    s._track_effect = lambda: _Env._track_effect(s)
    s.effect_due = lambda: _Env.effect_due(s)
    return s, me, opp


s, me, opp = stub()
s._track_effect()
check("nothing out at first", not s.effect_due() and s.effect_moves == 0)
opp.move_hash = ELBOW_EX
s._track_effect()
check("his EX shadow elbow starts: due (costume b reads as a)", s.effect_due() and s.effect_moves == 1 and s._eff_t0 == 100)
for k in range(1, 40):
    s._mono = 100 + k
    s._track_effect()
check("the same move frame after frame keeps its first frame", s._eff_t0 == 100 and s.effect_moves == 1)
opp.move_hash = 0
s._mono = 150
s._track_effect()
check("his move ended: still due at 50 (the shadow is out)", s.effect_due())
s._mono = 158
check("due to frame 58", s.effect_due())
s._mono = 159
check("over at 59", not s.effect_due())
opp.move_hash = ELBOW
s._mono = 200
s._track_effect()
check("the plain shadow elbow is not an effect overhead", not s.effect_due() and s.effect_moves == 1)
s, me, opp = stub(name="char_tremor_a")
opp.move_hash = ROCKS_EX
s._track_effect()
s._mono = 178
check("Tremor's EX rock shower: due to 78", s.effect_due())
s._mono = 179
check("... over at 79", not s.effect_due())
s, me, opp = stub(on=False)
opp.move_hash = ELBOW_EX
check("off: never due", not _Env.effect_due(s))


def threat(due, low, opp_action=0x0000):
    me = _NS(y=0.0, z=0.0, action=0x0901)
    opp = _NS(y=150.0, z=0.0, name="char_johnnycage_a", move_hash=ELBOW_EX, action=opp_action, block_req=-1)
    s = _NS(effect_stands=0, LOW_AIR_CROUCH=False, jumpin_stand=False, JUMPIN_GAP=400, _proj_stand=False,
            seen=lambda: (me, opp), effect_due=lambda: due, _low_now=lambda o: low, projectile_out=lambda: False)
    return _Env.overhead_threat(s), s


r, s = threat(True, False)
check("overhead_threat: effect due -> stand", r is True and s.effect_stands == 1)
r, s = threat(True, True)
check("overhead_threat: effect due but his live label is low -> no stand from it", r is False and s.effect_stands == 0)
r, s = threat(False, False)
check("overhead_threat: nothing due, he is idle -> crouch as before", r is False and s.effect_stands == 0)


def coming(due):
    me = _NS(y=0.0, z=0.0)
    opp = _NS(y=600.0, z=0.0, action=0x0000)
    s = _NS(REFLEX_RANGE=360.0, projectile_guards=0, seen=lambda: (me, opp), free_move=lambda o: False,
            projectile_out=lambda: False, effect_due=lambda: due)
    return _Env.attack_coming(s)


check("attack_coming: effect due -> guard", coming(True) is True)
check("attack_coming: nothing due, he is far and idle -> no", coming(False) is False)
_Env._eff_tab = {}
t = _Env._effect_table(_NS(EFFECT_FILE=_Env.EFFECT_FILE), "char_goro_a")
check("table: Goro's standing 3 (into the 3,d+3 overhead) at 20, not the other hash", t.get(0xE09F5F24) == 20
      and 0xE09F5F23 not in t)
check("Goro's 3 is his high in the move data", (movedata.by_hash("char_goro_a", 0xE09F5F24) or {}).get("level") == "high")
check("table: Shinnok's Skeletal Smash out (unblockable: standing does not help)",
      _Env._effect_table(_NS(EFFECT_FILE=_Env.EFFECT_FILE), "char_shinnok_a") == {})
s, me, opp = stub(name="char_goro_a")
opp.move_hash = 0xE09F5F24
s._track_effect()
s._mono = 120
check("Goro's 3: due to 20 (the ender lands at 12-17)", s.effect_due())
s._mono = 121
check("... over at 21", not s.effect_due())
print("FAILS:", len(FAILS))
