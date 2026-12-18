"""12-16 string guard (train.py --string-guard on; Env.STRING_GUARD, data/moves/string_guard.json) and the guard-only
torture test (train.py --guard-test on; PolicyBot.GUARD_TEST). Run with the torch venv: python tools/test_1216_sg.py"""
import os as _os
import sys as _sys
import types as _types
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
import numpy as np  # noqa: E402
import mkx.actions as _A  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env as _Env  # noqa: E402
import train  # noqa: E402

FAILS = []
A_STAND, A_CROUCH, A_NONE, B_OH = 0x11111111, 0x22222222, 0x33333333, 0x44444444


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


def stub(h=A_STAND, me_action=0x4B00, phase=3, on=True, block_req=1, late=frozenset()):
    me = _types.SimpleNamespace(y=0.0, z=0.0, action=me_action)
    opp = _types.SimpleNamespace(y=120.0, z=0.0, action=0x5200, block_req=block_req, move_hash=h,
                                 name="char_kitana_b", move_id=0, phase=phase)
    s = _types.SimpleNamespace(STRING_GUARD=on, STRING_GUARD_FILE="none.json", SG_MIN_N=_Env.SG_MIN_N,
                               SG_SHARE=_Env.SG_SHARE, SG_LOW_RATIO=_Env.SG_LOW_RATIO, string_stands=0,
                               string_crouches=0, LATE_OVERHEAD=bool(late), LOW_AIR_CROUCH=False, jumpin_stand=False,
                               JUMPIN_GAP=330.0, read_block_height=True, _proj_stand=False, _overheads={},
                               seen=lambda: (me, opp), projectile_out=lambda: False, _low_now=lambda o: False, effect_due=lambda: False,
                               _table_overhead=lambda o: False, _opp_trait_now=lambda n: "trait_kitana2")
    s._sg_load = lambda b, t: _Env._sg_load(s, b, t)
    s._sg_decide = lambda v: _Env._sg_decide(s, v)
    s._string_stance = lambda m, o: _Env._string_stance(s, m, o)
    s._late_overhead = lambda o: (o.move_hash in late)
    return s


def node(n, conts):
    return {"key": "x", "n": n, "cont": {f"{i:08x}": c for i, c in enumerate(conts)}}


# decisions from counts: [n, label, median lead, n_fast, name]
e = stub()
check("stand: fast overheads 4 of 10, no fast low", _Env._sg_decide(e, [node(10, [[4, "overhead", 5.0, 4, "b"]])]) is True)
check("crouch: fast lows 5 of 10, no fast overhead", _Env._sg_decide(e, [node(10, [[5, "low", 4.0, 5, "b"]])]) is False)
check("no say: slow overheads only (the late table and the labels have time)",
      _Env._sg_decide(e, [node(10, [[9, "overhead", 15.0, 0, "b"]])]) is None)
check("no say: fast overheads and fast lows both common",
      _Env._sg_decide(e, [node(20, [[6, "overhead", 5.0, 6, "b"], [6, "low", 5.0, 6, "c"]])]) is None)
check("no say: too few blocked moves", _Env._sg_decide(e, [node(5, [[5, "overhead", 5.0, 5, "b"]])]) is None)

_Env._sg_tab.clear()
_Env._sg_tab[("char_kitana_a", "trait_kitana2")] = {A_STAND: True, A_CROUCH: False}
_Env._sg_tab[("char_kitana_a", "*")] = {}
check("on: blockstun, his move in recovery, a stand node -> stand", _Env.overhead_threat(stub()) is True)
check("on: a crouch node -> crouch", _Env.overhead_threat(stub(h=A_CROUCH)) is False)
check("on: a move with no node -> the label (mid: crouch)", _Env.overhead_threat(stub(h=A_NONE)) is False)
check("on: his move still active (phase 2) -> its own label decides",
      _Env.overhead_threat(stub(phase=2, block_req=1)) is False and _Env.overhead_threat(stub(h=A_CROUCH, phase=2, block_req=3)) is True)
check("on: the bot not in blockstun -> no say", _Env._string_stance(stub(me_action=0x0000), *stub(me_action=0x0000).seen()) is None)
check("off: no say", _Env._string_stance(stub(on=False), *stub(on=False).seen()) is None)
check("a known overhead move (late table) stands even on a crouch node",
      _Env.overhead_threat(stub(h=A_CROUCH, late=frozenset({A_CROUCH}))) is True)
s = stub()
_Env.overhead_threat(s)
check("counts the stands", s.string_stands == 1)

# the built table loads and is small (most string hits show 10+ frames before they land)
import json as _json  # noqa: E402
p = _os.path.join(_ROOT, "data", "moves", "string_guard.json")
if _os.path.exists(p):
    t = _json.load(open(p))
    check("table: built from online and copy runs", t["_meta"]["runs"]["online"] > 100 and t["_meta"]["transitions"] > 10000)
    _Env._sg_tab.clear()
    real = stub()
    real.STRING_GUARD_FILE = "string_guard.json"
    real._sg_load = lambda b, tr: _Env._sg_load(real, b, tr)
    check("table: loads per character and trait", isinstance(real._sg_load("char_kitana_a", "trait_kitana2"), dict))
else:
    check("data/moves/string_guard.json exists", False)

# --guard-test: every pick is guard
macros = _A.action_set("char_scorpion_a", "Hellfire")
b = PolicyBot(macros, policy=None, epsilon=0.0)
for nm in dir(b):
    if nm.endswith("_mask") and callable(getattr(b, nm)):
        setattr(b, nm, lambda *a, **k: None)
b.xray_ok = lambda *a, **k: True
env = _types.SimpleNamespace(seen=lambda: (_types.SimpleNamespace(y=0.0, z=0.0, action=0),
                                           _types.SimpleNamespace(y=200.0, z=0.0, action=0)))
check("guard test off: no mask (everything allowed)", b.allowed(env) is None)
b.GUARD_TEST = True
ok = b.allowed(env)
gi = [m.name for m in macros].index("guard")
check("guard test on: only guard allowed", ok is not None and ok.sum() == 1 and bool(ok[gi]))
check("PolicyBot.GUARD_TEST off by default", PolicyBot.GUARD_TEST is False)
a = train.build_parser().parse_args([]) if hasattr(train, "build_parser") else None
print("FAILS:", len(FAILS))
_sys.exit(1 if FAILS else 0)
