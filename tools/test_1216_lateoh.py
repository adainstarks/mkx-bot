"""12-16 late overheads (train.py --late-overhead on; mkx/env.py Env.LATE_OVERHEAD, data/moves/late_overheads.json).
Run with the torch venv: python tools/test_1216_lateoh.py"""
import os as _os
import sys as _sys
import types as _types
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from mkx.env import Env as _Env  # noqa: E402
import train  # noqa: E402

FAILS = []
F2 = 0x8c89fd2f            # Ninjutsu Scorpion's f+2 (SC_ATTACK2TOWARDS_TRAIT1)


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


def stub(move_hash=F2, block_req=1, action=0x5200, z=0.0, name="char_scorpion_b", on=True):
    me = _types.SimpleNamespace(y=0.0, z=0.0)
    opp = _types.SimpleNamespace(y=150.0, z=z, action=action, block_req=block_req, move_hash=move_hash, name=name,
                                 move_id=0)
    s = _types.SimpleNamespace(LATE_OVERHEAD=on, LATE_OVERHEAD_FILE=_Env.LATE_OVERHEAD_FILE, LOW_AIR_CROUCH=False,
                               jumpin_stand=False, JUMPIN_GAP=330.0, read_block_height=True, _proj_stand=False,
                               _overheads={}, seen=lambda: (me, opp), projectile_out=lambda: False,
                               _low_now=lambda o: False, _table_overhead=lambda o: False,
                               effect_due=lambda: False)
    s._late_overhead = lambda o: _Env._late_overhead(s, o)
    s._string_stance = lambda m, o: None          # 12-16 string guard: its own test (test_1216_sg.py)
    return s


_Env._late_oh.clear()
_Env._late_oh["char_scorpion_a"] = {F2}
check("on: his f+2 labelled mid stands from its first frame (costume b counts as a)",
      _Env.overhead_threat(stub()) is True)
check("off: his f+2 labelled mid keeps the crouch, as before", _Env.overhead_threat(stub(on=False)) is False)
check("on: a move not in the table follows the game's label (mid: crouch)",
      _Env.overhead_threat(stub(move_hash=0x12345678)) is False)
check("on: a move not in the table labelled overhead still stands",
      _Env.overhead_threat(stub(move_hash=0x12345678, block_req=3)) is True)
check("on: not attacking (his move over) does not stand", _Env.overhead_threat(stub(action=0x0000)) is False)
check("on: another character's table is separate",
      _Env.overhead_threat(stub(name="char_raiden_a")) is False)

# the built table: real file, loaded once per character
_Env._late_oh.clear()
p = _os.path.join(_ROOT, "data", "moves", _Env.LATE_OVERHEAD_FILE)
if _os.path.exists(p):
    import json as _json
    t = _json.load(open(p))
    check("the table has Ninjutsu Scorpion's f+2 and no move ever labelled low",
          "0x8c89fd2f" in t.get("char_scorpion_a", {})
          and all(v.get("n_overhead", 0) >= 2 for ch, g in t.items() if ch != "_meta" for v in g.values()))
    check("the file loads: f+2 stands with the real table", _Env.overhead_threat(stub()) is True)
    low_keys = {"SC_ATTACK4AWAY_TRAIT1", "SC_ATTACKDOWN3", "SC_ATTACK3DOWN"}
    check("no Scorpion low in the table", not (low_keys & {v.get("key") for v in t.get("char_scorpion_a", {}).values()}))
else:
    check("data/moves/late_overheads.json exists", False)

a = train.parse_args(["--pid", "1", "--late-overhead", "on"])
d = train.parse_args(["--pid", "1"])
check("train.py --late-overhead on parses; off unless given", a.late_overhead == "on" and d.late_overhead == "off")

print("\nall ok" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
