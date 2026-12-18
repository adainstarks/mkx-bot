"""12-17 the FBC finisher read (train.py --fbc-read on|off; mkx/actions.py FBC_READ, fbc_read_spec; mkx/env.py
@guard). No game, no pad, no train.py import (it needs Windows-only modules; its parts are checked as text):
python tools/test_1217_fbcread.py"""
import os as _os
import sys as _sys
import types as _types
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
import mkx.actions as _A  # noqa: E402
from mkx.env import Env as _Env  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


MIX, READ = _A._FBC_MIX, _A._FBC_MIX_READ
# the live launcher's FBC rules (ops/start_takeover_1216a.ps1) and the b+3 FBC as on the hm A/B copies
LIVE = dict(FBC_BLOCK=0.86, FBC_COMBO=1.0, LOW_CONVERT=True, FBC_B3=1.0, FBC_B3_GATE=10, FBC_B3_HOLD=5,
            FBC_B3_AFTER="fullguard")


def _build(read, **flags):
    """({macro name: the spec route() was given}, {macro name: Macro}) for Hellfire with these module flags"""
    old = {k: getattr(_A, k) for k in list(flags) + ["FBC_READ"]}
    seen, real = {}, _A.route

    def spy(name, spec):
        seen[name] = spec
        return real(name, spec)
    _A.route = spy
    try:
        for k, v in flags.items():
            setattr(_A, k, v)
        _A.FBC_READ = read
        macros = {m.name: m for m in _A.action_set("char_scorpion_a", "Hellfire")}
    finally:
        _A.route = real
        for k, v in old.items():
            setattr(_A, k, v)
    return seen, macros


# 1. the token itself
st = _A.route_steps(READ)
ok = len(st) == 1 and len(st[0].best) == 2
if ok:
    (c0, a0), (c1, a1) = st[0].best
    th, two1 = tuple(_A.route_steps("th")), tuple(_A.route_steps("2,1"))
    ok = (c0 == ("guard",) and len(a0) == 1 and len(a0[0].choice) == 4
          and sum(tuple(x) == th for x in a0[0].choice) == 3 and sum(tuple(x) == two1 for x in a0[0].choice) == 1
          and c1 == () and tuple(a1) == tuple(_A.route_steps(MIX)))
check("the read: on his guard the throw 3 times in 4 and 2,1 the 4th, otherwise the old mix", ok)

# 2. off: nothing changes
_A.FBC_READ = False
s = "ready fbc6.8 near180 " + MIX
check("off: fbc_read_spec gives the spec back as it is", _A.fbc_read_spec(s) is s)
off_specs, off = _build(False, **LIVE)
check("off, with the live FBC rules: no route has the read", not any("@guard" in v for v in off_specs.values()))
with_mix = sorted(n for n, v in off_specs.items() if MIX in v)
check("the FBC finishers are where expected (the picks, the blocked 1,2,3's FBC, the b+3 FBCs)",
      {"fbc", "2,1~fbc", "1,2,3", "R_b3", "b3", "b+3,2", "b+3,2,f+2"} <= set(with_mix), ", ".join(with_mix))

# 3. on: every FBC finisher reads his guard, and nothing else changes
on_specs, on = _build(True, **LIVE)
check("on: the same macros", sorted(on) == sorted(off))
check("on: each route is the off route with every finisher replaced by the read",
      all(on_specs[n] == off_specs[n].replace(MIX, READ) for n in off_specs))
check("on: no finisher left without the read", not any(v.replace(READ, "").count(MIX) for v in on_specs.values()))
n_off, n_on = sum(v.count(MIX) for v in off_specs.values()), sum(v.count(READ) for v in on_specs.values())
check("on: as many reads as there were finishers", n_off == n_on and n_off > 0, f"{n_off} finishers")
changed = sorted(n for n in off if off[n].steps != on[n].steps)
check("on: only the macros with an FBC finisher change", changed == with_mix, ", ".join(changed))
last = on["fbc"].steps[-1]
check("on: the fbc pick ends in the read", len(last.best) == 2 and last.best[0][0] == ("guard",))
_A.FBC_READ = True
check("on: reading twice changes nothing", _A.fbc_read_spec(_A.fbc_read_spec(s)) == _A.fbc_read_spec(s)
      and _A.fbc_read_spec(s).count("@guard") == 1)
_A.FBC_READ = False
plain_specs, _ = _build(True)          # every other FBC rule off (the defaults): the picks still read
check("on with the other FBC rules off: the fbc and 2,1~fbc picks still read",
      READ in plain_specs["fbc"] and READ in plain_specs["2,1~fbc"])


# 4. @guard, as the bot sees him (Env._best_ok with a stand-in env)
class _Stub:
    CLONE_RULE = False
    CORNER = 220.0
    EX_BAR = _Env.EX_BAR
    GUARD_WORDS = _Env.GUARD_WORDS

    def __init__(self, action, gap=100.0):
        self.me = _types.SimpleNamespace(y=0.0, action=0, stamina=100.0, meter=0.0, life=1.0)
        self.opp = _types.SimpleNamespace(y=gap, action=action, stamina=100.0, meter=0.0, life=1.0)

    def _neutral_dash_cached(self, alt):
        return False

    def pursuit_on(self):
        return False

    def seen(self):
        return self.me, self.opp

    def wall_gaps(self):
        return 500.0, 500.0


alt = tuple(_A.route_steps("th"))
yes = list(_Env.GUARD_WORDS) + [0x4A00, 0x4A07, 0x4B00, 0x4B11, 0x10000 | 0x0A00]
no = [0x0000, 0x0100, 0x0101, 0x2000, 0x2001, 0x4600, 0x4612, 0x0A02, 0x1200, 0x6200]
got_yes = [_Env._best_ok(_Stub(a), ("guard",), alt) for a in yes]
got_no = [_Env._best_ok(_Stub(a), ("guard",), alt) for a in no]
check("@guard: holds on block start, standing and crouching block, and blockstun (0x4A / 0x4B)", all(got_yes),
      " ".join(f"{a:#06x}" for a, g in zip(yes, got_yes) if not g))
check("@guard: not in neutral, walking, jumping, hit, throws or getting up", not any(got_no),
      " ".join(f"{a:#06x}" for a, g in zip(no, got_no) if g))
check("@g150 is still the gap test", _Env._best_ok(_Stub(0, 100.0), ("g150",), alt)
      and not _Env._best_ok(_Stub(0, 200.0), ("g150",), alt))
check("@guard with another condition: both must hold",
      _Env._best_ok(_Stub(0x0A00, 100.0), ("guard", "g150"), alt)
      and not _Env._best_ok(_Stub(0x0A00, 200.0), ("guard", "g150"), alt))

# 5. train.py (as text)
src = open(_os.path.join(_ROOT, "train.py"), encoding="utf-8").read()
check("train.py: --fbc-read on|off, off by default", '"--fbc-read", choices=("on", "off"), default="off"' in src)
check("train.py: sets FBC_READ next to the other FBC rules",
      '_actions.FBC_READ = args.fbc_read == "on"' in src
      and 0 < src.index("_actions.FBC_READ") - src.index("_actions.FBC_B3_AFTER") < 400)   # 12-18: the online mix line between
check("train.py: the run's meta records it", 'meta["fbc_read"] = getattr(args, "fbc_read", "off") == "on"' in src)

print("FAILS", len(FAILS))
_sys.exit(1 if FAILS else 0)
