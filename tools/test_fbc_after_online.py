"""Checks for the online FBC finisher (12-18, train.py --fbc-after-online, default mix). No virtual pad is made
(vgamepad kept out of the import), so it is safe while his game is up.

    python tools/test_fbc_after_online.py

  - the online launcher's own arguments (--fbc-b3 1.0 --fbc-b3-after fullguard ...) with --takeover --online: the b+3
    FBC's tail is the mix at once (no guard24), as train.py sets mkx.actions before the routes are built
  - the same arguments on a copy (no --online / --takeover): fullguard as given
  - --fbc-after-online asis: fullguard online too
  - the built b3 routes (R_b3) carry the at-once finisher online, the guard on the copy
"""
import importlib.util as _ilu
import os as _os
import sys as _sys

_sys.modules["vgamepad"] = None
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import mkx.actions as A  # noqa: E402

_spec = _ilu.spec_from_file_location("train_mod", _os.path.join(_ROOT, "train.py"))
T = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(T)

FAILS = []
LAUNCH = ["--fbc-block", "0.86", "--fbc-combo", "1.0", "--fbc-b3", "1.0", "--fbc-b3-gate", "10", "--fbc-b3-hold", "5",
          "--fbc-b3-after", "fullguard", "--low-convert", "on"]


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def after_for(extra):
    """FBC_B3_AFTER as train.py's main sets it (the same lines, run on the parsed arguments)."""
    args = T.parse_args(LAUNCH + extra)
    A.FBC_B3 = max(0.0, float(args.fbc_b3))
    A.FBC_B3_HOLD = max(1, int(args.fbc_b3_hold))
    A.FBC_B3_GATE = max(0, int(args.fbc_b3_gate))
    A.FBC_B3_AFTER = args.fbc_b3_after
    if args.fbc_after_online == "mix" and (args.online or args.takeover):
        A.FBC_B3_AFTER = "mix"
    return A.FBC_B3_AFTER


src = open(_os.path.join(_ROOT, "train.py"), encoding="utf-8").read()
check("train.py has the override right after --fbc-b3-after is set",
      '_actions.FBC_B3_AFTER = args.fbc_b3_after' in src
      and 'if args.fbc_after_online == "mix" and (args.online or args.takeover):\n        _actions.FBC_B3_AFTER = "mix"'
      in src)
check("online takeover: mix at once", after_for(["--takeover", "--online"]) == "mix")
miss = A.fbc_b3_miss("~d,b,1", None)
check("online: the b+3 FBC's tail has no guard, the mix right after near180",
      "guard24" not in miss and " near180 " + A._FBC_MIX in miss, miss[:160])
check("copy (no --online / --takeover): fullguard as given", after_for([]) == "fullguard")
miss = A.fbc_b3_miss("~d,b,1", None)
check("copy: the tail keeps guard24.24", "guard24.24" in miss, miss[:160])
check("--fbc-after-online asis: fullguard online too", after_for(["--takeover", "--online", "--fbc-after-online", "asis"])
      == "fullguard")
def conv_specs():
    """The b3 conversion routes and the low strings as convert_routes builds them (before route()), FBC_B3 on."""
    key = ("char_scorpion_a", "Hellfire")
    specs = dict(A.CONVERT.get(key, {}))
    out = {n: A.fbc_b3_route(sp) for n, sp in specs.items() if n in A.FBC_B3_ROUTES}
    if "b3" in specs:
        b3 = A.fill_gaps(specs["b3"], A.route_gaps(*key, "b3"))
        out.update({n: A.low_convert_spec(b3, rest) for n, rest in A.LOW_STRINGS.items()})
    return out


after_for(["--takeover", "--online"])
on = conv_specs()
check("online: the b3 conversions and low strings carry the FBC, none a guard tail",
      on and all("fbc" in sp and "guard24" not in sp for sp in on.values()), sorted(on))
after_for([])
off = conv_specs()
check("copy: the same routes keep the fullguard tail", off and all("guard24.24" in sp for sp in off.values()), sorted(off))

print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
