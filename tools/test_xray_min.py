"""Checks for the 50% X-ray rule (12-18, train.py --xray-min, mkx/actions.py xray_spec, PolicyBot.XRAY_NEVER).
No virtual pad is made (vgamepad kept out).

    python tools/test_xray_min.py
"""
import os as _os
import re as _re
import sys as _sys

_sys.modules["vgamepad"] = None
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import mkx.actions as A  # noqa: E402

FAILS = []
KEY = ("char_scorpion_a", "Hellfire")


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


_orig_route = A.route
CAP = {}


def _cap_route(name, spec, *a, **k):
    CAP[name] = spec
    return _orig_route(name, spec, *a, **k)


A.route = _cap_route


def build(xmin, closeout=True, fbc=True):
    A.XRAY_MIN = xmin
    A.CLOSEOUT = closeout
    A.FBC_BLOCK = 0.86 if fbc else 0.0
    A.FBC_COMBO = 1.0 if fbc else 0.0
    A.FBC_B3 = 1.0 if fbc else 0.0
    A.LOW_CONVERT = fbc
    CAP.clear()
    A.pro_macros(*KEY)
    A.convert_routes(*KEY)
    return dict(CAP)


def xrays(spec):
    """(conditions, the text before it) of every X-ray alternative in a spec."""
    out = []
    for m in _re.finditer(r"([{|])((?:@\w+ )*)xray r", spec):
        out.append((m.group(2).strip(), spec[:m.start()]))
    return out


S0 = build(0.0)
S50 = build(50.0)
n0 = sum(len(xrays(s)) for s in S0.values())
n50 = sum(len(xrays(s)) for s in S50.values())
check("before the rule the routes hold X-rays", n0 > 10, f"{n0} X-ray alternatives in {sum(1 for s in S0.values() if 'xray' in s)} routes")
keep = {n: len(xrays(s)) for n, s in S50.items() if xrays(s)}
print("     kept at 50:", keep)
check("at 50 only routes that open with f+4 (or a jump-in into f+4) keep an X-ray",
      all(s.startswith("f+4 ") or "land60 f+4 " in s or s.startswith("{@c @g150 jf") for n, s in S50.items()
          if xrays(s)), sorted(keep))
check("every kept X-ray is the after-teleport one (@m3 @h11) with the aura and the teleport before it",
      all(c == "@m3 @h11" and "~d,b,3" in pre and _re.search(r"~d,\??b,4", pre) for s in S50.values()
          for c, pre in xrays(s)))
for n in ("2,1", "b+1,2", "R_aura_21", "R_aura_b12", "2,1,4", "2,1,4~tele", "b3", "R_b3", "spear", "after_spear"):
    if n in S50:
        check(f"no X-ray left in {n}", not xrays(S50[n]))
def bare(spec, out):
    """X-ray presses that are not an X-ray alternative of a {...} group (none should exist)."""
    for tok in A._route_tokens(spec):
        if tok == "xray":
            out.append(spec[:60])
        elif tok.startswith("{") and tok.endswith("}"):
            for alt in A._route_alts(tok[1:-1]):
                ts = A._route_tokens(alt)
                k = 0
                while k < len(ts) and ts[k].startswith("@"):
                    k += 1
                if ts[k:] and ts[k] != "xray":
                    bare(" ".join(ts[k:]), out)
        elif tok.startswith("[") and tok.endswith("]"):
            for alt in A._route_alts(tok[1:-1]):
                bare(alt, out)
        else:
            m = _re.fullmatch(r"(\?b\d*|~[^\[]*)\[(.*)\]", tok, _re.S)
            if m:
                bare(m.group(2), out)
    return out


check("no X-ray press outside a {...} alternative (before or after)",
      not any(bare(s, []) for s in list(S0.values()) + list(S50.values())))
check("no empty {} group left", all("{}" not in s and "{|" not in s and "|}" not in s for s in S50.values()))
for n, s in S50.items():
    try:
        A.route_steps(s)
    except Exception as e:  # noqa: BLE001
        check(f"{n} parses", False, str(e)[:120])
check("every route still parses", True)
S60 = build(60.0)
check("at 60 no X-ray anywhere", not any(xrays(s) for s in S60.values()))
S0b = build(0.0)
check("--xray-min 0: the routes exactly as before", S0b == S0)
check("the rule leaves routes without X-rays alone",
      all(S50[n] == S0[n] for n in S0 if "xray" not in S0[n] and n in S50))
check("same route names either way", set(S50) == set(S0))

# the f+4 route's teleport ending keeps its X-ray; its corner 2,1,4 ~ X-ray (46.61) goes
f4 = [n for n in S50 if xrays(S50[n])]
check("the routes that keep an X-ray drop the corner 2,1,4 ~ X-ray (46.61)",
      f4 and all("@h17 xray r" not in S50[n] and "@h17 xray r" in S0[n] for n in f4 if n != "jump_f"), f4)
check("f+4 ~ spear (a spear before the aura: 39.39) keeps no X-ray", "f+4~spear" not in S50 or not xrays(S50["f+4~spear"]))

# the plain X-ray pick
from mkx.bots import PolicyBot  # noqa: E402


class _F:
    def __init__(self, **k):
        self.__dict__.update(k)


me = _F(meter=1.0, y=0.0)
opp = _F(life=0.2, y=100.0, action=0x0000)
b = PolicyBot.__new__(PolicyBot)
b.XRAY_NEVER = False
check("the plain X-ray pick as before: allowed for a kill from close with 3 bars", PolicyBot.xray_ok(b, me, opp))
b.XRAY_NEVER = True
check("XRAY_NEVER: the plain X-ray pick is never allowed", not PolicyBot.xray_ok(b, me, opp))

src = open(_os.path.join(_ROOT, "train.py"), encoding="utf-8").read()
check("train.py: --xray-min default 50, set before the routes, XRAY_NEVER on the bot, in meta",
      '"--xray-min", type=float, default=50.0' in src and "_actions.XRAY_MIN = max(0.0, float(args.xray_min))" in src
      and "bot.XRAY_NEVER = float(args.xray_min) > 0" in src and 'meta["xray_min"]' in src)

A.route = _orig_route
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
