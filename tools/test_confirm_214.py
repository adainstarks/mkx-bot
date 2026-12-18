"""Checks for the 2,1,4 hit confirm (12-18, train.py --confirm-214, mkx/actions.py confirm_214_spec). No virtual pad
is made (vgamepad kept out), so it is safe while his game is up.

    python tools/test_confirm_214.py
"""
import os as _os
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


def flat(steps, depth=0):
    """Every step of a route, branches included, with its depth."""
    for st in steps:
        yield depth, st
        if st.on_hit:
            yield from flat(st.on_hit, depth + 1)
        for alt in st.choice or ():
            yield from flat(alt, depth + 1)
        for _, alt in st.best or ():
            yield from flat(alt, depth + 1)


blind = A.CONVERT[KEY]["2,1,4"]
check("the blind 2,1,4 route opens with 2,1,4 w24 ?24", blind.startswith("2,1,4 w24 ?24 "), blind[:40])
A.C214_AFTER = 24
c = A.confirm_214_spec(blind)
check("confirm: 2,1 w10 ?b24[4 w24 ?24 REST]", c == "2,1 w10 ?b24[4 w24 ?24 " + blind[len("2,1,4 w24 ?24 "):] + "]",
      c[:60])
A.C214_AFTER = 19
check("C214_AFTER sets the wait after the 4", A.confirm_214_spec(blind).startswith("2,1 w10 ?b24[4 w19 ?24 "))
A.C214_AFTER = 24
inner = "r 2,1,4 w24 ?24 ~d,b,3"
check("a 2,1,4 inside a combo is left alone", A.confirm_214_spec(inner) == inner)
check("other routes are left alone", A.confirm_214_spec(A.CONVERT[KEY]["2,1"]) == A.CONVERT[KEY]["2,1"])

steps = A.route_steps(c)
ub = [st for st in steps if st.until_block]
check("parses: one block-confirm step after 2,1, its hit branch starts with the 4",
      len(ub) == 1 and ub[0].on_hit and ub[0].on_hit[0].frames > 0, f"{len(steps)} steps")
bl = A.route_steps(blind)
check("the hit branch is the blind route from its 4 on (the 4 tap, w24, ?24, the rest)",
      tuple(ub[0].on_hit[2:]) == tuple(bl[6:]) and ub[0].on_hit[0] == bl[4], f"{len(ub[0].on_hit)} vs {len(bl)}")
check("nothing after the block-confirm: a blocked 2,1 ends the route", steps[-1].until_block)

A.CONFIRM_214 = False
off_c = {n: m for n, m in A.convert_routes(*KEY).items()}
off_p = {m.name: m for m in A.pro_macros(*KEY)}
A.CONFIRM_214 = True
on_c = {n: m for n, m in A.convert_routes(*KEY).items()}
on_p = {m.name: m for m in A.pro_macros(*KEY)}
A.CONFIRM_214 = False
changed_c = sorted(n for n in on_c if on_c[n].steps != off_c[n].steps)
changed_p = sorted(n for n in on_p if on_p[n].steps != off_p[n].steps)
check("on: the conversions that change are the 2,1,4 openers", changed_c == ["2,1,4", "2,1,4~tele"], changed_c)
check("on: the pick routes that change are the 2,1,4 openers", changed_p == ["2,1,4~tele"], changed_p)
for n in changed_c:
    st0 = on_c[n].steps
    check(f"on: {n} starts with the 2,1 taps and has the block-confirm", any(s.until_block for s in st0[:6]))
others = [k for k in A.ROUTES if k != KEY]
diff = []
for k in others:
    A.CONFIRM_214 = False
    a0 = [m.steps for m in A.pro_macros(*k)]
    A.CONFIRM_214 = True
    a1 = [m.steps for m in A.pro_macros(*k)]
    A.CONFIRM_214 = False
    if a0 != a1:
        diff.append(k)
check(f"other characters' routes untouched with the flag on ({len(others)} checked)", not diff, diff)

print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
