"""Checks for the 12-07 online reach caps (mkx/zoner_range.ONLINE_CAPS, train.py
--no-online-caps): no game needed.

    "C:/Program Files/Python312/python.exe" tools/test_online_caps.py
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from types import SimpleNamespace  # noqa: E402

from mkx import zoner_range  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


macros = action_set("char_scorpion_a", "Hellfire")
names = [m.name for m in macros]
check("every capped move is in the Hellfire move list", all(k in names for k in zoner_range.ONLINE_CAPS),
      [k for k in zoner_range.ONLINE_CAPS if k not in names])
bot = PolicyBot(macros, policy=None, epsilon=1.0)
bot.set_zoner_range(zoner_range.with_online_caps({}))
me, him = SimpleNamespace(y=0.0), SimpleNamespace(y=0.0)


def allowed(gap, name):
    him.y = gap
    ok = bot.zoner_range_mask(me, him)
    return True if ok is None else bool(ok[names.index(name)])


check("d1 from 155: allowed; from 160 and 165: not", (allowed(155, "d1"), allowed(160, "d1"), allowed(165, "d1")) == (True, False, False))
check("b3, R_b3, plain 1,2 from 149: allowed; from 150: not",
      all(allowed(149, n) and not allowed(150, n) for n in ("b3", "R_b3", "1,2")))
check("not capped: R_123, 1,2,3~tele, d2, 3, b+3~spear from 230",
      all(allowed(230, n) for n in ("R_123", "1,2,3~tele", "d2", "3", "b+3~spear") if n in names))
check("a zoner limit below a cap wins, a higher one is lowered to the cap",
      zoner_range.with_online_caps({"d1": 120.0, "b3": 300.0, "b+1,2": 250.0})
      == {"d1": 120.0, "b3": 150.0, "b+1,2": 250.0, "R_b3": 150.0, "1,2": 150.0, "b+1,2,1": 260.0})
check("b+1,2,1 from 255: allowed; from 260: not", allowed(255, "b+1,2,1") and not allowed(260, "b+1,2,1"))
import train  # noqa: E402
check("train.py: caps on unless --no-online-caps",
      (train.parse_args(["--online"]).no_online_caps, train.parse_args(["--online", "--no-online-caps"]).no_online_caps)
      == (False, True))
src = open("train.py", encoding="utf-8").read()
check("train.py turns them on only online or in a takeover",
      "oc_on = bool((args.online or args.takeover) and not args.no_online_caps)" in src)
print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
