"""Checks for the online hold on the flame aura anti-air (12-11, train.py --aa-aura-online): with --online the aura
anti-air stays off unless --aa-aura-online on; offline --aa-aura on keeps it.
    python tools/test_aa_aura_online.py"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import train  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def held(argv):
    """the hold exactly as train.main computes it"""
    a = train.parse_args(argv)
    return a.aa_aura == "on" and bool(a.online) and a.aa_aura_online != "on"


base = ["--pid", "1", "--slot", "9", "--name", "t"]
check("default --aa-aura-online is off", train.parse_args(base).aa_aura_online == "off")
check("online + --aa-aura on (the takeover's flags): held", held(base + ["--online", "--aa-aura", "on"]))
check("online + --aa-aura on + --aa-aura-online on: not held",
      not held(base + ["--online", "--aa-aura", "on", "--aa-aura-online", "on"]))
check("offline + --aa-aura on (the copies' lab use): not held", not held(base + ["--aa-aura", "on"]))
check("online + --aa-aura off: nothing to hold", not held(base + ["--online", "--aa-aura", "off"]))
src = open("train.py", encoding="utf-8").read()
check("main() uses the same hold before setting env.antiair_aura",
      'aa_aura_held = (args.aa_aura == "on" and bool(args.online) and args.aa_aura_online != "on"' in src
      and 'and args.air_read != "on")' in src                # 12-11: the chooser decides jump by jump instead
      and 'if args.aa_aura == "on" and env.antiair is not None and not aa_aura_held:' in src)
check("recorded in meta", 'meta["aa_aura_online_held"] = bool(aa_aura_held)' in src)
tk = open("tools/takeover.py", encoding="utf-8").read()
check("the takeover still passes --aa-aura on (the hold comes from train.py, not a takeover restart)",
      '"--aa-aura", "on"' in tk)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
