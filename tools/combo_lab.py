"""Test and tune the pro moves (mkx/actions.py ROUTES) in Practice.

Needs tools/session.py running (it holds the bot's pad) and Practice loaded
with the bot as player 1 and the standing dummy as player 2.

    python tools/combo_lab.py try R_aura_21 --n 3 a=22 b=26
    python tools/combo_lab.py tune R_aura_21 --keys a,b,c,d,e --values 8:44:4 --save
    python tools/combo_lab.py code "print(reset_positions())"
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from run import call  # noqa: E402

PRE = "exec(open(ROOT / 'tools' / 'lab_core.py').read())\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["try", "tune", "code"])
    ap.add_argument("name")
    ap.add_argument("over", nargs="*", help="gap=value")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--dist", type=float, default=110)
    ap.add_argument("--keys", default="")
    ap.add_argument("--values", default="8:44:4", help="start:stop:step")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    if a.cmd == "code":
        code = PRE + a.name
    elif a.cmd == "try":
        over = ", ".join(f"{k}={int(v)}" for k, v in (o.split("=") for o in a.over))
        code = PRE + f"try_route({a.name!r}, n={a.n}, dist={a.dist}{', ' + over if over else ''})"
    else:
        lo, hi, st = (int(x) for x in a.values.split(":"))
        keys = [k for k in a.keys.split(",") if k]
        code = PRE + (f"best, sc = tune({a.name!r}, {keys!r}, list(range({lo}, {hi}, {st})), "
                      f"n={a.n}, dist={a.dist}, passes={a.passes})\n")
        if a.save:
            code += f"save_gaps({a.name!r}, best)\n"
    r = call(code, timeout=3600)
    print(r.get("out", ""), end="")
    if r.get("err"):
        print(r["err"], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
