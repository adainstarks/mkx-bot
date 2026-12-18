"""12-10: every table the bot builds for its fighter is the same in any costume
(the player's fighter online is costume j, also m, v, p, b, n, c; the route tables are
keyed by costume a, and the aura anti-air and the Goro stomp escapes came out None in
every other costume). python tools/test_costume_tables.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import actions as A  # noqa: E402

fails = 0
def expect(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(("ok  " if ok else "FAIL"), name, "" if ok else f"got {str(got)[:120]!r} want {str(want)[:120]!r}")

V = "Hellfire"
def tables(n):
    m = A.action_set(n, V)
    names = [x.name for x in m]
    p = A.punish_options(n, V, m)
    return {
        "action_set": repr(m), "pro_macros": repr(A.pro_macros(n, V)),
        "route_gaps": repr(A.route_gaps(n, V, "R_aura_21")),
        "punish_options": repr(p), "whiff_options": repr(A.whiff_options(n, V, m)),
        "with_routes": repr(A.with_routes(n, V, m, p)), "first_hit_reach": repr(A.first_hit_reach(n, V, names)),
        "high_first": repr(sorted(A.high_first(n, V, names))), "antiair_option": repr(A.antiair_option(n, V, m)),
        "aura_antiair": repr(A.aura_antiair(n, V)), "interrupt_options": repr(A.interrupt_options(n, V, m)),
        "dodge_options": repr(A.dodge_options(n, V, m)), "attack_first_hits": repr(A.attack_first_hits(n, V, m)),
        "throw_first_hits": repr(A.throw_first_hits(n, V, m)), "meter_escape": repr(A.meter_escape(n, V)),
        "dash_escape": repr(A.dash_escape(n, V)), "move_reach": repr(A.move_reach(n, V, m)),
        "starter_startup b4": repr(A.starter_startup(n, V, "b4")),
    }

a = tables("char_scorpion_a")
expect("costume a: the aura anti-air is built", a["aura_antiair"] != "None", True)
expect("costume a: the stomp escapes are built", (a["meter_escape"] != "None", a["dash_escape"] != "None"), (True, True))
expect("costume a: route macros are built", a["pro_macros"] != "[]", True)
for c in "bcjmnpv":
    t = tables(f"char_scorpion_{c}")
    diff = [k for k in a if t[k] != a[k]]
    expect(f"costume {c}: every table as in costume a", diff, [])
expect("costume_a keeps a non-costume name", A.costume_a("hellfire"), "hellfire")
expect("costume_a: char_kenshi_m -> char_kenshi_a", A.costume_a("char_kenshi_m"), "char_kenshi_a")
src = (ROOT / "train.py").read_text(encoding="utf-8")
expect("train.py still builds the aura anti-air from his fighter's name", "env.antiair_aura = aura_antiair(mine.name, variation," in src, True)
print("ALL PASS" if not fails else f"{fails} FAILED")
