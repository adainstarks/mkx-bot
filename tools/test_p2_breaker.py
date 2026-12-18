"""Checks for the P2 clone's breaker (12-06, tools/p2_clone.py PeopleBreaker),
no game: a stand-in env. Per combo it decides once (about p of the combos it
can break), waits for its drawn depth, then holds the break for the rest of
that combo; no meter or stamina, no break; a new combo decides afresh.
    python tools/test_p2_breaker.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from p2_clone import BREAKS, PeopleBreaker  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  {detail}"))


class E:
    combo_taken = 0.0
    ok = True

    def can_break(self):
        return self.ok


e = E()
b = PeopleBreaker(e, [0.05], p=1.0, seed=1)
check("out of a combo: no", b() is False)
e.combo_taken = 0.03
check("in a combo, before its depth (5%): no", b() is False)
e.combo_taken = 0.06
check("past its depth: yes", b() is True)
check("... and held on the next frames", b() is True and b() is True)
check("counted once", b.breaks == 1, b.breaks)
e.ok = False
check("meter/stamina gone (the break happened): no", b() is False)
e.ok, e.combo_taken = True, 0.0
b()
e.combo_taken = 0.06
check("next combo decides afresh and breaks", b() is True and b.breaks == 2, b.breaks)
e.combo_taken = 0.0
b2 = PeopleBreaker(e, [0.05], p=0.0, seed=1)
e.combo_taken = 0.5
check("p = 0: never", not any(b2() for _ in range(20)))
# about p of combos
b3 = PeopleBreaker(e, [0.0], p=0.89, seed=7)
went = 0
for _ in range(4000):
    e.combo_taken = 0.0
    b3()
    e.combo_taken = 0.01
    went += b3()
check(f"breaks about p of the combos it can break ({went / 4000:.3f} ~ 0.89)", abs(went / 4000 - 0.89) < 0.02)
d = json.loads(BREAKS.read_text())["taken"]
check(f"the online depths load ({len(d)} breaks, median {sorted(d)[len(d) // 2]:.3f})", len(d) >= 100)
print()
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
