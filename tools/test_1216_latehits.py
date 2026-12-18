"""12-16: the exact punish's later-hit rules rebuilt with the later hits that landed (attack_props.LATE_HITS,
data/moves/block_last.json, train.py --exact-late-hits). Pure table checks: no game, no pad."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mkx import attack_props as ap  # noqa: E402

FAILS = 0


def check(name, ok):
    global FAILS
    print(("ok   " if ok else "FAIL ") + name)
    FAILS += 0 if ok else 1


ROLL = 0x97340d77            # Mileena's EX Ball Roll: hits at about 16, 23 and 44 from its start
F1 = 0x243b34d6              # Bo' Rai Cho's f+1 (block_lab.json: last 36)
fake = {"mileena": {"2": {ap.fold(ROLL): 25}}, "boraichodlc": {"0": {ap.fold(F1): 30}},
        "*": {"0": {"abcde": 9}}}
ap._late = lambda: fake

ap.LATE_HITS = False
check("off: the old table has no last hit for the EX Ball Roll -> no more hits after the 2nd (23)",
      ap.more_hits("char_mileena_a", 2, ROLL, 23) is False)
ap.LATE_HITS = True
check("on: more hits after the hit at 16 and at 23", ap.more_hits("char_mileena_a", 2, ROLL, 16)
      and ap.more_hits("char_mileena_a", "trait_mileena2", ROLL, 23))
check("on: the hit at 25 and the 3rd (44) are the last", not ap.more_hits("char_mileena_a", 2, ROLL, 25)
      and not ap.more_hits("char_mileena_a", 2, ROLL, 44))
check("on: another variation with no own row and no pooled row -> nothing", ap.more_hits("char_mileena_a", 1, ROLL, 23) is False)
check("late_last: own variation, pooled '0', unknown",
      ap.late_last("char_mileena_a", 2, ROLL) == 25 and ap.late_last("char_boraichodlc_a", 1, F1) == 30
      and ap.late_last("char_mileena_a", 2, 0x12345678) is None and ap.late_last("char_mileena_a", 2, 0) is None)
ap.LAB_HITS = True
lab = (ap.lab_entry("char_boraichodlc_a", 1, F1) or {}).get("last")
check(f"the later of the rules wins: lab {lab} vs late 30 for his f+1",
      lab is None or (ap.more_hits("char_boraichodlc_a", 1, F1, max(lab, 30) - 1)
                      and not ap.more_hits("char_boraichodlc_a", 1, F1, max(lab, 30))))
ap.LAB_HITS = False
real = ap.measured
ap.measured = lambda c, t, h: {"last": 40} if h == ROLL else real(c, t, h)
check("a measured last (40) later than the late one (25) is kept",
      ap.more_hits("char_mileena_a", 2, ROLL, 39) and not ap.more_hits("char_mileena_a", 2, ROLL, 40))
ap.measured = lambda c, t, h: {"last": 20} if h == ROLL else real(c, t, h)
check("a measured last (20) earlier than the late one (25): the late one",
      ap.more_hits("char_mileena_a", 2, ROLL, 24) and not ap.more_hits("char_mileena_a", 2, ROLL, 25))
ap.measured = real
ap.LATE_HITS = False
print("FAILS:", FAILS)
