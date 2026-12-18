"""12-06: the combo counter (Env._combo_count, which pays the 40%+ combo
bonus) ends a combo the first frame he could block, by the game's own flag
(Fighter.can_block, StateReader._can_block), not by his 0x46 hit animation:
he can block up to 27 frames before that animation ends, so the first
version counted resets the AI failed to block (a "57%" was a mid-30s combo
plus a reset). Fake frames and a fake process, no game.

    python tools/test_combo_count.py
"""
import struct
import sys
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.env import Env  # noqa: E402
from mkx.runner import raw_row  # noqa: E402
from mkx.state import (FLAG_AIRBORNE, NOBLOCK_STATES, OBJ_NOBLOCK, OBJ_NOBLOCK_TIMERS,  # noqa: E402
                       OBJ_OVERRIDE, Fighter, GameState, StateReader)

fails = []


def check(name, ok, got=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({got})" if got != "" else ""))
    if not ok:
        fails.append(name)


def env():
    e = Env.__new__(Env)
    e.combo_bonus, e.combo_bonus_at = 0.4, 0.40
    e._combo_dmg, e._combo_paid, e._opp_could_block = 0.0, False, True
    e.combo_bonuses, e.combos_dealt = 0, [0, 0, 0]
    return e


def play(e, frames):
    """frames: (landed, can_block, action) per frame; the bonus paid in all."""
    bonus = 0.0
    for landed, cb, act in frames:
        acc = {}
        e._combo_count(NS(can_block=cb, action=act), landed, acc)
        bonus += acc.get("bonus", 0.0)
    return bonus


HIT, FREE = 0x4600, 0x0000
LOCK = [(0.0, False, HIT)]
OPEN_ANIM = [(0.0, True, HIT)]          # still in the 0x46 animation, but he can block
OPEN = [(0.0, True, FREE)]

# 1. a true 42% combo: 7 hits of 6%, locked in between, then he recovers
f = []
for _ in range(7):
    f += [(0.06, False, HIT)] + LOCK * 9
f += OPEN_ANIM * 5 + OPEN * 20
e = env()
b = play(e, f)
check("true 42% combo: one combo at 20/30/40", e.combos_dealt == [1, 1, 1], e.combos_dealt)
check("true 42% combo: bonus paid once", abs(b - 0.4) < 1e-9 and e.combo_bonuses == 1, (b, e.combo_bonuses))

# 2. 30% combo, 5 frames he could block (animation still running), then 27% more:
#    two combos, no bonus (the old rule merged them into 57% and paid)
f = [(0.10, False, HIT)] + LOCK * 9 + [(0.10, False, HIT)] + LOCK * 9 + [(0.10, False, HIT)] + LOCK * 9
f += OPEN_ANIM * 5
f += [(0.09, False, HIT)] + LOCK * 9 + [(0.09, False, HIT)] + LOCK * 9 + [(0.09, False, HIT)] + LOCK * 9
f += OPEN * 20
e = env()
b = play(e, f)
check("reset splits: 30% and 27% combos", e.combos_dealt == [2, 1, 0], e.combos_dealt)
check("reset splits: no bonus", b == 0.0 and e.combo_bonuses == 0, (b, e.combo_bonuses))
old = [(lnd, None, act) for lnd, _, act in f]
e = env()
b = play(e, old)
check("old 0x46 rule (no flag) still merges them (documents the bug)",
      e.combos_dealt == [1, 1, 1] and abs(b - 0.4) < 1e-9, (e.combos_dealt, b))

# 3. a blocked hit's chip (he could block) then a hit: the chip is its own combo
e = env()
play(e, [(0.01, True, HIT), (0.05, False, HIT)])
check("chip then hit: the hit starts a new combo", abs(e._combo_dmg - 0.05) < 1e-9, e._combo_dmg)

# 4. a hit landing right after a frame he could block, with a combo running:
#    reset (the old combo ends first)
e = env()
play(e, [(0.30, False, HIT)] + LOCK * 3)
e._opp_could_block = True                # e.g. a hit that did not lock him
play(e, [(0.15, False, HIT)])
check("hit after an open frame: new combo", abs(e._combo_dmg - 0.15) < 1e-9 and e.combos_dealt == [1, 1, 0],
      (e._combo_dmg, e.combos_dealt))

# 5. Practice refill mid-combo (life up = nothing landed) while he is locked: one combo
e = env()
b = play(e, [(0.20, False, HIT)] + LOCK * 4 + [(0.0, False, HIT)] + [(0.25, False, HIT)] + LOCK * 3 + OPEN * 3)
check("refill mid-combo: one 45% combo, bonus paid", e.combos_dealt == [1, 1, 1] and abs(b - 0.4) < 1e-9,
      (e.combos_dealt, b))

# 6. bonus paid on the frame the combo crosses 40%, once
e = env()
paid_at = []
for i, fr in enumerate([(0.2, False, HIT), (0.15, False, HIT), (0.06, False, HIT), (0.1, False, HIT)]):
    acc = {}
    e._combo_count(NS(can_block=fr[1], action=fr[2]), fr[0], acc)
    if acc.get("bonus"):
        paid_at.append(i)
check("bonus on the crossing frame only", paid_at == [2], paid_at)


# 9. 12-06 corner slam: after the up-air j1 he is still in his reaction with the
#    flag clear for 12 frames, nothing lands, then his reaction launches him
#    (airborne = locked) and the combo goes on: one combo
e = env()
f = [(0.15, False, HIT)] + LOCK * 5 + [(0.03, False, HIT)] + OPEN_ANIM * 12 + LOCK * 15
f += [(0.12, False, HIT)] + LOCK * 9 + [(0.10, False, HIT)] + LOCK * 5 + OPEN * 10
b = play(e, f)
check("open window inside the reaction, no hit in it: one 40% combo", e.combos_dealt == [1, 1, 1] and abs(b - 0.4) < 1e-9,
      (e.combos_dealt, b))
# 10. the same window with a hit landing in it (the AI failed to block): reset
e = env()
f = [(0.15, False, HIT)] + LOCK * 5 + [(0.03, False, HIT)] + OPEN_ANIM * 6 + [(0.12, False, HIT)] + LOCK * 9
f += [(0.10, False, HIT)] + LOCK * 5 + OPEN * 10
b = play(e, f)
check("hit inside the open window: reset, 18% + 22%, no bonus", e.combos_dealt == [1, 0, 0] and b == 0.0,
      (e.combos_dealt, b))
# 11. lying (0x460D, the flag reads clear) then the get-up (0x6202): the combo ends at the get-up
e = env()
play(e, [(0.30, False, HIT)] + LOCK * 3 + [(0.0, True, 0x460D)] * 20)
check("lying: combo still open", e.combos_dealt == [0, 0, 0] and e._combo_dmg > 0, (e.combos_dealt, e._combo_dmg))
play(e, [(0.0, True, 0x6202)])
check("get-up: combo over", e.combos_dealt == [1, 1, 0] and e._combo_dmg == 0, (e.combos_dealt, e._combo_dmg))


# 12. knockdown, then his wake-up attack (0x5200: the flag reads 'can't block'
#     while he attacks), then the bot's punish lands: two combos (the flag-only
#     rule merged them: lockhard 12-06 '60%' R_123)
e = env()
f = [(0.25, False, HIT)] + LOCK * 9 + [(0.0, True, 0x460D)] * 20 + [(0.0, False, 0x5200)] * 30
f += [(0.20, False, HIT)] + LOCK * 9 + OPEN * 5
b = play(e, f)
check("wake-up attack between: 25% and 20%, no bonus", e.combos_dealt == [2, 0, 0] and b == 0.0, (e.combos_dealt, b))
# 13. his breaker (0x14201, flag 'can't block') then a hit: two combos
e = env()
f = [(0.22, False, HIT)] + LOCK * 9 + [(0.0, False, 0x14201)] * 40 + OPEN * 3 + [(0.21, False, HIT)] + LOCK * 9 + OPEN * 5
b = play(e, f)
check("his breaker between: two combos, no bonus", e.combos_dealt == [2, 0, 0] and b == 0.0, (e.combos_dealt, b))
# 14. a jump-in hit on him in the air while he jumps (0x2005, not 0x46) starts a combo that goes on
e = env()
f = [(0.0, False, 0x2005)] * 5 + [(0.12, False, 0x2005)] + LOCK * 9 + [(0.14, False, HIT)] + LOCK * 9
f += [(0.15, False, HIT)] + LOCK * 9 + OPEN * 5
b = play(e, f)
check("air-to-air hit then a combo: one 41% combo, bonus", e.combos_dealt == [1, 1, 1] and abs(b - 0.4) < 1e-9,
      (e.combos_dealt, b))


# 15. an X-ray ending (lab 12-06: both fighters in 0x14201 through the cinematic,
#     the flag clear, its hits landing apart): one combo with the hits before it
e = env()
XR = 0x14201
f = [(0.12, False, HIT)] + LOCK * 9 + [(0.10, False, HIT)] + LOCK * 9 + [(0.07, False, HIT)] + LOCK * 5
f += [(0.0, False, XR)] * 20
for _ in range(7):
    f += [(0.023, False, XR)] + [(0.0, False, XR)] * 30
f += [(0.0, False, HIT)] * 5 + [(0.0, True, 0x460D)] * 20 + [(0.0, True, 0x6202)]
b = play(e, f)
check("X-ray ending: one 45% combo, bonus paid once", e.combos_dealt == [1, 1, 1] and abs(b - 0.4) < 1e-9,
      (e.combos_dealt, b))
# 16. his breaker: the combo so far ends when he is free after it (nothing lands in 0x42)
e = env()
f = [(0.12, False, HIT)] + LOCK * 9 + [(0.10, False, HIT)] + LOCK * 3 + [(0.0, False, XR)] * 30 + OPEN * 5
f += [(0.15, False, HIT)] + LOCK * 9 + OPEN * 5
b = play(e, f)
check("his breaker: 22% ends when he is free after it; the next hit is a new combo", e.combos_dealt == [1, 0, 0]
      and b == 0.0 and e._combo_dmg == 0.0, (e.combos_dealt, b, e._combo_dmg))


# 7. the reader's flag, on a fake process
class FakeProc:
    def __init__(self, mem):
        self.mem = mem

    def try_read(self, addr, n):
        for base, data in self.mem.items():
            if base <= addr and addr + n <= base + len(data):
                return data[addr - base:addr - base + n]
        return None


OBJ = 0x10000


def proc(override=(0, 0, 0, 0), nba=0, nbr=0, t1=0, t2=0):
    nob = bytearray(OBJ_NOBLOCK_TIMERS[1] + 4 - OBJ_NOBLOCK)
    struct.pack_into("<II", nob, 0, nba, nbr)
    struct.pack_into("<I", nob, OBJ_NOBLOCK_TIMERS[0] - OBJ_NOBLOCK, t1)
    struct.pack_into("<I", nob, OBJ_NOBLOCK_TIMERS[1] - OBJ_NOBLOCK, t2)
    return FakeProc({OBJ + OBJ_OVERRIDE: struct.pack("<4Q", *override), OBJ + OBJ_NOBLOCK: bytes(nob)})


def cb(p, flags=0, action=0):
    r = StateReader.__new__(StateReader)
    r.p = p
    return r._can_block(OBJ, flags, action)


check("reader: all clear -> can block", cb(proc()) is True)
check("reader: airborne -> no", cb(proc(), flags=FLAG_AIRBORNE) is False)
check("reader: throw attempt / flip stance / frozen airborne -> no",
      all(cb(proc(), action=a) is False for a in NOBLOCK_STATES))
check("reader: override bit 19 -> no", cb(proc(override=(0, 1 << 19, 0, 0))) is False)
check("reader: override bit 6 -> no", cb(proc(override=(0, 0, 0, 1 << 6))) is False)
check("reader: other override bits -> yes", cb(proc(override=(1, 1 << 5, 1 << 20, 0))) is True)
check("reader: mNoBlockReact -> no", cb(proc(nbr=1)) is False)
check("reader: mNoBlockAttack -> no", cb(proc(nba=1)) is False)
check("reader: timer 1 set -> no", cb(proc(t1=1)) is False)
check("reader: timer 2 set -> no", cb(proc(t2=1)) is False)
check("reader: unreadable -> None", cb(FakeProc({})) is None)

# 8. frame rows: 27 columns, can_block (1 / 0 / -1) then clone_y (NaN = none)
def fighter(cbv):
    return Fighter(name="x", life=1.0, meter=0.0, stamina=1.0, x=0.0, y=0.0, z=0.0, action=0,
                   flags=0, phase=0, can_block=cbv)


row = raw_row(GameState(frame=5, ticks=0, timer=0, p1=fighter(True), p2=fighter(False)), 0, 0)
check("raw row: 29 columns (12-10 clone_y, 12-12 pad words)", len(row) == 29, len(row))
check("raw row: no ice clone = NaN", row[25] != row[25] and row[26] != row[26], row[25:27])
check("raw row: p1 / p2 can_block at 23 / 24", row[23] == 1.0 and row[24] == 0.0, row[23:])
row = raw_row(GameState(frame=5, ticks=0, timer=0, p1=fighter(None), p2=fighter(None)), 0, 0)
check("raw row: not read -> -1", row[23:25] == [-1.0, -1.0], row[23:])
from mkx.dataset import state_from_row  # noqa: E402
s = state_from_row(row)
check("learner's row reader still works on 29 columns", s.p2.move_hash == 0 and s.frame == 5)
row = raw_row(GameState(frame=5, ticks=0, timer=0, p1=fighter(None),
                        p2=Fighter(name="char_subzero_a", life=1.0, meter=0.0, stamina=1.0, x=0.0, y=10.0,
                                   z=0.0, action=0, flags=0, phase=0, clone_y=-412.5)), 0, 0)
check("raw row: p2's ice clone at 26", row[25] != row[25] and row[26] == -412.5, row[25:27])

print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
