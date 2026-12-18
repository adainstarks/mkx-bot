"""Checks for mkx/meter_match.py (12-06), no game needed: a fake reader and
writer. Draws follow the online table (full meter about as often, 2+ bars
about as often); it writes both fighters' meter (P1 + P2 info + 0x28C) once a
period, the bot's from the bot's table (12-15: only the bot's with opp=False,
train.py --partner on); nothing before the first period;
train.py refuses it online.
    python tools/test_meter_match.py"""
import json
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.meter_match import MeterMatch  # noqa: E402
from mkx.state import GI_PLAYERS, INFO_METER  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  {detail}"))


GI, INFO = 0x1000, {0: 0x5000, 1: 0x6000}


class P:
    pid = 1

    def ptr(self, addr):
        return INFO[(addr - GI - GI_PLAYERS) // 8]


class R:
    p = P()

    def game_info(self):
        return GI


writes = []
table = json.loads((ROOT / "data" / "online_meter.json").read_text())
mm = MeterMatch(R(), me=0, period=10.0, write=lambda a, d: writes.append((a, struct.unpack("<f", d)[0])) or True,
                table=table, seed=3)
# draws match the table
N = 20000
for who in ("bot", "opp"):
    d = [mm.draw(who) for _ in range(N)]
    full = sum(v >= 1.0 for v in d) / N
    two = sum(v >= 0.7 for v in d) / N
    want_full, want_two = table[who][-1], sum(table[who][14:])
    check(f"{who}: full meter {full:.3f} ~ table {want_full:.3f}", abs(full - want_full) < 0.015)
    check(f"{who}: 0.7+ {two:.3f} ~ table {want_two:.3f}", abs(two - want_two) < 0.015)
    check(f"{who}: all draws in 0..1", all(0.0 <= v <= 1.0 for v in d))
# cadence
mm.rng.seed(5)
f0 = 1000
first = mm.step(f0)
check("nothing on the first call (it picks a random start within a period)", not first and not writes)
start = mm.next_at
check("the start is within one period", f0 <= start < f0 + 600, start)
fired = [f for f in range(f0, f0 + 3000, 7) if mm.step(f)]
per = {a: sum(1 for x, _ in writes if x == a) for a in (INFO[0] + INFO_METER, INFO[1] + INFO_METER)}
check("then each fighter once a period (600 frames, 4-5 each in 3000)", all(n in (4, 5) for n in per.values()), per)
# own periods: the bot (me=0) every 12 s, the enemy every 3 s
w4 = []
mm4 = MeterMatch(R(), me=0, period=12.0, opp_period=3.0, write=lambda a, d: w4.append(a) or True, table=table, seed=4)
for f in range(0, 36000, 5):
    mm4.step(f)
nb, no = w4.count(INFO[0] + INFO_METER), w4.count(INFO[1] + INFO_METER)
check(f"own periods: the bot {nb} writes in 600 s (~50), the enemy {no} (~200)", 48 <= nb <= 51 and 197 <= no <= 201,
      (nb, no))
# the bot's own table for the bot: me=1 swaps them
w2 = []
mm2 = MeterMatch(R(), me=1, period=1.0, write=lambda a, d: w2.append(a) or True,
                 table={"bot": [0.0] * 20 + [1.0], "opp": [1.0] + [0.0] * 20}, seed=1)
vals = {}
mm2.write = lambda a, d: vals.__setitem__(a, struct.unpack("<f", d)[0]) or True
mm2.step(0)
mm2.step(max(mm2.due.values()))       # both fighters due
check("me=1: P2 (the bot) gets the bot's table (full), P1 the enemy's (empty bin)",
      vals.get(INFO[1] + INFO_METER) == 1.0 and vals.get(INFO[0] + INFO_METER, 1) < 0.05, vals)
# a due write waits out a combo, then lands on the next quiet decision
from types import SimpleNamespace as NS  # noqa: E402
w3 = []
mm3 = MeterMatch(R(), me=0, period=1.0, write=lambda a, d: w3.append(a) or True, table=table, seed=2)
mm3.step(0)
due = mm3.next_at
check("due but busy: no write, still due", not mm3.step(due, busy=True) and not w3 and mm3.next_at == due
      and mm3.deferred == 1)
check("busy again: still waits", not mm3.step(due + 5, busy=True) and not w3 and mm3.deferred == 2)
check("first quiet decision writes what was due, next period counts from there",
      mm3.step(due + 9) and len(w3) >= 1 and min(mm3.due.values()) <= due + 9 + 60
      and all(v > due + 9 - 60 for v in mm3.due.values()), (w3, mm3.due))
fighter = lambda act: NS(action=act)
neutral = NS(p1=fighter(0x0001), p2=fighter(0x2004))
check("busy(): neutral, no hit sequence -> quiet", not MeterMatch.busy(neutral, 0.0))
check("busy(): the bot losing life to a hit sequence", MeterMatch.busy(neutral, 0.05))
check("busy(): the enemy in a hit reaction (0x46xx)", MeterMatch.busy(NS(p1=fighter(1), p2=fighter(0x4601)), 0.0))
check("busy(): the bot in a hit reaction (0x42xx)", MeterMatch.busy(NS(p1=fighter(0x4203), p2=fighter(1)), 0.0))
check("busy(): an X-ray (0x14201 on both)", MeterMatch.busy(NS(p1=fighter(0x14201), p2=fighter(0x14201)), 0.0))
# 12-06: what went in is kept for Env.patch_meter (the next pick is made from the row read before the write)
vals5 = {}
mm5 = MeterMatch(R(), me=0, period=1.0, write=lambda a, d: vals5.__setitem__(a, struct.unpack("<f", d)[0]) or True,
                 table=table, seed=4)
mm5.step(0)
mm5.step(max(mm5.due.values()))
check("written: both fighters' writes by player index, the values written",
      set(mm5.written) == {0, 1} and mm5.written[0] == vals5[INFO[0] + INFO_METER]
      and mm5.written[1] == vals5[INFO[1] + INFO_METER], (mm5.written, vals5))
mm6 = MeterMatch(R(), me=0, period=1.0, write=lambda a, d: a != INFO[1] + INFO_METER, table=table, seed=4)
mm6.step(0)
ok6 = mm6.step(max(mm6.due.values()))
check("written: a write that failed is left out (and the step reports the failure)",
      set(mm6.written) == {0} and not ok6 and mm6.fails == 1, (mm6.written, ok6, mm6.fails))
# 12-15: opp=False (train.py --partner on): the bot's own meter only, never the enemy's (a learning P2)
w7 = []
mm7 = MeterMatch(R(), me=0, period=12.0, opp_period=3.0, write=lambda a, d: w7.append(a) or True, table=table, seed=4,
                 opp=False)
for f in range(0, 36000, 5):
    mm7.step(f)
nb7, no7 = w7.count(INFO[0] + INFO_METER), w7.count(INFO[1] + INFO_METER)
check(f"opp=False: the bot {nb7} writes in 600 s (~50), the enemy none ({no7})", 48 <= nb7 <= 51 and no7 == 0,
      (nb7, no7))
w8 = []
mm8 = MeterMatch(R(), me=1, period=1.0, write=lambda a, d: w8.append(a) or True, table=table, seed=1, opp=False)
for f in range(0, 3600, 3):
    mm8.step(f)
check("opp=False, me=1: only P2's (the bot's) meter", bool(w8) and set(w8) == {INFO[1] + INFO_METER}, set(w8))
check("opp=False: written holds the bot's index only", set(mm8.written) <= {1}, mm8.written)
# train.py refuses it online
r = subprocess.run([sys.executable, str(ROOT / "train.py"), "--online", "--meter-match", "20"],
                   capture_output=True, text=True, timeout=120)
check("train.py --online --meter-match refuses", r.returncode != 0 and "training copies only" in (r.stdout + r.stderr),
      (r.returncode, (r.stdout + r.stderr)[-200:]))
print()
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
