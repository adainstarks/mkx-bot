"""Checks for the far-teleport stop (12-18, Env.FAR_TELE_STOP, train.py --far-tele-stop) with fake game states. No
virtual pad is made (vgamepad kept out of the import), so it is safe while his game is up.

    python tools/test_far_tele.py

  - a teleport the bot begins 400 away that he blocks counts as blocked, one he is hit by as a hit, one 150 away not
  - two blocked in the match: far_tele_off(), whatever the hits; a new match (far_tele_new_match) starts the count again
  - a teleport begun while he is in blockstun or hitstun is not watched (the replay's 'him free or attacking')
  - with it off, the net's teleport picks 250+ away are masked (PolicyBot.tele_table_mask), not under 250
"""
import os as _os
import sys as _sys

_sys.modules["vgamepad"] = None
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx import movedata  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

Env.FAR_TELE_STOP = True              # off by default; the checks are of the rule itself
FAILS = []
SC, LK = "char_scorpion_a", "char_liukang_e"
TELE = next(int(k) for k, e in movedata._hashes(SC).items() if e.get("func") == "pFuncTeleport")


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def F(name, y=0.0, action=0x0000, h=0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0, action=action, flags=0,
                   phase=1 if h else 0, move_hash=h, block_req=0, can_block=True)


class Script:
    def __init__(self, spot, n=2000):
        self.f, self.end, self.spot = 470, 500 + n, spot

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def trait(self, side):
        return "trait_liukang3"

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        me, op = self.spot(self.f)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=op)


class RecPad:
    kind = "test"

    def __init__(self):
        self.sets = []

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


def script(events, gap=400.0, his_from=0x0000):
    """events: [(frame the bot's teleport begins, his answer 'blocked' / 'hit' / None)]"""
    def spot(f):
        me_h, his = 0, 0x0000
        for t0, ans in events:
            if his_from and t0 - 3 <= f < t0 + 3:
                his = his_from
            if t0 <= f < t0 + 30:
                me_h = TELE
            if ans and t0 + 20 <= f < t0 + 26:
                his = 0x4A00 if ans == "blocked" else 0x4600
            if ans == "blip" and t0 + 20 <= f < t0 + 26:
                his = 0x4600 if f == t0 + 20 else 0x4A00      # one 0x46 frame, then blockstun: a block
        return F(SC, 0.0, 0x5200 if me_h else 0x0000, me_h), F(LK, gap, his)
    return spot


def run(events, gap=400.0, upto=None, his_from=0x0000):
    env = Env(Script(script(events, gap, his_from)), RecPad())
    env.sync()
    for _ in range((upto or (max(t for t, _ in events) + 80)) - 471):
        env.next_frame()
    return env


e = run([(520, "blocked")])
check("one far teleport he blocks: seen 1, blocked 1", (e.far_tele_seen, e.far_tele_blocked, e.far_tele_hits) == (1, 1, 0),
      (e.far_tele_seen, e.far_tele_blocked, e.far_tele_hits))
check("one blocked: still allowed", not e.far_tele_off())
e = run([(520, "blocked"), (700, "blocked")])
check("two blocked: far teleports off", e.far_tele_off(), (e.far_tele_blocked, e.far_tele_hits))
e = run([(520, "hit"), (700, "blocked"), (900, "hit"), (1100, "blocked"), (1300, "hit")])
check("two blocked, three hit: off (hits do not matter)", e.far_tele_off() and e.far_tele_hits == 3,
      (e.far_tele_blocked, e.far_tele_hits))
e = run([(520, "blocked"), (700, "blocked")])
e.far_tele_new_match()
check("new match: allowed again, the run's counts kept", not e.far_tele_off() and e.far_tele_blocked == 2)
e = run([(520, "blocked"), (700, "blocked")], his_from=0x4A00)
check("begun while he is in blockstun: not watched", e.far_tele_seen == 0 and not e.far_tele_off(), e.far_tele_seen)
e = run([(520, "blocked"), (700, "blocked")], gap=150.0)
check("150 away: not a far teleport", e.far_tele_seen == 0 and not e.far_tele_off(), e.far_tele_seen)
e = run([(520, "blip"), (700, "blip")])
check("a chip blip (one 0x46 frame, then blockstun) counts as blocked", (e.far_tele_blocked, e.far_tele_hits) == (2, 0)
      and e.far_tele_off(), (e.far_tele_blocked, e.far_tele_hits))
e = run([(520, None)])
check("no answer in 50 frames: neither", (e.far_tele_seen, e.far_tele_blocked, e.far_tele_hits) == (1, 0, 0))
e = run([(520, "blocked"), (700, "blocked")])
e.FAR_TELE_STOP = False
check("rule off: never off", not e.far_tele_off())

# the net's picks
macros = action_set(SC, "Hellfire")
bot = PolicyBot(macros, policy=None, epsilon=1.0)
bot.TELE_TABLE = True
idx = {m.name: i for i, m in enumerate(macros)}
e = run([(520, "blocked"), (700, "blocked")])
ok = bot.tele_table_mask(e)
check("off, 400 away: teleport, R_tele, ex_teleport masked, the rest allowed",
      ok is not None and not any(ok[idx[n]] for n in ("teleport", "R_tele", "ex_teleport") if n in idx)
      and ok[idx["2,1"]] and bot.far_tele_masks == 1, None if ok is None else int((~ok).sum()))
e2 = run([(520, "blocked"), (700, "blocked")], gap=150.0)
e2._ftm_b = 2
check("off but 150 away: no mask", bot.tele_table_mask(e2) is None)
e3 = run([(520, "blocked")])
check("on (one blocked), 400 away, him idle: no mask", bot.tele_table_mask(e3) is None)

print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
