"""Checks for the start-from-mid-range rule (12-18, PolicyBot.NEUTRAL_START, Env quiet spells, train.py
--neutral-start) with fake game states. No virtual pad is made (vgamepad kept out of the import), so it is safe while
his game is up.

    python tools/test_neutral_start.py

  - quiet = both free on the ground, nothing of his flying; counted from the frame it began
  - after NS_AFTER quiet frames at 150-300 apart: only the openers whose first hit reaches; none reaches: walk in
  - under 150: the openers too; from 300 out to full screen: walk in (12-18 night)
  - his attack, his jump, his dash, a projectile of his, the bot's own attack: not quiet / no rule
  - the coin: drawn once per spell, logged once (frame, 1 mid / 2 far, on), the same answer after; off = no rule
  - the whole allowed() chain keeps the narrowing
"""
import os as _os
import random as _random
import sys as _sys

_sys.modules["vgamepad"] = None
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx.actions import action_set, move_reach  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, LK = "char_scorpion_a", "char_liukang_e"


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def F(name, y=0.0, action=0x0000, flags=0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0, action=action, flags=flags,
                   phase=0, move_hash=0, block_req=0, can_block=True)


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


def spot_of(gap=200.0, his=lambda f: (0x0000, 0), mine=lambda f: 0x0000):
    def spot(f):
        a, fl = his(f)
        return F(SC, 0.0, mine(f)), F(LK, gap, a, fl)
    return spot


def run(frames, share=1.0, seed=None, **kw):
    env = Env(Script(spot_of(**kw)), RecPad())
    env.NS_TRACK, env.NS_SHARE = True, share
    if seed is not None:
        env._ns_rng = _random.Random(seed)
    env.sync()
    for _ in range(frames):
        env.next_frame()
    return env


macros = action_set(SC, "Hellfire")
reach = move_reach(SC, "Hellfire", macros)
idx = {m.name: i for i, m in enumerate(macros)}


def new_bot(on=True):
    b = PolicyBot(macros, policy=None, epsilon=1.0, reach=reach)
    b.NEUTRAL_START = on
    return b


def names(ok):
    return sorted(m.name for m, k in zip(macros, ok) if k) if ok is not None else None


OPEN_ALL = sorted(n for n in PolicyBot.NS_OPENERS if n in idx)
TWO = {"2", "2,1", "2,1,4", "2,1~fbc", "2,1~aura", "2,1,4~tele", "2,1~spear"}
WALK = sorted(PolicyBot.NS_APPROACH)

# quiet counting
e = run(60)
check("both standing 60 frames: quiet about 60", 55 <= e.quiet_frames() <= 61, e.quiet_frames())
e = run(60, his=lambda f: (0x2010, 0) if f < 510 else (0x0000, 0))
check("his dash until 510: quiet counted from then", 15 <= e.quiet_frames() <= 22, e.quiet_frames())
e = run(60, his=lambda f: (0x5200, 0))
check("him attacking: not quiet", e.quiet_frames() == 0)
e = run(60, his=lambda f: (0x0000, 8))
check("him in the air: not quiet", e.quiet_frames() == 0)
e = run(60, mine=lambda f: 0x5200)
check("the bot attacking: not quiet", e.quiet_frames() == 0)
e = run(60, his=lambda f: (0x2000, 0))
check("him walking: quiet", e.quiet_frames() >= 55, e.quiet_frames())
e = run(60, his=lambda f: (0x0B00, 0))
check("him crouch-blocking: quiet", e.quiet_frames() >= 55, e.quiet_frames())
e = run(60)
e.projectile_guard, e._proj_left = True, 10
e._track_quiet(*e.fighters(e.feat.delayed()))
check("a projectile of his out: not quiet", e.quiet_frames() == 0)

# the mask by distance
b = new_bot()
e = run(60, gap=200.0)
ok = b.neutral_start_mask(e)
check("200 apart, quiet 60: every opener, nothing else", names(ok) == OPEN_ALL, names(ok))
e = run(60, gap=250.0)
ok = b.neutral_start_mask(e)
check("250 apart: the 2 strings out (first hit 180 + 40), the rest in",
      ok is not None and not any(ok[idx[n]] for n in TWO if n in idx)
      and all(ok[idx[n]] for n in ("b4", "b3", "b+3,2", "b+3,2,f+2", "f2")), names(ok))
e = run(60, gap=285.0)
ok = b.neutral_start_mask(e)
check("285 apart: no first hit reaches, walk in", names(ok) == WALK, names(ok))
e = run(60, gap=400.0)
ok = b.neutral_start_mask(e)
check("400 apart: walk in", names(ok) == WALK, names(ok))
check("counters: mid 2, far 2 so far", (b.neutral_start_mid, b.neutral_start_far) == (2, 2),
      (b.neutral_start_mid, b.neutral_start_far))
e = run(60, gap=100.0)
ok = b.neutral_start_mask(e)
check("100 apart: every opener (the close band, 12-18 night)", names(ok) == OPEN_ALL, names(ok))
for gap in (520.0, 800.0):
    e = run(60, gap=gap)
    ok = b.neutral_start_mask(e)
    check(f"{gap:.0f} apart: walk in (the far band to full screen)", names(ok) == WALK, names(ok))
_src = open(_os.path.join(_ROOT, "train.py"), encoding="utf-8").read()
check("train.py: on in every spell online / takeover, 12 quiet frames by default",
      '_ns = "on" if (args.online or args.takeover) else "off"' in _src
      and '"--neutral-start-after", type=int, default=12' in _src)
e = run(25, gap=200.0)
check("quiet only ~25 frames: no rule yet", b.neutral_start_mask(e) is None, e.quiet_frames())
e = run(60, gap=200.0, his=lambda f: (0x5200, 0) if f >= 525 else (0x0000, 0))
check("his attack starts: no rule", b.neutral_start_mask(e) is None)
b_off = new_bot(on=False)
e = run(60, gap=200.0)
check("rule off: no rule, nothing logged", b_off.neutral_start_mask(e) is None and e.ns_seen == 0)

# the coin
seed_off = next(s for s in range(100) if _random.Random(s).random() >= 0.5)
seed_on = next(s for s in range(100) if _random.Random(s).random() < 0.5)
e = run(60, gap=200.0, share=0.5, seed=seed_off)
r1, r2 = b.neutral_start_mask(e), b.neutral_start_mask(e)
check("coin off: no rule, asked twice", r1 is None and r2 is None)
check("coin off: logged once (frame, 1 mid, 0)", e.ns_seen == 1 and len(e.ns_log) == 1 and e.ns_log[0][1:] == (1, 0),
      e.ns_log)
e = run(60, gap=400.0, share=0.5, seed=seed_on)
r1, r2 = b.neutral_start_mask(e), b.neutral_start_mask(e)
check("coin on, far: walk in both times, logged once (2 far, 1)", names(r1) == WALK and names(r2) == WALK
      and e.ns_seen == 1 and e.ns_log[0][1:] == (2, 1), e.ns_log)
e = run(60, gap=200.0, share=0.5, seed=seed_on, his=lambda f: (0x5200, 0) if 540 <= f < 545 else (0x0000, 0))
check("a spell before his attack is not logged unless asked", e.ns_seen == 0)
b.neutral_start_mask(e)
check("the next spell gets its own coin when asked", e.ns_seen == 1 and e.ns_log[0][0] == e._state.frame, e.ns_log)

# the whole chain
b = new_bot()
e = run(60, gap=200.0)
ok = b.allowed(e)
check("allowed(): only openers at 200 (the other rules as default)", ok is not None and set(names(ok)) <= set(OPEN_ALL)
      and len(names(ok)) >= 5, names(ok))
e = run(60, gap=400.0)
ok = b.allowed(e)
check("allowed(): only walking in at 400", ok is not None and set(names(ok)) <= set(WALK) and len(names(ok)) >= 1,
      names(ok))
e = run(20, gap=200.0)
ok = b.allowed(e)
check("allowed(): before the wait, blocks and waits still allowed", ok is None or (ok[idx["block"]] and ok[idx["wait"]]),
      names(ok))

print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
