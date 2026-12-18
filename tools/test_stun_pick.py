"""Checks for the stun pick (12-12: Env.stun_pick, train.py --stun-pick) with fake game states: no game needed.

    "C:\\Program Files\\Python312\\python.exe" tools/test_stun_pick.py
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
_sys.argv = [_sys.argv[0]]

import numpy as np  # noqa: E402
from mkx import attack_props as ap, movedata  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.punish_table import PunishTable  # noqa: E402
from mkx.sensory import RESULT_BLOCKED, AttackProps, Recovery  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


SC, SO = "char_scorpion_a", "char_sonya_a"
MACROS = action_set(SC, "Hellfire")
BY = {m.name: m for m in MACROS}
IDX = {m.name: i for i, m in enumerate(MACROS)}
TABLE = PunishTable("char_scorpion_m", "Hellfire", MACROS)
F = 560                                           # the bot's first free frame


def fighter(action=0x0000, y=0.0, move_hash=0, name=SC, phase=0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0, action=action, flags=0,
                   phase=phase, move_hash=move_hash)


class Script:
    """He attacks on frame `start` (a real move of his, hash `h`); the bot blocks on `contact`+1 .. F-1 (0x4A00),
    then stands in its guard (0x0A01)."""

    def __init__(self, h, start, contact, his_free, gap=100.0, then=None, then_at=None):
        self.h, self.start, self.contact, self.his_free = h, start, contact, his_free
        self.gap, self.then, self.then_at = gap, then, then_at
        self.f = start - 2

    def who(self, f):
        me = fighter(action=0x4A00 if self.contact < f < F else 0x0A01)
        if self.then is not None and f >= self.then_at:
            return me, fighter(0x5200, self.gap, self.then, SO, 1)
        if self.start <= f < self.his_free:
            return me, fighter(0x5200, self.gap, self.h, SO, 3 if f > self.contact else 1)
        return me, fighter(y=self.gap, name=SO)

    def frame(self):
        if self.f > F + 400:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        me, opp = self.who(self.f)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=opp)

    def trait(self, idx):
        return "trait_sonya1"


class RecPad:
    kind = "test"

    def __init__(self, script):
        self.script, self.sets = script, []

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((self.script.f, int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


class Rec:
    def __init__(self, key, started, contact, vblock):
        self.key, self.started, self.contact, self.vblock = key, started, contact, vblock

    def recovery(self, idx, now):
        if idx != 1:
            return None
        p = AttackProps(key=1, start=0, end=0, miss=0, hit=0, block=0, victim_hit=0, victim_block=self.vblock,
                        damage=0.0, block_damage=0.0, block_req=0, reach=0.0)
        return Recovery(move=self.key, started=self.started, props=p, reached=RESULT_BLOCKED, since=now - self.started,
                        left=None, reached_tick=self.contact)


def find(lo, hi):
    """A Sonya move with a plain game row and a window of lo..hi when it touches on its first active frame."""
    for h, e in sorted(movedata._hashes(SO).items()):
        if not str(e.get("func", "")).startswith("attack"):
            continue
        r = ap.row(SO, "trait_sonya1", h)
        if (r is not None and ap.measured(SO, "trait_sonya1", h) is None and r.block > 0 and r.victim_block > 14
                and lo <= r.block - r.start - r.victim_block <= hi):
            return h, r
    raise SystemExit(f"no Sonya move with a window of {lo}..{hi}")


def setup(h, r, on=True, gap=100.0, then=None, then_at=None, delay=0):
    contact = F - r.victim_block
    start = contact - r.start
    sc = Script(h, start, contact, start + r.block, gap, then, then_at)
    env = Env(sc, RecPad(sc), net_delay=3, n_actions=len(MACROS), extra_features=True, reaction_delay=delay)
    env.sync()
    while env.state.frame < contact + 2:
        env.next_frame()
    env._dir_events, env._prev_d = [(env._mono - 60, int(Dir.DOWN))], int(Dir.DOWN)
    env._sensory = Rec(int(ap.fold(h), 16), start, contact, r.victim_block)
    env.punishers, env.whiff_punishers = [], []
    env.punish_exact, env.punish_table = True, TABLE
    env.stun_pick = on
    env.pad.sets.clear()
    return env


def press(env, btn, since=0):
    """The frame the first set with exactly these buttons was made (from frame `since` on)."""
    return next((x[0] for x in env.pad.sets if x[2] == int(btn) and x[0] >= since), None)


h3, r3 = find(2, 4)
w3 = r3.block - r3.start - r3.victim_block
print(f"his move: window {w3}, blockstun {r3.victim_block}")

# the pick is made 10 rows before the bot is free, from the view of its free row -------------------------------------
for delay in (0, 3):
    e = setup(h3, r3, delay=delay)
    out = e.run(BY["block"], IDX["block"])
    pend = e._pick_pending
    check(f"[delay {delay}] the block pick ends {Env.STUN_PICK_LEAD} rows before the bot is free",
          pend is not None and e.state.frame == F - Env.STUN_PICK_LEAD and pend["left"] == Env.STUN_PICK_LEAD,
          f"frame {e.state.frame}, pending {pend}")
    check(f"[delay {delay}] the window is his move's", pend is not None and pend["window"] == w3, str(pend))
    v = e.obs()
    base = setup(h3, r3, on=False, delay=delay)
    base.run(BY["block"], IDX["block"])
    n = base.obs()
    check(f"[delay {delay}] off: the pick is made on the free row (as before)", base.state.frame == F and base._pick_pending is None,
          f"frame {base.state.frame}")
    diff = np.flatnonzero(~np.isclose(v, n))
    check(f"[delay {delay}] its view is the one the bot gets on the free row", len(diff) == 0,
          f"{len(diff)} values differ: {[(int(i), float(v[i]), float(n[i])) for i in diff[:6]]}")
    check(f"[delay {delay}] the true view is unchanged while it is made", not np.allclose(e.feat.obs(IDX['block']), v))

    # a normal: its press lands on free + 1 -----------------------------------------------------------------------
    e.run(BY["1"], IDX["1"])
    p = press(e, Btn.FP)
    check(f"[delay {delay}] the 1 is set on F-3 (lands on free + 1 with the 3-row delay)", p == F - 3, f"set on {p}, free {F}")
    held = [x for x in e.pad.sets if x[0] < F - 5]
    rel = [x for x in e.pad.sets if F - 5 <= x[0] < F - 3]
    check(f"[delay {delay}] block held until then, let go the 2 rows before",
          held and all(x[2] & int(Btn.BLOCK) for x in held) and rel and all(not x[2] & int(Btn.BLOCK) for x in rel),
          f"{held[-2:]} {rel}")
    check(f"[delay {delay}] counted", e.stun_pick_tries == 1 and e.stun_picks == 1 and e.last_stun_pick == "1"
          and e.stun_pick_log[-1][-1] == "1", f"{e.stun_pick_tries} {e.stun_picks} {e.stun_pick_log[-1:]}")
    base.run(BY["1"], IDX["1"])
    pb = press(base, Btn.FP)
    check(f"[delay {delay}] as before the same 1 was set 5 rows later", pb is not None and p is not None and pb - p == 5,
          f"before {pb}, now {p}")

# a special: its motion goes in from the stun, its button on F-3 ------------------------------------------------------
e = setup(h3, r3)
e.run(BY["block"], IDX["block"])
e.run(BY["spear"], IDX["spear"])
p = press(e, Btn.FP)
mot = [x for x in e.pad.sets if F - 7 <= x[0] < F - 3]
check("spear: its button is set on F-3", p == F - 3, f"set on {p}")
check("spear: b, b, f, f on the 4 rows before, block let go", len(mot) == 4 and not any(x[2] & int(Btn.BLOCK) for x in mot)
      and [x[1] for x in mot][:2] == [int(Dir.LEFT)] * 2 and [x[1] for x in mot][2:] == [int(Dir.RIGHT)] * 2, str(mot))
check("spear: block held before the motion", all(x[2] & int(Btn.BLOCK) for x in e.pad.sets if x[0] < F - 7))

# a move that is not pressed from the stun waits for the free row ----------------------------------------------------
e = setup(h3, r3)
e.run(BY["block"], IDX["block"])
e.run(BY["walk_f"], IDX["walk_f"])
first_free = next((x for x in e.pad.sets if not x[2] & int(Btn.BLOCK)), None)
check("walk forward: block held through the stun, the walk from the free row", first_free is not None
      and first_free[0] >= F and first_free[1] == int(Dir.RIGHT), str(first_free))
check("walk forward: counted as waited", e.stun_pick_waits == 1 and e.stun_picks == 0, str(e.stun_pick_log[-1:]))
for name in ("jump", "dash_f", "xray", "throw", "block", "crouch", "wait", "run"):
    check(f"{name}: not pressed from the stun", not e._stun_early(BY[name]))
for name in ("1", "d1", "b1", "f4", "2,1~aura", "R_aura_b12", "spear", "teleport", "takedown", "hellfire"):
    check(f"{name}: pressed from the stun", e._stun_early(BY[name]))

# he goes on into another move after the pick: called off, the bot blocks on -----------------------------------------
h12, r12 = find(13, 14)
for delay, at in ((0, F - 7), (3, F - 10)):
    e = setup(h3, r3, then=h12, then_at=at, delay=delay)
    e.run(BY["block"], IDX["block"])
    picked = e._pick_pending is not None
    e.run(BY["1"], IDX["1"])
    check(f"[delay {delay}] he goes on on F{at - F}: called off, no 1, block held", picked and e.stun_pick_aborts == 1
          and press(e, Btn.FP) is None and all(x[2] & int(Btn.BLOCK) for x in e.pad.sets if x[0] < F),
          f"picked {picked}, aborts {e.stun_pick_aborts}, log {e.stun_pick_log[-1:]}")
e = setup(h3, r3, then=h12, then_at=F - 14)
e.run(BY["block"], IDX["block"])
check("he went on before the pick's row: no stun pick", e.stun_pick_tries == 0 and e._pick_pending is None)

# no stun pick when he is plus, or when a punish fits ------------------------------------------------------------------
hm, rm = find(-4, -1)
e = setup(hm, rm)
e.run(BY["block"], IDX["block"])
check("he is plus: no stun pick, the pick on the free row", e.stun_pick_tries == 0 and e.state.frame >= F,
      f"frame {e.state.frame}")
h8, r8 = find(8, 8)
e = setup(h8, r8)
e.run(BY["block"], IDX["block"])
check("-8: the exact punish goes, no stun pick", e.exact_punishes == 1 and e.stun_pick_tries == 0,
      f"{e.last_punish} {e.stun_pick_tries}")
e = setup(h3, r3, on=False)
e.run(BY["block"], IDX["block"])
check("off by default", not Env.stun_pick and e.stun_pick_tries == 0)

# a meter write between the decisions reaches the pick's view --------------------------------------------------------
e = setup(h3, r3)
e.run(BY["block"], IDX["block"])
e.patch_meter({0: 0.5})
check("a meter write reaches the pick's view", abs(float(e.obs()[2]) - 0.5) < 1e-6, str(e.obs()[2]))

# the A/B (--stun-pick ab): one coin per blockstun; tails holds the pick back and the stun runs as before ------------
class Coin:
    def __init__(self, v):
        self.v, self.n = v, 0

    def random(self):
        self.n += 1
        return self.v


for v, on in ((0.9, False), (0.1, True)):
    e = setup(h3, r3)
    e.stun_pick_ab, e._pick_rng = True, Coin(v)
    e.run(BY["block"], IDX["block"])
    e.run(BY["1"], IDX["1"])
    p = press(e, Btn.FP)
    side = "heads" if on else "tails"
    check(f"A/B {side}: one coin for the blockstun", e._pick_rng.n == 1, f"{e._pick_rng.n} coins")
    if on:
        check("A/B heads: the pick is made early, the 1 set on F-3", e.stun_pick_tries == 1 and p == F - 3
              and e.stun_pick_held == 0, f"tries {e.stun_pick_tries}, set on {p}")
    else:
        check("A/B tails: held back, the 1 set as before (F+2)", e.stun_pick_tries == 0 and e.stun_pick_held == 1
              and p == F + 2, f"tries {e.stun_pick_tries}, held {e.stun_pick_held}, set on {p}")
        check("A/B tails: noted once", [x[-1] for x in e.stun_pick_log] == ["held back (A/B)"]
              and e.stun_pick_log[0][2] == Env.STUN_PICK_LEAD, str(e.stun_pick_log))
e = setup(h3, r3)
e.stun_pick_ab, e._pick_rng = True, Coin(0.9)
e.run(BY["block"], IDX["block"])
e2 = setup(h3, r3)
e2.stun_pick_ab, e2._pick_rng = True, Coin(0.9)
for _ in range(3):
    e2.run(BY["block"], IDX["block"])
check("A/B tails: block picks through the stun draw no new coin", e2._pick_rng.n == 1 and e2.stun_pick_held == 1,
      f"{e2._pick_rng.n} coins, held {e2.stun_pick_held}")

print("\nALL OK" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
