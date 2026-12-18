"""Checks for the exact punish (12-11: mkx/attack_props.py, mkx/punish_table.py, Env._punish_exact, train.py
--punish-exact) with fake game states: no game needed.

    "C:\\Program Files\\Python312\\python.exe" tools/test_punish_exact.py
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_sys.path.insert(0, _os.path.join(_ROOT, "tools"))
_os.chdir(_ROOT)
_sys.argv = [_sys.argv[0]]

from mkx import attack_props as ap, movedata  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.env import Env, NoFight  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.punish_table import MIN_TOUCH, PunishTable, touch  # noqa: E402
from mkx.sensory import RESULT_BLOCKED, RESULT_HIT, AttackProps, Recovery  # noqa: E402
from mkx.state import FLAG_AIRBORNE, Fighter, GameState  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


SC, SO, SZ = "char_scorpion_a", "char_sonya_a", "char_subzero_a"
MACROS = action_set(SC, "Hellfire")
BY = {m.name: m for m in MACROS}
TABLE = PunishTable("char_scorpion_m", "Hellfire", MACROS)
F = 560                                           # the bot's first free frame


# the attack table --------------------------------------------------------------------------------------------------
check("the key of a shown move hash is the game's own", ap.fold(0x1E2C3D61) == "ddfa2", ap.fold(0x1E2C3D61))
r = ap.row(SZ, "trait_subzero3", 0x1E2C3D61)
check("Sub-Zero's f+4 as the live record has it (12-11: 11, 13, 51, 52, 55, 41)",
      r is not None and (r.start, r.end, r.miss, r.hit, r.block, r.victim_block) == (11, 13, 51, 52, 55, 41), str(r))
slide = next(h for h, e in movedata._hashes(SZ).items() if e.get("func") == "BlockSlide")
check("a blocked slide has a rule (none in the move table)",
      ap.free_after_block(SZ, "trait_subzero3", slide, 100, 100) == (142, "contact"),
      str(ap.free_after_block(SZ, "trait_subzero3", slide, 100, 100)))
check("no hash, no rule", ap.free_after_block(SZ, "trait_subzero3", 0, 100, 100) is None and ap.row(SZ, None, 0) is None)
n_rows = sum(len(t) for c in ap._tables()[0].values() for t in c.values())
check("every character is in the table", len(ap._tables()[0]) >= 38 and n_rows > 3500, f"{len(ap._tables()[0])}, {n_rows}")
multi = [(h, e) for h, e in movedata._hashes(SO).items() if str(e.get("func", "")).startswith("attack")
         and (ap.measured(SO, "trait_sonya1", h) or {}).get("last")]
check("a move that hits more than once: its first hit is not its last",
      bool(multi) and ap.more_hits(SO, "trait_sonya1", multi[0][0], 0)
      and not ap.more_hits(SO, "trait_sonya1", multi[0][0], 300), str(len(multi)))


# the choice --------------------------------------------------------------------------------------------------------
def pick(w, gap, **kw):
    o = TABLE.ranked(w, gap, **kw)
    return o[0][1] if o else None


check("the table has the openers", {"3", "4", "b4", "R_aura_b12_tight", "takedown"} <= {o.name for o, *_ in TABLE.options})
check("-7: only the crouching jab touches in time", pick(7, 100).name == "d1")
check("-8 close: the 3 that goes into the spear", pick(8, 110).name == "3")
check("-6: nothing", pick(6, 100) is None)
check("-11 at 228: a low kick reaches, the 3 does not come in time", pick(11, 228).name in ("b4", "d4"))
check("-12 close: the 4, b+1,2 would only just be in time", pick(12, 120).name == "4")
check("-13 close: b+1,2 into the aura", pick(13, 120).move == "attack1away")
check("-13 at 270: the takedown", pick(13, 270).name == "takedown")
check("-30 at 330: the spear", pick(30, 330).move == "pFuncSpear")
check("nothing reaches 450 at -20", pick(20, 450) is None)
for w in range(5, 40):
    for g in range(60, 460, 10):
        for o in TABLE.ranked(w, g):
            if o[3] + 1 > w - 1 or o[4] < MIN_TOUCH:
                check("an option that is late or short got through", False, f"{w} {g} {o[1].name}")
jc = next(h for h, e_ in movedata._hashes("char_johnnycage_a").items() if e_.get("func") == "attack3down")
check("a recovery that leans away (Johnny Cage's d+3): no 3 that comes three rows later than usual",
      pick(9, 160, crouching=True).name == "3"
      and pick(9, 160, crouching=True, his=("char_johnnycage_a", jc)).name != "3",
      str(pick(9, 160, crouching=True, his=("char_johnnycage_a", jc))))
air = TABLE.ranked(39, 90, land=22)
check("he comes down 22 rows after the bot is free: the first hit comes after that", air and all(
      o[5] + o[3] >= 23 for o in air) and air[0][1].name == "R_aura_b12_tight", str(air[0][1:2]))
check("he comes down too late for anything", not TABLE.ranked(23, 90, land=22))
check("a low life ends the round with the surest hit, not the biggest route",
      pick(12, 170, life=.04).hit >= 4.0, pick(12, 170, life=.04).name)
check("a move that highs pass over: no highs", not pick(9, 110, highs=.05).high, str(pick(9, 110, highs=.05)))
check("without the aura: no aura-only route", not pick(12, 120, aura=False).name.startswith("R_aura"))
check("the share falls with the gap and ends", touch([[100, 1.0], [110, .5]], 90) == 1.0
      and abs(touch([[100, 1.0], [110, .5]], 105) - .75) < 1e-9 and touch([[100, 1.0], [110, .5]], 125) == 0.0)


# the reflex --------------------------------------------------------------------------------------------------------
def fighter(action=0x0000, y=0.0, move_hash=0, name=SC, phase=0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0, action=action, flags=0,
                   phase=phase, move_hash=move_hash)


class Script:
    """He attacks on frame `start` (a real move of his, hash `h`); the bot blocks on `contact`+1 .. F-1."""

    def __init__(self, h, name, start, contact, his_free, gap=100.0, then=None, then_at=None):
        self.h, self.name, self.start, self.contact, self.his_free = h, name, start, contact, his_free
        self.gap, self.then, self.then_at = gap, then, then_at
        self.f = start - 2

    def who(self, f):
        me = fighter(action=0x4A00 if self.contact < f < F else 0x0A01)
        if self.then is not None and f >= self.then_at:
            return me, fighter(0x5200, self.gap, self.then, self.name, 1)
        if self.start <= f < self.his_free:
            return me, fighter(0x5200, self.gap, self.h, self.name, 3 if f > self.contact else 1)
        return me, fighter(y=self.gap, name=self.name)

    def frame(self):
        if self.f > F + 200:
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
        return "trait_sonya1" if self.name == SO else "trait_subzero3"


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
    """The game AI's record of his move: real props of hash h (or the original move's for a follow-up state)."""

    def __init__(self, key, started, contact, vblock, reached=RESULT_BLOCKED, none=False):
        self.key, self.started, self.contact, self.vblock, self.reached, self.none = key, started, contact, vblock, reached, none

    def recovery(self, idx, now):
        if idx != 1 or self.none:
            return None
        p = AttackProps(key=1, start=0, end=0, miss=0, hit=0, block=0, victim_hit=0, victim_block=self.vblock,
                        damage=0.0, block_damage=0.0, block_req=0, reach=0.0)
        return Recovery(move=self.key, started=self.started, props=p, reached=self.reached, since=now - self.started,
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


def run(h, r, on=True, gap=100.0, then=None, then_at=None, none=False, reached=RESULT_BLOCKED, key=None, held=True):
    contact = F - r.victim_block                  # the tick it touched: the bot is free victim_block ticks later
    start = contact - r.start
    sc = Script(h, SO, start, contact, start + r.block, gap, then, then_at)
    env = Env(sc, RecPad(sc), net_delay=3)
    env.sync()
    while env.state.frame < contact + 2:
        env.next_frame()
    if held:                                      # down + block held since long before
        env._dir_events, env._prev_d = [(env._mono - 60, int(Dir.DOWN))], int(Dir.DOWN)
    env._sensory = Rec(key if key is not None else int(ap.fold(h), 16), start, contact, r.victim_block, reached, none)
    env.punishers, env.whiff_punishers = [], []
    if on:
        env.punish_exact, env.punish_table = True, TABLE
    env.pad.sets.clear()
    env.run(BY["block"])
    return env


def press(env, btn):
    """(frame the first set with these buttons and no block was made, the direction alone before it)"""
    s = env.pad.sets
    i = next((i for i, x in enumerate(s) if x[2] == int(btn)), None)
    return None if i is None else s[i][0]


h8, r8 = find(8, 8)
e = run(h8, r8)
check("-8: the 3 goes out from the blockstun", e.exact_punishes == 1 and e.last_punish == "3", f"{e.last_punish} {e.exact_log}")
check("its press applies on the bot's second free frame (free + 1)", press(e, Btn.FK) == F - 3,
      f"set on {press(e, Btn.FK)}, free {F}")
let_go = [x for x in e.pad.sets if x[0] in (F - 5, F - 4)]
check("block is let go before it", all(not x[2] & int(Btn.BLOCK) for x in let_go), str(let_go))
check("the verdict is in the log", e.exact_log and e.exact_log[-1][0] == h8 and e.exact_log[-1][1] == "3"
      and e.exact_log[-1][3] == 8, str(e.exact_log))
e = run(h8, r8, on=False)
check("off by default", not Env.punish_exact and e.exact_punishes == 0 and not e.exact_log)
h12, r12 = find(13, 14)
e = run(h12, r12)
check("-13: b+1,2 into the aura", e.last_punish == "R_aura_b12_tight", f"{e.last_punish} {e.exact_log}")
check("pressed on the same frame", press(e, Btn.FP) == F - 3, str(press(e, Btn.FP)))
h16, r16 = find(16, 22)
e = run(h16, r16, gap=310.0)
check("-16 from 310: the takedown's motion goes in during the blockstun", e.last_punish == "takedown"
      and e.exact_punishes == 1, f"{e.last_punish} {e.exact_log}")
td = [x for x in e.pad.sets if x[2] and not x[2] & int(Btn.BLOCK)]
check("and its button applies on free + 1 too", bool(td) and td[0][0] == F - 3, str(td[:2]))
e = run(h16, r16, gap=310.0, held=False)
td = [x for x in e.pad.sets if x[2] and not x[2] & int(Btn.BLOCK)]
check("a down pressed just now: the takedown waits for it to expire, with block up, or is left out",
      not td or (td[0][0] >= F - 3 and e.motion_holds == 0), f"{td[:1]} {e.motion_holds} {e.exact_log}")
h5, r5 = find(3, 6)
e = run(h5, r5)
check("-5: nothing, and block stays up", e.exact_punishes == 0 and e.exact_log[-1][1] == "nothing fits"
      and not any(x[2] & 15 and not x[2] & int(Btn.BLOCK) for x in e.pad.sets), str(e.exact_log))
e = run(h8, r8, gap=330.0)
check("-8 from 330: out of every reach", e.exact_punishes == 0 and e.exact_log[-1][1] == "nothing fits", str(e.exact_log))
e = run(h8, r8, then=h12, then_at=F - 5)
check("he goes on into another move: called off", e.exact_punishes == 0 and press(e, Btn.FK) is None,
      f"{e.exact_log} {e.exact_aborts}")
e = run(h8, r8, none=True)
check("no record: no press", e.exact_punishes == 0 and e.exact_log[-1][1] == "no rule", str(e.exact_log))
e = run(h8, r8, reached=RESULT_HIT)
check("his move hit: no press", e.exact_punishes == 0, str(e.exact_log))

# more hits to come: a move whose last hit comes later, contact on its first
mh = next(((h, ap.row(SO, "trait_sonya1", h)) for h, e_ in multi if ap.row(SO, "trait_sonya1", h) is not None
           and ap.row(SO, "trait_sonya1", h).victim_block > 14), None)
if mh is not None:
    e = run(*mh)
    check("a move with a hit still to come: the bot keeps blocking", e.exact_punishes == 0, str(e.exact_log))

# a blocked special that turns into a state of its own (12-11: blocked slides went unpunished): the game's
# record keeps the slide, the shown move is BlockSlide from the contact on; he is free 42 ticks after it, the bot 20
def slid(first_hash, vblock, gap):
    contact = F - vblock
    sc = Script(first_hash, SZ, contact - 12, contact, contact + 43, gap, slide, contact + 1)
    read = sc.who
    sc.who = lambda f: read(f) if f < contact + 43 else (fighter(), fighter(y=gap, name=SZ))
    env = Env(sc, RecPad(sc), net_delay=3)
    env.sync()
    while env.state.frame < contact + 2:
        env.next_frame()
    env._dir_events, env._prev_d = [(env._mono - 60, int(Dir.DOWN))], int(Dir.DOWN)
    env._sensory = Rec(int(ap.fold(first_hash), 16), contact - 12, contact, vblock)
    env.punishers, env.whiff_punishers = [], []
    env.punish_exact, env.punish_table = True, TABLE
    env.run(BY["block"])
    return env


ps = next(h for h, e_ in movedata._hashes(SZ).items() if e_.get("func") == "pFuncSlide")
e = slid(ps, 21, 120.0)
check("a blocked slide: the biggest punish that reaches, from the blockstun", e.exact_punishes == 1
      and e.last_punish == "R_aura_b12_tight" and e.exact_log[-1][3] >= 20, f"{e.last_punish} {e.exact_log}")
check("pressed for free + 1", press(e, Btn.FP) == F - 3, str(press(e, Btn.FP)))

# he was blocked in the air and comes down only after the bot is free
class Air(Rec):
    """land: the tick he comes down on."""

    def __init__(self, *a, land, **k):
        super().__init__(*a, **k)
        self.land, self.now = land, 0

    def recovery(self, idx, now):
        self.now = now
        return super().recovery(idx, now)

    def land_in(self, idx):
        return float(self.land - self.script.f) if self.script.f < self.land else None


def blocked_high(land, window, on=True):
    h, r = h12, r12
    contact = F - r.victim_block
    start = contact - r.start
    sc = Script(h, SO, start, contact, F + window, 90.0)
    plain = sc.who

    def who(f):
        me, opp = plain(f)
        if contact < f < land:
            opp = Fighter(**{**opp.__dict__, "z": 60.0, "flags": FLAG_AIRBORNE}) if hasattr(opp, "__dict__") else opp
        return me, opp
    sc.who = who
    env = Env(sc, RecPad(sc), net_delay=3)
    env.sync()
    while env.state.frame < contact + 2:
        env.next_frame()
    env._sensory = Air(int(ap.fold(h), 16), start, contact, r.victim_block, land=land)
    env._sensory.script = sc
    env.punishers, env.whiff_punishers = [], []
    env.punish_exact, env.punish_table = on, TABLE
    real = ap.free_after_block
    ap.free_after_block = lambda *a: (F + window, "start")
    try:
        env.pad.sets.clear()
        env.run(BY["block"])
    finally:
        ap.free_after_block = real
    return env


e = blocked_high(F + 22, 39)
pr = press(e, Btn.FP)
check("he comes down 22 frames after the bot is free: block is held, then b+1 touches a row after he lands",
      e.exact_punishes == 1 and e.last_punish == "R_aura_b12_tight" and pr is not None
      and pr + 4 + 10 >= F + 23 and pr + 4 + 10 <= F + 25, f"set on {pr}, free {F}, {e.exact_log}")
check("no button but block before that", not any(x[2] & 15 and not x[2] & int(Btn.BLOCK) and x[0] < (pr or 0)
                                                 for x in e.pad.sets))
e = blocked_high(F + 22, 23)
check("he is free a frame after he comes down: nothing", e.exact_punishes == 0, str(e.exact_log))


# an attack that touched nobody -------------------------------------------------------------------------------------
def missed(h, name=SO, gap=120.0, on=True, free_word=0x0000, reached=0, then=None, then_at=None, length=None):
    r = ap.row(name, "trait_sonya1", h)
    start = F - 20
    sc = Script(h, name, start, 10 ** 9, start + (length or r.miss), gap, then, then_at)
    plain = sc.who
    sc.who = lambda f: (fighter(action=free_word), plain(f)[1])
    sc.f = start - 2
    env = Env(sc, RecPad(sc), net_delay=3)
    env.sync()
    while env.state.frame < start + 2:
        env.next_frame()

    class Missed:
        def recovery(self, idx, now):
            p = AttackProps(key=1, start=r.start, end=r.end, miss=r.miss, hit=0, block=0, victim_hit=0,
                            victim_block=0, damage=0.0, block_damage=0.0, block_req=0, reach=0.0)
            return None if idx != 1 else Recovery(move=int(ap.fold(h), 16), started=start, props=p, reached=reached,
                                                  since=now - start, left=r.miss - (now - start), reached_tick=None)

        def land_in(self, idx):
            return None
    env._sensory = Missed()
    env.punishers, env.whiff_punishers = [], []
    env.punish_exact = env.whiff_exact = on
    env.punish_table = TABLE
    env.pad.sets.clear()
    try:
        while env.exact_whiffs == 0 and env.state.frame < start + r.miss:
            env.run(BY["wait"])
    except NoFight:                               # stuck to the end of the script
        pass
    return env, start, r


long_ = None
for h, e_ in sorted(movedata._hashes(SO).items()):
    r = ap.row(SO, "trait_sonya1", h)
    mw = ap.miss_window(SO, "trait_sonya1", h)
    if (r is not None and mw is not None and str(e_.get("func", "")).startswith("attack") and "_" not in e_["func"]
            and mw[0] - mw[1] >= 16 and r.block_req != 19):
        long_ = h
        break
if long_ is None:
    print("no Sonya move with a long enough miss: whiff checks skipped")
else:
    e, start, r = missed(long_)
    mw = ap.miss_window(SO, "trait_sonya1", long_)
    sets = [x for x in e.pad.sets if x[2] & 15]
    check("his miss is punished once he hardly ever goes on", e.exact_whiffs == 1 and sets
          and sets[0][0] >= start + mw[1], f"{e.exact_log} {mw} {sets[:1]}")
    o = e.exact_log[-1]
    first = next(x[2] for x in TABLE.options if x[0].name == o[1])
    check("and touches him before he is free", bool(sets) and sets[0][0] + 4 + first <= start + mw[0] - 1, str((o, first)))
    check("without the flag: not by this reflex", missed(long_, on=False)[0].exact_whiffs == 0)
    check("too far: nothing", missed(long_, gap=430.0)[0].exact_whiffs == 0)
    check("it touched the bot: no miss", missed(long_, reached=RESULT_HIT)[0].exact_whiffs == 0)
    check("the bot is stuck itself: nothing", missed(long_, free_word=0x5200)[0].exact_whiffs == 0)
check("a jump attack has no known length", ap.miss_window("char_kenshi_a", "trait_kenshi2", next(
      h for h, e_ in movedata._hashes("char_kenshi_a").items() if e_.get("func") == "attack1jumpforward")) is None)

# chip ticks (burning fists and flames) are no second hits; far contacts of a fireball have their own stun
lk = {str(e_.get("func")): h for h, e_ in movedata._hashes("char_liukang_a").items()}
check("Flame Fist Liu Kang's normals burn a blocker once more: no hit to wait for",
      not any(ap.more_hits("char_liukang_a", "trait_liukang1", lk[f], 7) for f in ("attack1down", "attack2away")))
ice = next(h for h, e_ in movedata._hashes(SZ).items() if e_.get("func") == "pFuncIceBlast")
check("the ice ball from afar holds the bot for 20 frames, up close for 25",
      (ap.stun_after_block(SZ, "trait_subzero3", ice, 23), ap.stun_after_block(SZ, "trait_subzero3", ice, 30)) == (25, 20))
check("the game's own stun where the recordings agree", ap.stun_after_block(SO, "trait_sonya1", h8, r8.start) == r8.victim_block - 1)

import train  # noqa: E402

src = open("train.py", encoding="utf-8").read()
check("train.py has the flags, off by default", all(
      f'"--{f}", choices=("on", "off"), default="off"' in src for f in ("punish-exact", "whiff-exact")))

print("\n" + ("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
raise SystemExit(1 if FAILS else 0)
