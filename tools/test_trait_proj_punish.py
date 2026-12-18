"""Checks for the 12-07 punish fixes with fake game states: no game needed.

    python tools/test_trait_proj_punish.py

12-07: the Raiden and Liu Kang fixes, and the windmill punch (against it the
bot got too defensive).
  - movedata.trait_entry: a function with a move-table row per variation reads
    the opponent's own (Thunder God Raiden's 1,1,2 is -16 on block, not the
    other variations' +2); by_hash without a trait is unchanged
  - Env reads his variation live (_opp_trait_now) for the blocked move, so the
    table punish fires on Thunder God's 1,1,2, capped by the frames left in the
    row (the 1,1,2 he holds longer leaves no punish); not for other variations
  - blocked projectiles (PROJ_MOVES, Dragon's Fire Liu Kang): he stays in phase 1,
    the frames to his can-block are fixed per function; the strongest whiff
    punisher landing in time and in first-hit reach plays, one per projectile
  - Fire Fists (Flame Fist Liu Kang's buff) is a free move: 19 frames (15 to its
    cancel + Dragon Pounce's 4), EX 18
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx import movedata  # noqa: E402
from mkx.actions import action_set, first_hit_reach, punish_options, whiff_options  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def hash_of(char, func):
    return next(h for h, e in movedata._hashes(char).items() if e.get("func") == func)


SC, RA, LK, JV = "char_scorpion_a", "char_raiden_a", "char_liukang_a", "char_jason_a"
R112 = hash_of(RA, "attack1_1_2")
DF, DFL, DFX = hash_of(LK, "pFuncDragonFire"), hash_of(LK, "pFuncDragonFireLow"), hash_of(LK, "pFuncDragonFireEX")
FF, FFX = hash_of(LK, "pFuncFireFists"), hash_of(LK, "pFuncFireFistsEX")

# 1. movedata ------------------------------------------------------------------------------------
base = movedata.by_hash(RA, R112)
check("by_hash without a trait: the hash file's row as before (RA_ATTACK1_1_2, +2)",
      base["key"] == "RA_ATTACK1_1_2" and base["block_adv"] == 2 and "trait_row" not in base, base.get("key"))
tg = movedata.by_hash(RA, R112, trait="trait_raiden1")
check("Thunder God (trait 1): RA_ATTACK1_1_2_TRAIT1, -16, start-up 15, active 2, recover 32, func and link kept",
      tg["key"] == "RA_ATTACK1_1_2_TRAIT1" and tg["block_adv"] == -16 and (tg["startup"], tg["active"], tg["recover"]) == (15, 2, 32)
      and tg["func"] == "attack1_1_2" and tg.get("trait_row") is True and tg.get("link") is None, tg)
for t in ("trait_raiden2", "trait_raiden3", "trait_raiden0", "", "trait_raiden"):
    x = movedata.by_hash(RA, R112, trait=t)
    check(f"trait {t!r}: the hash file's row (+2)", x is base, x.get("key"))
check("the cache hands back the same row (callers must not change it)",
      movedata.by_hash(RA, R112, trait="trait_raiden1") is tg)
low = movedata.by_hash(LK, DFL, trait="trait_liukang2")
check("Low Dragon Fire in its own variation: unchanged, still the alias row", low is movedata.by_hash(LK, DFL)
      and low.get("link") == "alias")
jv = movedata.by_hash(JV, hash_of(JV, "attack2away"), trait="trait_jason1")
check("Jason Slasher b+2: JV_ATTACK2AWAY_TRAIT1, -8 (measured 8 on 33 of 34)", jv["key"] == "JV_ATTACK2AWAY_TRAIT1"
      and jv["block_adv"] == -8, jv.get("key"))
check("an unknown hash is None", movedata.by_hash(RA, 0x1234, trait="trait_raiden1") is None)
check("move hash 0 is None", movedata.by_hash(RA, 0, trait="trait_raiden1") is None)

macros = {m.name: m for m in action_set(SC, "Hellfire")}
MACRO_LIST = list(macros.values())
PUNISHERS = punish_options(SC, "Hellfire", MACRO_LIST)
WHIFFERS = whiff_options(SC, "Hellfire", MACRO_LIST)
FIRST = first_hit_reach(SC, "Hellfire", [m.name for m, _, _ in WHIFFERS + PUNISHERS])
SU = {m.name: s for m, s, _ in PUNISHERS}


def fighter(action=0x0000, y=0.0, move_hash=0, name=SC, phase=0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=phase, move_hash=move_hash)


class Script:
    """The bot blocks on frames `stun` (blockstun 0x4A00); the opponent (`name`,
    variation `trait`) is in `move` (`phase`) on frames `busy`, `gap` away."""

    def __init__(self, name=RA, move=R112, trait="trait_raiden1", stun=range(505, 535), busy=range(500, 549),
                 gap=120.0, phase=3, n=400, has_trait=True):
        self.name, self.move, self.tr, self.gap, self.phase = name, move, trait, gap, phase
        self.stun, self.busy = set(stun), set(busy)
        self.f, self.end = 499, 500 + n
        self.trait_reads = 0
        if not has_trait:
            self.trait = None

    def trait(self, idx):
        self.trait_reads += 1
        return self.tr if idx == 1 else "trait_scorpion2"

    def who(self, f):
        me = fighter(action=0x4A00 if f in self.stun else 0x0A01)
        on = f in self.busy
        opp = fighter(action=0x5200 if on else 0x0000, y=self.gap, move_hash=self.move if on else 0,
                      name=self.name, phase=self.phase if on else 0)
        return me, opp

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        me, opp = self.who(self.f)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=opp)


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


class NoSensory:
    """No game AI record (the whiff and recovery punishes stay out of these checks)."""

    def recovery(self, idx, now):
        return None

    def land_in(self, idx):
        return None


def run_block(script, **kw):
    """The bot picks `block` at frame 503 and blocks through `stun`."""
    env = Env(script, RecPad(), **kw)
    env.sync()
    while env.state.frame < 503:
        env.next_frame()
    env._sensory = NoSensory()
    env.punishers = PUNISHERS
    env.whiff_punishers = WHIFFERS
    env.first_reach = FIRST
    env.pad.sets.clear()
    env.run(macros["block"])
    return env


# 2. Thunder God Raiden's 1,1,2 ------------------------------------------------------------------
env = run_block(Script())
lg = env.trait_log[-1] if env.trait_log else None
check("TG 1,1,2 blocked, 35 frames in at the bot's free frame: punished on its own row "
      "(window min(16, 49 + 2 - 35) = 16; start-up + 1 + 2 <= 16)",
      env.punishes == 1 and env.trait_punishes == 1 and env.trait_seen == 1 and lg is not None
      and lg[:4] == ("attack1_1_2", 16, 16, 120) and SU.get(lg[4], 99) + 3 <= 16, (env.punishes, env.trait_log))
check("his variation was read live (once, cached)", 1 <= env.reader.trait_reads <= 2, env.reader.trait_reads)
env = run_block(Script(stun=range(505, 540), busy=range(500, 560)))
lg = env.trait_log[-1] if env.trait_log else None
check("40 frames in: window capped to 11 (49 + 2 - 40), a punisher that fits 11 plays",
      lg is not None and lg[2] == 11 and (lg[4] is None or SU.get(lg[4], 99) + 3 <= 11), env.trait_log)
env = run_block(Script(stun=range(505, 563), busy=range(500, 573)))
check("the 1,1,2 he holds longer (63 frames in): no punish, logged with no choice",
      env.punishes == 0 and env.trait_seen == 1 and env.trait_log[-1][4] is None and env.trait_log[-1][2] < 0,
      (env.punishes, env.trait_log))
env = run_block(Script(trait="trait_raiden2"))
check("other variations (+2 on their row): nothing, as before", env.punishes == 0 and env.trait_seen == 0,
      (env.punishes, env.trait_log))
env = run_block(Script(has_trait=False))
check("a reader with no trait(): the constructor's (None) -> the hash file's row, nothing",
      env.punishes == 0 and env.trait_seen == 0, env.punishes)
env = run_block(Script(has_trait=False), opp_trait="trait_raiden1")
check("... with the constructor's opp_trait = Thunder God: punished", env.trait_punishes == 1, env.trait_log)
env = run_block(Script(busy=list(range(500, 535)) + list(range(536, 549))))
check("his live move changed (a frame out of it on the free frame): no trait-row punish",
      env.trait_punishes == 0, env.trait_log)

# 3. blocked projectiles (Dragon's Fire Liu Kang) -------------------------------------------------
LKS = dict(name=LK, trait="trait_liukang2", phase=1)
env = run_block(Script(move=DFL, stun=range(505, 527), busy=range(500, 547), gap=184.0, **LKS))
check("Low Dragon Fire blocked, 27 frames in (20 left) at 184: R_b3 (first hit reaches 230; the aura "
      "routes' first hits reach 180)", env.bproj_punishes == 1 and env.bproj_log[-1] == ("pFuncDragonFireLow", 20, 184, "R_b3")
      and env.punishes == 0, env.bproj_log)
env = run_block(Script(move=DFL, stun=range(505, 527), busy=range(500, 547), gap=150.0, **LKS))
check("... at 150: R_aura_b12_tight", env.bproj_log[-1][3] == "R_aura_b12_tight", env.bproj_log)
env = run_block(Script(move=DF, stun=range(505, 527), busy=range(500, 559), gap=163.0, **LKS))
check("Dragon Fire blocked, 27 in (32 left) at 163: a punisher plays", env.bproj_punishes == 1
      and env.bproj_log[-1][:3] == ("pFuncDragonFire", 32, 163), env.bproj_log)
env = run_block(Script(move=DFX, stun=range(505, 550), busy=range(500, 557), gap=150.0, **LKS))
check("EX Dragon Fire, 50 in (7 left): nothing fits, logged, not counted", env.bproj_punishes == 0
      and env.bproj_seen == 1 and env.bproj_log[-1][3] is None, env.bproj_log)
env = run_block(Script(move=DFL, stun=range(505, 527), busy=range(500, 547), gap=400.0, **LKS))
lg = env.bproj_log[-1]
check("at 400: only the spear/teleport reach; too slow for 20 frames -> nothing", lg[3] is None, lg)
env = run_block(Script(move=DFL, stun=range(505, 527), busy=range(500, 547), gap=184.0, name=SC, trait="trait_scorpion2",
                       phase=1))
check("the same hash on another character: no projectile punish", env.bproj_seen == 0 and env.punishes == 0)

# 4. Fire Fists (free moves) ----------------------------------------------------------------------
env = Env(Script(), RecPad())
f_plain = Fighter(name=LK, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=120.0, z=0.0, action=0x5200, flags=0,
                  phase=1, move_hash=FF)
f_ex = Fighter(name=LK, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=120.0, z=0.0, action=0x5200, flags=0,
               phase=1, move_hash=FFX)
check("free_move: Fire Fists -> 19, EX -> 18", env.free_move(f_plain) == 19 and env.free_move(f_ex) == 18,
      (env.free_move(f_plain), env.free_move(f_ex)))


def run_free(ago, gap=120.0, move=FF):
    """He starts Fire Fists at frame 505; the bot's pick comes `ago` frames later."""
    sc = Script(name=LK, move=move, trait="trait_liukang1", stun=(), busy=range(505, 539), gap=gap, phase=1)
    env = Env(sc, RecPad())
    env.sync()
    while env.state.frame < 505 + ago:
        env.next_frame()
    env._sensory = NoSensory()
    env.punishers = PUNISHERS
    env.whiff_punishers = WHIFFERS
    env.first_reach = FIRST
    env.run(macros["wait"])
    return env


env = run_free(3)
lg = env.free_log[-1] if env.free_log else None
check("Fire Fists 3-4 frames in at 120 (a wait pick): a punisher whose hit lands by frame 17 plays",
      env.free_punishes == 1 and lg is not None and lg[0] == "pFuncFireFists" and lg[1] in (15, 16) and lg[3] is not None,
      env.free_log)
need = {m.name: n for m, n, _ in WHIFFERS}
check("... its first hit is due by frame 17 (pre + lag 1 + need <= frames left - 2; no block held, so pre <= 1)",
      lg is not None and lg[3] is not None and 1 + need[lg[3]] <= lg[1] - 2, (lg, need.get(lg[3] if lg else None)))
env = run_free(10)
check("10 frames in (9 left or fewer): nothing lands by frame 17, logged with no choice",
      env.free_punishes == 0 and env.free_log and env.free_log[-1][3] is None and env.free_log[-1][1] <= 9, env.free_log)
env = run_free(3, move=FFX)
lg = env.free_log[-1] if env.free_log else None
check("EX Fire Fists 3-4 frames in: 14-15 left, a fast punisher plays (by frame 16)",
      env.free_punishes == 1 and lg is not None and lg[1] in (14, 15) and 1 + need[lg[3]] <= lg[1] - 2, env.free_log)

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
