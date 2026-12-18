"""Checks for the blocked-slide punish (12-11: the bot did not punish blocked slides): fake game states.
A blocked slide is a move of its own (BlockSlide / BlockSlideEX) that keeps his attack phase at 1 to its end;
Env._punish now takes the frames left in it (Env.BLOCK_MOVES) as the window.
    python tools/test_block_slide.py"""
import os as _os
import sys as _sys

_sys.modules["vgamepad"] = None          # 12-18: no virtual pad library loaded (safe while his game is up)

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx import movedata  # noqa: E402
from mkx.actions import action_set, first_hit_reach, punish_options  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, SZ = "char_scorpion_a", "char_subzero_k"
MACROS = action_set(SC, "Hellfire")
M = {m.name: m for m in MACROS}
PUN = punish_options(SC, "Hellfire", MACROS)
FIRST = first_hit_reach(SC, "Hellfire", [m.name for m, _, _ in PUN])
ATK = int(Btn.FP | Btn.BP | Btn.FK | Btn.BK)


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def hash_of(char, func):
    return next((h for h, e in movedata._hashes(char).items() if e.get("func") == func), None)


BLOCK, BLOCK_EX, SLIDE = hash_of(SZ, "BlockSlide"), hash_of(SZ, "BlockSlideEX"), hash_of(SZ, "pFuncSlide")


class Script:
    def __init__(self, gap=170.0, hash_=BLOCK, ago=0, action=0x5204, n=3000, name=SZ):
        self.f, self.end = 499 - ago, 500 + n
        self.gap, self.hash, self.action, self.name = gap, hash_, action, name

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        me = Fighter(name=SC, life=1.0, meter=1.0, stamina=100.0, x=0.0, y=0.0, z=0.0,
                     action=0x0000, flags=0, phase=0, move_hash=0)
        op = Fighter(name=self.name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=self.gap, z=0.0,
                     action=self.action, flags=0, phase=1, move_hash=self.hash)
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


def new_env(gap=170.0, hash_=BLOCK, ago=21, action=0x5204):
    pad = RecPad()
    env = Env(Script(gap, hash_, ago, action), pad)
    env.punishers = list(PUN)
    env.first_reach = dict(FIRST)
    env.sync()
    for _ in range(ago + 1):
        env.next_frame()
    env._blocked = (hash_, None)          # the bot just blocked it (no table row: adv None)
    return env, pad


check("the slide's blocked moves are in Sub-Zero's table", BLOCK is not None and BLOCK_EX is not None)
for ch in ("char_reptile_a", "char_triborg_a"):
    check(f"{ch} has BlockSlide too", hash_of(ch, "BlockSlide") is not None)
env, pad = new_env()
_, opp = env.fighters()
seen = env._mono - env._opp_move[1]
check("block_move_left: BlockSlide's 42 frames less the frames the bot has seen of it",
      seen > 0 and env.block_move_left(opp, BLOCK) == 42 - seen, (seen, env.block_move_left(opp, BLOCK)))
env.run(M["wait"])
check("blocked slide at 170, the bot free 21 frames in: a punish plays, counted",
      env.punishes == 1 and env.block_move_seen == 1 and any(b & ATK for _, b in pad.sets),
      (env.punishes, env.block_move_seen, env.last_punish))
first = env.last_punish
check(f"... a punisher whose first hit reaches (got {first})", first in {m.name for m, _, _ in PUN})
env, pad = new_env(hash_=BLOCK_EX)
env.run(M["wait"])
check("EX blocked slide: a punish plays", env.punishes == 1, (env.punishes, env.last_punish))
env, pad = new_env(ago=38)
env.run(M["wait"])
check("38 frames in (3 left): too late, nothing pressed (judged)", env.punishes == 0 and env.block_move_seen == 1,
      (env.punishes, env.block_move_seen))
env, pad = new_env(gap=620.0)
env.run(M["wait"])
check("blocked slide at 620: no punisher reaches, nothing pressed", env.punishes == 0, env.punishes)
env, pad = new_env(hash_=SLIDE, action=0x5300)
env.run(M["wait"])
check("his slide itself (phase 1, not a blocked move): no punish, not judged as one",
      env.punishes == 0 and env.block_move_seen == 0, (env.punishes, env.block_move_seen))
env, pad = new_env(action=0x0000)
_, opp = env.fighters()
check("BlockSlide hash but him not in an attack kind: not a blocked move", env.block_move_left(opp, BLOCK) is None)
src = open("train.py", encoding="utf-8").read()
check("train.py: counted in the curve rows", '"blocked_slides_judged"' in src and '"block_punishes"' in src)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
