"""Checks for the 12-06 free-move punish with fake game states: no game needed.

    python tools/test_free_punish.py

Jason's Pursuit (plain 106 frames, EX 54) cannot hit and he cannot block
until it ends (Env.FREE_MOVES). The guards took it for an attack in start-up
and blocked through it; now:
  - free_move() knows it; _incoming() and attack_coming() do not count it
  - _free_punish plays the strongest whiff punisher whose first hit lands by
    FREE_MARGIN frames before his move ends, within its first-hit reach, not
    before FREE_FIRST_HIT frames into his move (it waits), never one that
    dashes first; one per move; from the decision start and passive steps
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx.actions import Macro, action_set, first_hit_reach, route_steps, whiff_options  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, JV = "char_scorpion_a", "char_jason_a"
PLAIN, EX = 0xdf901bb9, 0x4fc3f202
MACROS = action_set(SC, "Hellfire")
M = {m.name: m for m in MACROS}
WHIFF = whiff_options(SC, "Hellfire", MACROS)
FIRST = first_hit_reach(SC, "Hellfire", [m.name for m, _, _ in WHIFF])
ATK = int(Btn.FP | Btn.BP | Btn.FK | Btn.BK)


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


class Script:
    """Fight frames 500, 501, ...: the bot standing at 0, Jason `gap` away,
    in move `hash_` (0 = standing) from frame `from_` on (so it started
    `ago` frames before frame 500 if from_ < 500)."""

    def __init__(self, gap=150.0, hash_=PLAIN, ago=0, n=3000, action=0x5200, name=JV):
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
                     action=self.action if self.hash else 0x0000, flags=0, phase=1 if self.hash else 0,
                     move_hash=self.hash, block_req=19 if self.hash else 0, can_block=not self.hash)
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


def new_env(gap=150.0, hash_=PLAIN, ago=0, whiff=WHIFF, name=JV):
    pad = RecPad()
    env = Env(Script(gap, hash_, ago, name=name), pad)
    env.whiff_punishers = list(whiff)
    env.first_reach = dict(FIRST)
    env.sync()
    for _ in range(ago + 1):      # to frame 500: his move began `ago` frames ago
        env.next_frame()
    return env, pad


# 1. free_move and the guards ------------------------------------------------------------------
env, _ = new_env()
_, opp = env.fighters()
check("free_move: plain Pursuit -> 106", env.free_move(opp) == 106, env.free_move(opp))
env, _ = new_env(hash_=EX)
_, opp = env.fighters()
check("free_move: EX Pursuit -> 54", env.free_move(opp) == 54, env.free_move(opp))
env, _ = new_env(hash_=0)
_, opp = env.fighters()
check("free_move: standing -> 0", env.free_move(opp) == 0)
for name, fn, frames in (("char_kitana_a", "pFuncSharpen", 54), ("char_kitana_a", "pFuncSharpenEX", 30),
                         ("char_aztec_a", "pFuncSacrifice", 63), ("char_triborg_a", "pFuncStealth", 61),
                         ("char_predator_a", "pFuncStealth", 49), ("char_jason_a", "pFuncUnstoppable", 0),
                         ("char_jason_a", "pFuncTeleport", 0)):
    from mkx import movedata
    h = next((h for h, e in movedata._hashes(name).items() if e.get("func") == fn), None)
    env, _ = new_env(hash_=h, name=name)
    _, opp = env.fighters()
    check(f"free_move: {name} {fn} -> {frames}", h is not None and env.free_move(opp) == frames,
          (hex(h) if h else None, env.free_move(opp)))
env, _ = new_env()
check("_incoming: Pursuit is not an attack coming", env._incoming() is None)
check("attack_coming: Pursuit within reach -> False (passive steps do not block)", env.attack_coming() is False)
env, _ = new_env(hash_=0x12345678)
check("attack_coming: another move in start-up within reach -> True (as before)", env.attack_coming() is True)

# 2. the punish, by range and time left ---------------------------------------------------------
env, pad = new_env(gap=150.0)
out = env.run(M["wait"])
check("plain Pursuit at 150: a wait pick plays the strongest punisher instead (R_aura_f4_tight), counted",
      env.free_punishes == 1 and env.free_log[-1][3] == "R_aura_f4_tight" and any(b & ATK for _, b in pad.sets),
      (env.free_punishes, env.free_log[-1:]))
env, pad = new_env(gap=150.0)
env.run(M["crouch"])
check("plain Pursuit at 150: a crouch pick too (no block held)", env.free_punishes == 1
      and not any(b & int(Btn.BLOCK) for _, b in pad.sets[:3]), (env.free_punishes, pad.sets[:3]))
env, pad = new_env(gap=150.0)
env.run(M["2,1"])
check("plain Pursuit at 150: an attack pick is not press-guarded, the punisher plays",
      env.free_punishes == 1 and env.press_guards == 0, (env.free_punishes, env.press_guards))
env, pad = new_env(gap=420.0)
env.run(M["wait"])
check("plain Pursuit at 420: the spear route (any range)", env.free_log[-1][3] == "R_spear", env.free_log[-1:])
env, pad = new_env(gap=150.0, hash_=EX, ago=38)
env.run(M["wait"])
lg = env.free_log[-1]
check("EX Pursuit, 38 frames in (16 left) at 150: a fast route that still lands in time",
      lg[3] is not None and lg[3] != "R_aura_f4_tight", lg)
env, pad = new_env(gap=150.0, hash_=EX, ago=50)
env.run(M["wait"])
check("EX Pursuit, 50 frames in (4 left): nothing fits, logged with no choice, not counted",
      env.free_punishes == 0 and env.free_seen == 1 and env.free_log[-1][3] is None, env.free_log[-1:])
d1 = [w for w in WHIFF if w[0].name == "d1"]
env, pad = new_env(gap=150.0, whiff=d1)
env.run(M["wait"])
lg = env.free_log[-1]
check("only d1 (7 frames) at his frame 0: waits so its hit lands at frame 15+", lg[3] == "d1" and lg[4] >= 5, lg)

# 3. one per move, off switch, other moves, other characters ------------------------------------
env, pad = new_env(gap=150.0)
env.run(M["wait"]); env.run(M["wait"])
check("one punish per Pursuit", env.free_punishes == 1 and env.free_seen == 1, (env.free_punishes, env.free_seen))
env, pad = new_env(gap=150.0)
env.free_punish = False
env.run(M["wait"])
check("free_punish off: nothing", env.free_punishes == 0 and env.free_seen == 0)
env, pad = new_env(gap=150.0, hash_=0)
env.run(M["wait"])
check("Jason standing: nothing", env.free_punishes == 0 and env.free_seen == 0)
env, pad = new_env(gap=150.0, name=SC, hash_=PLAIN)
env.run(M["wait"])
check("the same hash on another character (no such move there): nothing", env.free_punishes == 0)
dashy = [(Macro("t_run", route_steps("run8 2")), 12, 999.0)] + list(WHIFF)
env, pad = new_env(gap=150.0, whiff=dashy)
env.run(M["wait"])
check("a punisher that runs first is passed over (Pursuit stops runs)", env.free_log[-1][3] == "R_aura_f4_tight",
      env.free_log[-1:])

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
