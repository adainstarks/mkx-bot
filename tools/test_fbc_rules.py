"""Checks for the fireball-cancel rules (12-04) with fake game states: no game
needed.

  python tools/test_fbc_rules.py

1. routes: the fbc and 2,1~fbc specs parse into a block-confirm with an
   on-hit branch, a run-in wait (near180) and a random follow-up; bad
   brackets are refused.
2. block-confirm (?b24[...]): a blocked starter goes on; a hit plays the
   on-hit branch and ends there; a whiff (bot back in neutral) drops the
   rest; blockstun he was already in counts only with this macro's chip.
3. run-in wait (near180): goes on the first frame the run is close; never
   during a dash (waits for it to end); a run that stays far is stopped
   with down after the wait and the rest dropped; a run or dash that ends
   far drops the rest at once; still in the fireball, it waits for the run.
4. random follow-up ([a|b|c]): every alternative gets picked.
5. PolicyBot.fireball_mask: FBC moves need FBC_STAMINA; a raw fireball from
   closer than FIREBALL_CLOSE only into hitstun or blockstun; allowed()
   ANDs it in; FIREBALL_RULES off = no mask.
"""
import os as _os, sys as _sys
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..'))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from collections import Counter

from mkx.actions import ROUTES, Macro, route, route_steps
from mkx.bots import PolicyBot
from mkx.env import Env, NoFight
from mkx.pad import Btn, Dir
from mkx.state import Fighter, GameState

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(action=0x0000, y=0.0, life=1.0, stamina=100.0, z=0.0, phase=0, move_hash=0,
            name="char_scorpion_a"):
    return Fighter(name=name, life=life, meter=0.0, stamina=stamina, x=0.0, y=y, z=z,
                   action=action, flags=0, phase=phase, move_hash=move_hash)


class ScriptReader:
    """One poll per fight frame; the fighters at frame f come from who(f)."""

    def __init__(self, n, who):
        self.n, self.i, self.who = n, 0, who

    def frame(self):
        if self.i >= self.n:
            raise RuntimeError("end of script")
        self.i += 1
        return 1000 + self.i - 1

    def clock(self):
        f = self.frame()
        return 5000 + f, f

    def ticks(self):
        return 5000 + 1000 + max(self.i - 1, 0)

    def read(self):
        f = 1000 + max(self.i - 1, 0)
        p1, p2 = self.who(f)
        return GameState(frame=f, ticks=5000 + f, timer=99, p1=p1, p2=p2)


class RecPad:
    kind = "test"

    def __init__(self):
        self.sets, self.env = [], None

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        st = self.env._state if self.env is not None else None
        self.sets.append((st.frame if st is not None else None, int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass

    def close(self):
        pass


def play(spec, who, n=200, macro=None, seed=None):
    pad = RecPad()
    env = Env(ScriptReader(n, who), pad)
    pad.env = env
    if seed is not None:
        env._rng.seed(seed)
    env.sync()
    try:
        out = env.run(macro or route("t", spec))
    except NoFight:
        out = None
    return env, pad, out


def first_press(pad, btn):
    return next((f for f, d, b in pad.sets if b & int(btn)), None)


def downs(pad):
    return [f for f, d, b in pad.sets if d & int(Dir.DOWN)]


# 1. routes ---------------------------------------------------------------------
R = ROUTES[("char_scorpion_a", "Hellfire")]
fbc = route_steps(R["fbc"])
near = [s for s in fbc if s.if_near]
pick = [s for s in fbc if s.choice]
check("fbc: one run-in wait to 180, up to 30 frames",
      len(near) == 1 and near[0].if_near == 180.0 and near[0].frames == 30, near)
check("fbc: then one random follow-up of 4", len(pick) == 1 and len(pick[0].choice) == 4
      and fbc.index(pick[0]) == fbc.index(near[0]) + 1)
c21 = route_steps(R["2,1~fbc"])
conf = [s for s in c21 if s.until_block]
check("2,1~fbc: one block-confirm (24 frames) with an on-hit route",
      len(conf) == 1 and conf[0].frames == 24 and len(conf[0].on_hit) > 20, len(conf[0].on_hit))
check("2,1~fbc: run-in wait and follow-up after the cancel",
      any(s.if_near == 180.0 for s in c21) and any(len(s.choice) == 4 for s in c21))
try:
    route_steps("2,1 ?b24[~d,b,4 r")
    check("unbalanced [ refused", False)
except ValueError:
    check("unbalanced [ refused", True)
nest = route_steps("[1|[2|3]]")
check("nested alternatives: outer 2, inner 2",
      len(nest) == 1 and len(nest[0].choice) == 2 and len(nest[0].choice[1][0].choice) == 2)
check("near200.40 parses", route_steps("near200.40")[0].if_near == 200.0
      and route_steps("near200.40")[0].frames == 40)

# 2. block-confirm ----------------------------------------------------------------
# bot: '2' (5 frames), then the confirm; FK = went on (blocked), BK = on-hit branch
SPEC = "2 ?b24[4] 3"
F0 = 1000


def bot_attack(f, until=F0 + 25):
    return fighter(action=0x5203, phase=2) if f < until else fighter(action=0x0000)


def blocked_who(f):
    hit = f >= F0 + 8
    return bot_attack(f), fighter(action=0x4A00 if hit else 0x0000, y=100.0,
                                  life=0.996 if hit else 1.0)


env, pad, out = play(SPEC, blocked_who)
check("blocked starter: goes on (3 pressed, not the on-hit 4)",
      first_press(pad, Btn.FK) is not None and first_press(pad, Btn.BK) is None)
check("blocked starter: counted", env.block_confirms == 1 and env.hit_branches == 0)


def hit_who(f):
    hit = f >= F0 + 8
    return bot_attack(f), fighter(action=0x4600 if hit else 0x0000, y=100.0,
                                  life=0.95 if hit else 1.0)


env, pad, out = play(SPEC, hit_who)
check("hit starter: on-hit branch (4), not the rest (3)",
      first_press(pad, Btn.BK) is not None and first_press(pad, Btn.FK) is None)
check("hit starter: counted, macro not aborted", env.hit_branches == 1 and not out.aborted)


def whiff_who(f):
    return bot_attack(f, until=F0 + 14), fighter(y=300.0)


env, pad, out = play(SPEC, whiff_who)
check("whiff: rest dropped (no 3, no 4)",
      first_press(pad, Btn.FK) is None and first_press(pad, Btn.BK) is None)
check("whiff: stops when the bot is back in neutral, not after 24 frames",
      out.aborted and env.confirm_misses == 1 and out.frames < 18, out.frames)


def old_block_who(f):
    return bot_attack(f), fighter(action=0x4A00, y=100.0)


env, pad, out = play(SPEC, old_block_who)
check("old blockstun, no chip: not this macro's block (rest dropped)",
      first_press(pad, Btn.FK) is None and out.aborted)


def old_block_chip_who(f):
    return bot_attack(f), fighter(action=0x4A00, y=100.0, life=0.996 if f >= F0 + 8 else 1.0)


env, pad, out = play(SPEC, old_block_chip_who)
check("old blockstun + this macro's chip: goes on", first_press(pad, Btn.FK) is not None)

# 3. run-in wait ----------------------------------------------------------------------
NSPEC = "near180 3"


def run_who(start_gap=300.0, speed=17.0, state=lambda f: 0x2014, stop_gap=0.0):
    def who(f):
        gap = max(start_gap - speed * (f - F0), stop_gap)
        return fighter(action=state(f)), fighter(y=gap)
    return who


def gap_at(f, start_gap=300.0, speed=17.0, stop_gap=0.0):
    return max(start_gap - speed * (f - F0), stop_gap)


env, pad, out = play(NSPEC, run_who())
fk = first_press(pad, Btn.FK)
check("running in: follow-up on the first close frame",
      fk is not None and gap_at(fk) <= 180 < gap_at(fk - 1), (fk, gap_at(fk) if fk else None))
check("running in: no down tap", not downs(pad))

# a dash (0x2010) already close: wait for it to end (frame F0+10), then go
env, pad, out = play(NSPEC, run_who(start_gap=150.0, speed=0.0,
                                    state=lambda f: 0x2010 if f < F0 + 10 else 0x0000))
fk = first_press(pad, Btn.FK)
check("dash: nothing pressed until it ends", fk is not None and fk >= F0 + 10, fk)

# a run that never gets close (he backs off at the same speed)
env, pad, out = play(NSPEC, run_who(speed=0.0))
check("run stays far: rest dropped after the wait",
      first_press(pad, Btn.FK) is None and out.aborted and env.near_misses == 1)
check("run stays far: waits 30 frames, then down stops the run",
      30 <= out.frames <= 36 and len(downs(pad)) >= 1, (out.frames, downs(pad)[:3]))

# the bot stops running far away: drop at once, no down (not running)
env, pad, out = play(NSPEC, run_who(speed=5.0, state=lambda f: 0x2014 if f < F0 + 5 else 0x0000))
check("run ends far: rest dropped right away, no down",
      first_press(pad, Btn.FK) is None and out.aborted and out.frames <= 7 and not downs(pad),
      (out.frames, downs(pad)))

# standing far away from the start
env, pad, out = play(NSPEC, run_who(speed=0.0, state=lambda f: 0x0000))
check("standing far: dropped at once", out.aborted and out.frames <= 1, out.frames)

# standing close: one frame with nothing pressed, then go (the FBC holds 1 to
# the end; d+1 right after it was no new press of 1)
env, pad, out = play(NSPEC, run_who(start_gap=150.0, speed=0.0, state=lambda f: 0x0000))
i = next((k for k, (f, d, b) in enumerate(pad.sets) if b & int(Btn.FK)), None)
check("close at once: one let-go frame, then the follow-up",
      i is not None and pad.sets[i][0] == F0 + 1 and pad.sets[i - 1][2] == 0, pad.sets[:3])
env, pad, out = play("fbc6.8 near180 d+1", run_who(start_gap=150.0, speed=0.0, state=lambda f: 0x2014))
fp = [(f, b) for f, d, b in pad.sets if b & int(Btn.FP)]
last_fbc = max(f for f, b in fp if f < F0 + 26) if fp else None
d1 = next((f for f, d, b in pad.sets if b & int(Btn.FP) and d & int(Dir.DOWN)), None)
check("fbc then d+1: 1 let go for a frame between them",
      d1 is not None and last_fbc is not None and d1 >= last_fbc + 2
      and any(f == d1 - 1 and not b & int(Btn.FP) for f, d, b in pad.sets), (last_fbc, d1))

# still in the fireball (0x5200) while close: wait for the run (from F0+6)
env, pad, out = play(NSPEC, run_who(start_gap=150.0, speed=0.0,
                                    state=lambda f: 0x5200 if f < F0 + 6 else 0x2014))
fk = first_press(pad, Btn.FK)
check("in the fireball: waits for the run to start", fk == F0 + 6, fk)

# a FULL fireball (no run), close: goes on once the bot is back in neutral
env, pad, out = play(NSPEC, run_who(start_gap=150.0, speed=0.0,
                                    state=lambda f: 0x5200 if f < F0 + 20 else 0x0000))
check("full fireball: goes on once free", first_press(pad, Btn.FK) == F0 + 20,
      first_press(pad, Btn.FK))

# 3b. ready: wait until the bot can act, drop it when down --------------------------------
RSPEC = "ready 3"


def state_who(state):
    return lambda f: (fighter(action=state(f)), fighter(y=150.0))


for k in ("run", "fbc", "2,1~fbc"):
    st0 = route_steps(R[k])[0]
    check(f"{k}: starts with ready (60 frames)", st0.until_ready and st0.frames == 60)
env, pad, out = play(RSPEC, state_who(lambda f: 0x5200 if f < F0 + 10 else 0x0000))
check("ready: in his own special until frame 10, first press at 10",
      first_press(pad, Btn.FK) == F0 + 10 and env.ready_waits == 1, first_press(pad, Btn.FK))
env, pad, out = play(RSPEC, state_who(lambda f: 0x0100 if f < F0 + 3 else 0x0000))
check("ready: crouching, goes once standing", first_press(pad, Btn.FK) == F0 + 3, first_press(pad, Btn.FK))
env, pad, out = play(RSPEC, state_who(lambda f: 0x0000))
check("ready: free at once, no wait", first_press(pad, Btn.FK) == F0 and env.ready_waits == 0)
for act, what in ((0x460D, "knocked down"), (0x6202, "getting up"), (0x4203, "knocked about")):
    env, pad, out = play(RSPEC, state_who(lambda f, a=act: a), n=Env.ACT_WAIT_MAX + 100)
    # then the actionable wait (12-05): nothing pressed while the bot cannot
    # act, here the whole ACT_WAIT_MAX (the fake fighter never gets up)
    check(f"ready: {what} -> dropped, nothing pressed, then the actionable wait",
          first_press(pad, Btn.FK) is None and out.aborted and env.ready_drops == 1
          and out.frames <= 1 + Env.ACT_WAIT_MAX and env.act_waits == 1
          and all(b == 0 for _, _, b in pad.sets[-Env.ACT_WAIT_MAX:]), out.frames)
env, pad, out = play(RSPEC, state_who(lambda f: 0x5200), n=Env.ACT_WAIT_MAX + 200)
check("ready: still busy after 60 frames -> dropped (then the actionable wait)",
      first_press(pad, Btn.FK) is None and out.aborted
      and 60 + Env.ACT_WAIT_MAX <= out.frames <= 61 + Env.ACT_WAIT_MAX, out.frames)
from mkx.actions import action_set, attack_first_hits
ms = action_set("char_scorpion_a", "Hellfire")
fh = attack_first_hits("char_scorpion_a", "Hellfire", ms)
check("first hits not stretched by ready", fh.get("2,1~fbc") == fh.get("2,1")
      and fh.get("fbc") == 39, {k: fh.get(k) for k in ("fbc", "2,1~fbc", "2,1")})

# 4. random follow-up ---------------------------------------------------------------------
counts = Counter()
for k in range(60):
    env, pad, out = play("[1|2|3]", lambda f: (fighter(), fighter(y=100.0)), n=40, seed=k)
    for b in (Btn.FP, Btn.BP, Btn.FK):
        if first_press(pad, b) is not None:
            counts[b.name] += 1
check("random follow-up: each of 3 picked, one per run",
      len(counts) == 3 and sum(counts.values()) == 60 and min(counts.values()) >= 8, dict(counts))

# 5. fireball mask -------------------------------------------------------------------------
names = ["1", "fbc", "2,1~fbc", "fireball", "ex_fireball"]
bot = PolicyBot([Macro(n, ()) for n in names], policy=None)


def mask(me, opp):
    m = bot.fireball_mask(me, opp)
    return None if m is None else dict(zip(names, (bool(x) for x in m)))


S = PolicyBot.FBC_STAMINA
m = mask(fighter(stamina=S - 1), fighter(y=400.0))
check(f"stamina {S - 1:.0f}: both FBC moves masked, the rest allowed",
      m is not None and not m["fbc"] and not m["2,1~fbc"] and m["1"] and m["fireball"], m)
check(f"stamina {S:.0f} and far: no mask", mask(fighter(stamina=S), fighter(y=400.0)) is None)
m = mask(fighter(), fighter(y=120.0))
check("close, he is free: raw fireballs masked, FBC allowed",
      m is not None and not m["fireball"] and not m["ex_fireball"] and m["fbc"], m)
for act, what in ((0x4A00, "blockstun"), (0x4B01, "crouch blockstun"), (0x4600, "hitstun")):
    check(f"close, he is in {what}: fireballs allowed",
          mask(fighter(), fighter(y=120.0, action=act)) is None)
check("150 away: fireballs allowed", mask(fighter(), fighter(y=150.0)) is None)


class SeenEnv:
    def __init__(self, me, opp):
        self.me, self.opp = me, opp

    def seen(self):
        return self.me, self.opp

    def _incoming(self):
        return None


a = bot.allowed(SeenEnv(fighter(stamina=10.0), fighter(y=120.0)))
check("allowed(): low stamina + close = only '1' left",
      a is not None and [bool(x) for x in a] == [True, False, False, False, False],
      None if a is None else [bool(x) for x in a])
bot.FIREBALL_RULES = False
check("FIREBALL_RULES off: no mask", bot.fireball_mask(fighter(stamina=0.0), fighter(y=50.0)) is None)
check("FIREBALL_RULES off on one bot leaves the class on", PolicyBot.FIREBALL_RULES is True)

print()
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
