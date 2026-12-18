"""Checks for a partner's Env (12-12, docs/PARTNERS.md: train.py --follow next to the bot's --partner on): the bot's Env
and the partner's on one fake copy, in two threads, through the real tick (mkx/tick.py). No game needed.

The fake copy is in lockstep: frame f is finished and readable until the bot acks it; then it moves on to f+1 with both
pads as they are at that moment (f+1's inputs). Checks:
- every frame the partner set its pad on, that input is the one the copy took for the next frame (as the bot's own);
- the bot met the partner every frame (none late, none alone), and the partner saw every frame once;
- the partner never acks, presses Start or moves the copy on;
- the bot gone: the partner stops (NoFight) once nothing is published for its stall_timeout;
- the partner gone: the bot goes on alone without waiting.

    "C:\\Program Files\\Python312\\python.exe" tools/test_follow.py
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
_sys.argv = [_sys.argv[0]]

import random  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from mkx.actions import action_set  # noqa: E402
from mkx.env import Env, NoFight  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402
from mkx.tick import TickFollower, TickHost  # noqa: E402

FAILS = []
SC = "char_scorpion_a"
MACROS = action_set(SC, "Hellfire")


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(y):
    return Fighter(name=SC, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0, action=0x0000, flags=0,
                   phase=0, move_hash=0)


class Game:
    def __init__(self, f0=1000):
        self.f = f0
        self.p1 = self.p2 = (0, 0)
        self.inputs = {}             # frame -> (p1, p2) the copy took for it
        self.acks = []

    def state(self):
        f = self.f
        return GameState(frame=f, ticks=f, timer=99, p1=fighter(0.0), p2=fighter(220.0))

    def ack(self, frame):
        self.acks.append(frame)
        if frame >= self.f:
            self.inputs[self.f + 1] = (self.p1, self.p2)
            self.f += 1


class Reader:
    def __init__(self, game):
        self.game = game

    def frame(self):
        return self.game.f

    def clock(self):
        return self.game.f, self.game.f

    def read(self):
        return self.game.state()

    def trait(self, idx):
        return "trait_scorpion2"


class Pad:
    kind = "hook"

    def __init__(self, game, side):
        self.game, self.side, self.sets, self.starts = game, side, [], 0

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        v = (int(direction), int(buttons))
        if self.side == 0:
            self.game.p1 = v
        else:
            self.game.p2 = v
        self.sets.append((self.game.f, v))
        if int(buttons) & int(Btn.START):
            self.starts += 1

    def release(self):
        self.set()

    release_now = release

    def tap(self, direction=Dir.NONE, buttons=Btn.NONE, **k):
        if int(buttons) & int(Btn.START):
            self.starts += 1

    def close(self):
        pass


class GatePad(Pad):                  # the bot's: the copy's lockstep gate
    def ack(self, frame):
        self.game.ack(frame)

    def polled(self):
        return self.game.f

    def lockstep(self, on):
        pass


class NoSense:
    def recovery(self, idx, now):
        return None

    def __getattr__(self, name):
        return lambda *a, **k: None


def play(env, until, rng, out, stop_on_nofight=False):
    try:
        env.sync()
        env._sensory = NoSense()
        while env.state.frame < until:
            a = rng.randrange(len(MACROS))
            env.run(MACROS[a], a)
        out["end"] = "done"
    except NoFight as e:
        out["end"] = f"NoFight: {e}"
        out["t_end"] = time.perf_counter()
    except Exception as e:  # noqa: BLE001
        out["end"] = f"error: {e!r}"
        import traceback
        out["tb"] = traceback.format_exc()


def last_sets(sets):
    d = {}
    for f, v in sets:
        d[f] = v
    return d


def run(name, bot_until, partner_until, partner_timeout=0.5, close_at_end=False):
    game = Game()
    host = TickHost(name)
    host.WAIT = 1.0                      # threads share the GIL here: never late for that reason
    p1, p2 = GatePad(game, 0), Pad(game, 1)
    bot = Env(Reader(game), p1, me=0, n_actions=len(MACROS), extra_features=True, net_delay=3, lockstep=True)
    bot.p2 = host
    follower = TickFollower(name)
    part = Env(Reader(game), p2, me=1, n_actions=len(MACROS), extra_features=True, net_delay=3,
               follow=follower, stall_timeout=partner_timeout)
    ob, op = {}, {}
    def partner():
        play(part, partner_until, random.Random(2), op)
        if close_at_end:
            follower.close()             # as train.py's finally does
    tp = threading.Thread(target=partner)
    tb = threading.Thread(target=play, args=(bot, bot_until, random.Random(1), ob))
    tp.start()
    time.sleep(0.05)
    tb.start()
    tb.join(120)
    t_bot_end = time.perf_counter()
    tp.join(120)
    follower.close()
    return game, host, follower, p1, p2, ob, op, t_bot_end


# 1. both play to the end: the bot stops, then the partner notices
name = f"mkx_tick_follow_{int(time.time() * 1000) % 100000}"
game, host, fol, p1, p2, ob, op, t_bot_end = run(name, 1000 + 900, 10 ** 9)
for k, o in (("bot", ob), ("partner", op)):
    if "tb" in o:
        print(f"--- {k} ---\n{o['tb']}")
check("the bot played to the end", ob.get("end") == "done", ob.get("end"))
n = len(game.inputs)
check("the copy moved on 900 frames, only on the bot's acks", n >= 900, f"{n} frames")
ps = last_sets(p2.sets)
bs = last_sets(p1.sets)
pmiss = [f for f, v in ps.items() if f + 1 in game.inputs and game.inputs[f + 1][1] != v]
bmiss = [f for f, v in bs.items() if f + 1 in game.inputs and game.inputs[f + 1][0] != v]
pn = sum(1 for f in ps if f + 1 in game.inputs)
check("every partner input is the one the copy took for the next frame", pn > 800 and not pmiss,
      f"{pn} frames set, {len(pmiss)} not taken: {pmiss[:5]}")
check("(the bot's likewise)", not bmiss, f"{len(bmiss)} not taken")
pressed = sum(1 for f, v in ps.items() if v != (0, 0))
check("the partner pressed something on many frames", pressed > 100, f"{pressed} frames with input")
st = host.stats()
check("the bot met the partner every frame", st["tick_late"] == 0 and st["tick_alone"] == 0 and st["tick_met"] >= n - 1,
      str(st))
check("the partner saw every frame once", fol.skipped == 0, f"skipped {fol.skipped}")
check("the partner never pressed Start", p2.starts == 0, f"{p2.starts}")
check("the partner stopped (NoFight) after the bot", op.get("end", "").startswith("NoFight"), op.get("end"))
if "t_end" in op:
    dt = op["t_end"] - t_bot_end
    check("...within its stall_timeout of the bot's last frame", 0.3 < dt < 1.5, f"{dt:.2f} s")

# 2. the partner stops early (its own end): the bot goes on alone, without waiting
name2 = name + "b"
game, host, fol, p1, p2, ob, op, _ = run(name2, 1000 + 900, 1000 + 300)
st = host.stats()
check("the partner stopped on its own", op.get("end") == "done", op.get("end"))
check("the bot played to the end alone", ob.get("end") == "done" and st["tick_alone"] > 400,
      f"{ob.get('end')}, {st}")
check("...waiting at most GONE frames for it", st["tick_late"] <= TickHost.GONE, str(st))
# 3. the partner stops and says so (train.py's finally: TickFollower.close): the bot never waits for it again
game, host, fol, p1, p2, ob, op, _ = run(name + "c", 1000 + 900, 1000 + 300, close_at_end=True)
st = host.stats()
check("a partner that closes: the bot goes on alone at once", ob.get("end") == "done" and st["tick_late"] == 0
      and st["tick_alone"] > 400, str(st))
print("\nALL OK" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
