"""12-09: mkx.side.probe_side (confirm a guessed side with face-button taps during the
round intro), no game needed: a fake clock drives the fight frame (60 a second).
    python tools/test_side_probe.py"""
import sys
from dataclasses import dataclass
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mkx.pad import Btn  # noqa: E402
from mkx.side import PROBE_LAST_FRAME, intro_quiet, probe_side  # noqa: E402

fails = 0


def expect(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(("ok  " if ok else "FAIL"), name, "" if ok else f"got {got!r} want {want!r}")


@dataclass
class F:
    action: int = 0
    life: float = 1.0


@dataclass
class S:
    frame: int
    p1: F
    p2: F


class Game:
    """Fight frame = start + 60 * seconds on the fake clock. live_at: from that
    frame on player 2 walks (the round started); gone_at: the fight unloads."""

    def __init__(self, start=120, live_at=None, gone_at=None, intro=0x0, life=1.0):
        self.t, self.start = 0.0, start
        self.live_at, self.gone_at, self.intro, self.life = live_at, gone_at, intro, life

    def frame(self):
        return self.start + int(self.t * 60)

    def now(self):
        return self.t

    def sleep(self, dt):
        self.t += max(dt, 0.001)

    def read(self):
        f = self.frame()
        if self.gone_at is not None and f >= self.gone_at:
            return None
        p2 = F(0x2001) if self.live_at is not None and f >= self.live_at else F(self.intro)
        return S(f, F(self.intro, self.life), F(p2.action, self.life))


class Pad:
    def __init__(self, game):
        self.g, self.log, self.down = game, [], False

    def set(self, direction=0, buttons=Btn.NONE):
        self.log.append(("set", self.g.frame(), int(buttons)))
        self.down = bool(buttons)

    def release(self):
        self.log.append(("release", self.g.frame(), 0))
        self.down = False

    def presses(self):
        return [f for k, f, b in self.log if k == "set" and b]


class Finder:
    """Answers `side` once `after` presses have been made (None = never);
    `spect_after`: says spectating after that many presses."""

    def __init__(self, pad, side=None, after=3, spect_after=None):
        self.pad, self.ans, self.after, self.spect_after = pad, side, after, spect_after

    def side(self):
        if self.ans is None:
            return None
        return self.ans if len(self.pad.presses()) >= self.after else None

    def spectating(self):
        return self.spect_after is not None and len(self.pad.presses()) >= self.spect_after


def run(game, finder_kw=None, human=False, **kw):
    pad = Pad(game)
    fd = Finder(pad, **(finder_kw or {}))
    out = probe_side(fd, pad, game.read, lambda: human, now=game.now, sleep=game.sleep, **kw)
    return out, pad


# 1. the guess was right: three taps, answered, every press in a quiet intro, pad released last
g = Game(start=120)
(side, why), pad = run(g, {"side": 1, "after": 3})
expect("right side: answer", (side, why), (1, "answered"))
expect("right side: three taps", len(pad.presses()), 3)
expect("right side: presses before the last intro frame", all(f < PROBE_LAST_FRAME for f in pad.presses()), True)
expect("right side: pad released at the end", pad.log[-1][0], "release")
expect("right side: the button is FP", {b for k, f, b in pad.log if k == "set"}, {int(Btn.FP)})
expect("right side: held 4 frames", pad.log[1][1] - pad.log[0][1] >= 4, True)

# 2. the guess was wrong: the other side answers
g = Game(start=120)
(side, why), pad = run(g, {"side": 0, "after": 3})
expect("wrong side: the other side", side, 0)

# 3. the round goes live at frame 140: no press from then on, no answer -> None
g = Game(start=120, live_at=140)
(side, why), pad = run(g, {"side": None})
expect("live: no press at or after frame 140", all(f < 140 for f in pad.presses()), True)
expect("live: stopped because the round is live", why.startswith("the round is live"), True)
expect("live: no side", side, None)

# 4. too late in the intro: no press at all
g = Game(start=205)
(side, why), pad = run(g, {"side": 1})
expect("late: no press", pad.presses(), [])
expect("late: why", why.startswith("too late in the intro"), True)

# 5. the person has the pad: no press (their own presses are the evidence)
g = Game(start=120)
(side, why), pad = run(g, {"side": 1}, human=True)
expect("person: no press", pad.presses(), [])
expect("person: why", why, "the person has the pad")

# 6. nothing answers: exactly six taps, then None
g = Game(start=60)
(side, why), pad = run(g, {"side": None})
expect("no answer: six taps", len(pad.presses()), 6)
expect("no answer: result", (side, why), (None, "6 taps, no answer"))
expect("no answer: all before frame 200", max(pad.presses()) < PROBE_LAST_FRAME, True)

# 7. a fight we only watch: the finder says spectating
g = Game(start=60)
(side, why), pad = run(g, {"side": None, "spect_after": 5})
expect("spectating: result", (side, why), (None, "not our fight"))

# 8. the fight unloads during a tap: None, pad released
g = Game(start=120, gone_at=126)
(side, why), pad = run(g, {"side": None})
expect("gone: why", why, "no fight")
expect("gone: pad released", pad.log[-1][0], "release")

# 9. the round-intro state 0x14201 is quiet: taps go out
g = Game(start=120, intro=0x14201)
(side, why), pad = run(g, {"side": 1, "after": 2})
expect("intro state: answered", side, 1)
expect("intro state: two taps", len(pad.presses()), 2)

# 10. a fighter below full life (a round already under way): no press
g = Game(start=120, life=0.8)
(side, why), pad = run(g, {"side": 1})
expect("hurt: no press", pad.presses(), [])

# 11. the answer comes in the settle wait after the last tap
class LateFinder(Finder):
    def side(self):
        return 1 if len(self.pad.presses()) >= 6 and self.pad.g.t > self.t6 + 0.1 else None


g = Game(start=40)
pad = Pad(g)
fd = LateFinder(pad, side=1)
fd.t6 = 0.8
side, why = probe_side(fd, pad, g.read, lambda: False, now=g.now, sleep=g.sleep)
expect("settle: late answer counted", side, 1)

# 12. intro_quiet by itself
expect("quiet: intro", intro_quiet(S(100, F(0), F(0x14201))), "")
expect("quiet: walking", intro_quiet(S(100, F(0), F(0x2001))) != "", True)
expect("quiet: none", intro_quiet(None), "no fight")

# 13. run_bot calls before_pick before the bot's own picks only, resyncs after a probe,
#     and stops if the probe found the other side (wrong_side() in train.py's stop)
from types import SimpleNamespace  # noqa: E402
from mkx.env import Outcome  # noqa: E402
from mkx.runner import Tally, run_bot  # noqa: E402


class RPad:
    def release(self):
        pass


class REnv:
    def __init__(self):
        self.t, self.syncs, self.missed, self.pad, self.picks = 0, 0, 0, RPad(), []

    def sync(self):
        self.syncs += 1

    def obs(self):
        return 0

    def run(self, macro, a, on_frame=None):
        for _ in range(10):
            if on_frame is not None:
                on_frame(None, 0, 0)
            self.t += 1
        return Outcome(reward=0.0, dealt=0.0, taken=0.0, frames=10, state=None, ko=0)


calls = []
env = REnv()
bot = SimpleNamespace(macros=[SimpleNamespace(name="wait"), SimpleNamespace(name="2")],
                      act=lambda e: (e.picks.append(e.t), 1)[1])
state = {"other": False}


def bp():
    calls.append(env.t)
    if env.t == 20:                   # the bot's first own pick: the probe presses, finds the other side
        state["other"] = True
        return True
    return False


syncs0 = env.syncs
run_bot(env, bot, 100 / 60, None, report_every=1e9, human=lambda: env.t < 20,
        stop=lambda: state["other"], tally=Tally(), before_pick=bp)
expect("run_bot: no before_pick while the person has the pad", calls, [20])
expect("run_bot: resynced after the probe pressed", env.syncs - syncs0 >= 2, True)
expect("run_bot: stopped before any pick of the bot's", env.picks, [])

calls.clear()
env2 = REnv()
env = env2
state["other"] = False
run_bot(env2, bot, 50 / 60, None, report_every=1e9, tally=Tally(), before_pick=lambda: (calls.append(env2.t), False)[1])
expect("run_bot: before_pick before every pick when nobody holds the pad", calls, [0, 10, 20, 30, 40])
expect("run_bot: the bot picked each time", env2.picks, [0, 10, 20, 30, 40])

# 14. train.py has the switch
import train  # noqa: E402
expect("--no-side-probe parses", (train.parse_args([]).no_side_probe, train.parse_args(["--no-side-probe"]).no_side_probe),
       (False, True))

print("all ok" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
