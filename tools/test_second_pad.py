"""Checks for player 2's rolled motions (12-12, docs/PARTNERS.md; actions.second_pad_frames, Env.second_pad).

A copy's second pad reads special motions differently from the first (tools/p2_motion_lab.py, 3 of 3 each): d,b
needs d,db,b and b,f the roll b,db,d,df,f. Checks, no game needed:
- the plan: every step keeps its frame count; Hellfire Scorpion's specials, hit-confirm cancels and routes roll
  as the lab's working forms; moves without d->b or b->f are untouched; the anti-air aura's short motion too;
- the Env (one fake copy in lockstep, fighters idle): with second_pad the pad gets the rolled frames, without it
  (the bot, player 1) the frames as written.

    "C:\\Program Files\\Python312\\python.exe" tools/test_second_pad.py
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
_sys.argv = [_sys.argv[0]]

from mkx.actions import Macro, _word, action_set, aura_antiair, macro, second_pad_frames  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC = "char_scorpion_a"
MACROS = {m.name: m for m in action_set(SC, "Hellfire")}


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def words(steps, second=True, holds=1):
    """The frames a step list plays (hold steps counted as `holds` frames), as direction words with + buttons."""
    plan = second_pad_frames(steps) if second else [None] * len(steps)
    out = []
    for st, p in zip(steps, plan):
        b = f"+{int(st.buttons)}" if int(st.buttons) else ""
        n = holds if st.until_hit or st.until_free else st.frames
        if p is None:
            out += [_word(st) + b] * n
        else:
            out += ["(" + _word(x) + ")" for x in p[0]]
            out += [_word(x) + b for x in p[1]][:n]
    return out


# --- the plan --------------------------------------------------------------------------------------------------
for m in MACROS.values():
    plan = second_pad_frames(m.steps)
    bad = [i for i, (st, p) in enumerate(zip(m.steps, plan)) if p is not None and len(p[1]) != st.frames]
    if bad:
        check(f"{m.name}: every step keeps its frame count", False, f"steps {bad}")
check("every macro's steps keep their frame counts", not any("frame count" in f for f in FAILS))

QCB = ["d", "d", "d+b", "b"]
for name, btn in (("hellfire", 2), ("ex_hellfire", 18), ("teleport", 4), ("ex_teleport", 20), ("fireball", 1),
                  ("ex_fireball", 17), ("flame_aura", 8), ("ex_flame_aura", 24)):
    w = words(MACROS[name].steps)
    check(f"{name}: d d db b then b+button", w[:7] == QCB + [f"b+{btn}"] * 3, " ".join(w[:7]))
for name, btn in (("spear", 1), ("ex_spear", 17), ("takedown", 8)):
    w = words(MACROS[name].steps)
    check(f"{name}: b db d df then f+button", w[:7] == ["b", "d+b", "d", "d+f"] + [f"f+{btn}"] * 3, " ".join(w[:7]))
for name in ("3", "4", "b1", "b3", "f3", "1,1", "1,2", "R_b3"):
    w = words(MACROS[name].steps)
    k = w.index("f+1") if "f+1" in w else -1
    check(f"{name}: the held back, then the roll (3 frames more), then f+1",
          k >= 4 and w[k - 4:k] == ["b", "(d+b)", "(d)", "(d+f)"], " ".join(w[max(0, k - 5):k + 1]))
w = words(MACROS["b+3~spear"].steps)
check("b+3~spear: b db d df, the held forward, f+1 (no frame more)",
      "b d+b d d+f f f+1" in " ".join(w), " ".join(w))
w = words(MACROS["fbc"].steps)
check("fbc: the fireball rolled, the run as written", " ".join(w).startswith("n " * 60 + "d d d+b b b+1 b+1 b+1")
      and " ".join(w).endswith("n+1 n+1 n+1 n+1 n+1 n+1 f+1 f+1 n+1 n+1 " + "f+17 " * 7 + "f+17 " + "n " * 29 + "n"),
      " ".join(w[58:]))
for name in ("R_aura_21", "R_tele", "R_123", "2,1~aura", "1,2,3~tele", "f+4~spear", "oki_hf"):
    w = " ".join(words(MACROS[name].steps))
    ok = " d b" not in " " + w and "b f" not in w and "b f+" not in w and " d b+" not in " " + w
    check(f"{name}: no d->b or b->f left unrolled", ok, w[:160])
same = [n for n, m in MACROS.items() if not any(
    _word(a) + ">" + _word(b) in ("d>b", "b>f") for a, b in zip(m.steps, m.steps[1:]))
    and any(p is not None for p in second_pad_frames(m.steps))]
check("moves without d->b or b->f are untouched", not same, ", ".join(same))
for k, want in ((0, "d d d+b b b+8"), (2, "d d+b b+8"), (1, "d (d+b) b+8")):
    aa = aura_antiair(SC, "Hellfire", motion=k)
    w = " ".join(words(aa[0].steps)[:5 if k == 0 else 3])
    check(f"anti-air aura, motion {k}: {want}", w == want, w)
check("a plain back of 1 frame before f+1: the whole roll before the press",
      words(macro("t", ("b", 1), ("f+1", 3)).steps) == ["b", "(d+b)", "(d)", "(d+f)", "f+1", "f+1", "f+1"],
      " ".join(words(macro("t", ("b", 1), ("f+1", 3)).steps)))
check("the first pad's frames as written", words(MACROS["spear"].steps, second=False)[:7]
      == ["b", "b", "f", "f", "f+1", "f+1", "f+1"])


# --- the Env -----------------------------------------------------------------------------------------------------
def fighter(y):
    return Fighter(name=SC, life=1.0, meter=1.0, stamina=100.0, x=0.0, y=y, z=0.0, action=0x0000, flags=0,
                   phase=0, move_hash=0)


class Game:
    def __init__(self):
        self.f, self.pad = 1000, (0, 0)
        self.inputs = {}

    def state(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(0.0), p2=fighter(220.0))

    def ack(self, frame):
        if frame >= self.f:
            self.inputs[self.f + 1] = self.pad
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

    def __init__(self, game):
        self.game = game

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.game.pad = (int(direction), int(buttons))

    def release(self):
        self.set()

    release_now = release

    def tap(self, *a, **k):
        pass

    def close(self):
        pass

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


NAMES = {0: "n", int(Dir.DOWN): "d", int(Dir.LEFT): "b", int(Dir.RIGHT): "f", int(Dir.DOWN | Dir.LEFT): "d+b",
         int(Dir.DOWN | Dir.RIGHT): "d+f"}


def played(m, second):
    """The frames the copy took while the Env played m (player 1's side: facing right, b = left)."""
    game = Game()
    env = Env(Reader(game), Pad(game), me=0, n_actions=len(MACROS), extra_features=True, lockstep=True)
    env.second_pad = second
    env.sync()
    env._sensory = NoSense()
    f0 = game.f
    env.run(m, 0)
    seq = [game.inputs[f] for f in sorted(game.inputs) if f > f0]
    out = [NAMES.get(d, str(d)) + (f"+{b}" if b else "") for d, b in seq]
    while out and out[0] == "n":
        out.pop(0)
    while out and out[-1] == "n":
        out.pop()
    return out


for name, second, want in (
        ("hellfire", False, "d d b b b+2 b+2 b+2"),
        ("hellfire", True, "d d d+b b b+2 b+2 b+2"),
        ("ex_teleport", True, "d d d+b b b+20 b+20 b+20"),
        ("spear", False, "b b f f f+1 f+1 f+1"),
        ("spear", True, "b d+b d d+f f+1 f+1 f+1"),
        ("takedown", True, "b d+b d d+f f+8 f+8 f+8"),
        ("dash_f", True, "f f n n f f"),
        ("b2", True, "b+2 b+2 b+2")):
    got = " ".join(played(MACROS[name], second))
    check(f"Env {'second' if second else 'first'} pad plays {name}: {want}", got == want, got)
got = " ".join(played(macro("t", ("b", 1), ("f+1", 3), ("n", 2)), True))
check("Env second pad: the roll before a forward press (b 1, f+1)", got == "b d+b d d+f f+1 f+1 f+1", got)

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
