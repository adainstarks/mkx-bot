"""Checks for the fight's memory (12-11: mkx/memory.py) and the value gate on it (mkx/pick_value.py, train.py
--value-gate): no game needed.

    "C:\\Program Files\\Python312\\python.exe" tools/test_memory.py
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
_sys.argv = [_sys.argv[0]]

import tempfile  # noqa: E402

import numpy as np  # noqa: E402

from mkx import memory  # noqa: E402
from mkx.pick_value import PickValue, ValueGate  # noqa: E402
from mkx.runner import RAW_COLS, raw_row  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


# live = replayed ----------------------------------------------------------------------------------------------------
rng = np.random.default_rng(5)
SC, SO = "char_scorpion_a", "char_sonya_a"
WORDS = (0x0000, 0x0100, 0x2000, 0x2001, 0x2004, 0x2005, 0x2010, 0x5200, 0x5300, 0x4600, 0x4A00, 0x4B00, 0x0A01, 0x460D, 0x6202)


def fighter(name, w, life, y, h):
    return Fighter(name=name, life=life, meter=.3, stamina=100.0, x=0.0, y=y, z=0.0, action=w, flags=0, phase=1, move_hash=h)


def script(player):
    """A made-up fight: states held for a while, some hits."""
    f, out, life = 5000, [], [1.0, 1.0]
    w, h, left = [0, 0], [0, 0], [1, 1]
    for _ in range(1500):
        f += 1
        for i in (0, 1):
            left[i] -= 1
            if left[i] <= 0:
                w[i], left[i] = int(rng.choice(WORDS)), int(rng.integers(2, 30))
                h[i] = int(rng.integers(1, 2 ** 32 - 1)) if (w[i] >> 8) in (0x52, 0x53) else 0
                if (w[i] >> 8) == 0x46:
                    life[i] = max(.05, life[i] - .03)
        names = (SC, SO) if player == 0 else (SO, SC)
        out.append(GameState(frame=f, ticks=f, timer=99 - (f - 5000) // 60,
                             p1=fighter(names[0], w[0], life[0], 0.0, h[0]),
                             p2=fighter(names[1], w[1], life[1], 100.0 + 50 * np.sin(f / 40), h[1])))
    return out


for player in (0, 1):
    states = script(player)
    live, at, got = memory.FightMemory(SO, "trait_sonya1"), [100, 400, 401, 900, 1499], {}
    rows = []
    for i, s in enumerate(states):
        if i in at:                               # a pick is made on what was seen before this row
            got[i] = live.vector()
        row = raw_row(s, 0, 0)
        rows.append(row)
        live.frame(*memory.sides(row, player))
    raw = np.asarray(rows, np.float32)
    again = memory.replay(raw, player, SO, "trait_sonya1", at)
    check(f"replayed from the record = live, bot is player {player + 1}",
          all(np.allclose(got[i], again[k], atol=1e-5) for k, i in enumerate(at)),
          f"{max(float(np.abs(got[i] - again[k]).max()) for k, i in enumerate(at)):.2g}")
    check("finite and of the stated size", all(np.isfinite(v).all() and len(v) == memory.SIZE for v in got.values()),
          f"{memory.SIZE}")
check("a fresh memory holds the averages of online matches", np.isfinite(memory.FightMemory(SO, "trait_sonya1").vector()).all())


# the gate -----------------------------------------------------------------------------------------------------------
def net(kinds, members, worth, probs, size=6, spread=0.0):
    """Four tiny networks that say: kind i is worth worth[i] % of a bar, picked probs[i] of the time."""
    n, w = len(kinds), {"mu": np.zeros(size), "sd": np.ones(size), "GN": np.array(kinds),
                        "members": np.array(["|".join(m) for m in members]), "step": 7}
    for q in range(4):
        w[f"{q}.b.0.weight"], w[f"{q}.b.0.bias"] = np.zeros((4, size)), np.zeros(4)
        w[f"{q}.b.1.weight"], w[f"{q}.b.1.bias"] = np.zeros(4), np.zeros(4)
        w[f"{q}.v.weight"], w[f"{q}.v.bias"] = np.zeros((2, 4)), np.zeros(2)
        a = np.zeros((n, 2))
        a[:, 0] = np.array(worth) / 10.0 + spread * (q - 1.5) / 10.0 * np.arange(n)
        w[f"{q}.a.weight"], w[f"{q}.a.bias"] = np.zeros((2 * n, 4)), a.ravel()
        w[f"{q}.pi.weight"], w[f"{q}.pi.bias"] = np.zeros((n, 4)), np.log(np.array(probs))
    p = _os.path.join(tempfile.mkdtemp(), "net.npz")
    np.savez(p, **w)
    return PickValue(p)


NAMES = ["wait", "spear", "ex_spear", "d1", "d2", "odd"]
K = ["wait", "spear", "low_poke", "d2"]
M = [["wait"], ["spear", "ex_spear"], ["d1"], ["d2"]]
x, q = np.zeros(6, np.float32), np.array([.5, .9, .8, .1, .2, 0.0])
m = net(K, M, [0.0, -2.0, 3.0, 9.0], [.5, .3, .18, .02])
g = ValueGate(m, NAMES)
check("a poor pick becomes the best kind that the bot also plays there", g.pick(x, q, None, 1) == 3, str(g.last))
check("a kind it hardly ever plays there stays out (nothing is known about it)", NAMES[g.pick(x, q, None, 1)] != "d2")
check("not when that move is not allowed", g.pick(x, q, np.array([1, 1, 1, 0, 1, 1], bool), 1) == 0, str(g.last))
check("a gain under the margin changes nothing", ValueGate(net(K, M, [0.0, .5, 1.2, 0.0], [.5, .3, .18, .02]), NAMES).pick(x, q, None, 1) == 1)
check("four networks that disagree change nothing", ValueGate(
      net(K, M, [0.0, 0.0, 3.0, 0.0], [.5, .3, .18, .02], spread=2.0), NAMES).pick(x, q, None, 1) == 1)
check("the kind's own best move by the network's scores", ValueGate(
      net(K, M, [0.0, 5.0, 0.0, 0.0], [.5, .3, .18, .02]), NAMES).pick(x, q, None, 0) == 1)
check("a pick of no known kind stays", g.pick(x, q, None, 5) == 5)
check("what it changed is counted", g.changed >= 2 and sum(g.by.values()) == g.changed, f"{g.changed} {g.by}")

src = open("train.py", encoding="utf-8").read()
check("train.py has the flag, off by default", '"--value-gate", choices=("on", "off"), default="off"' in src)

print("\n" + ("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
raise SystemExit(1 if FAILS else 0)
