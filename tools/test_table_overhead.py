"""12-10: the guard stands for an attack the game labels 'none' (or blank) when
the move table's level for his move is overhead: Inferno Scorpion's Minion Drop (9 hits on the crouch-blocking
bot in one round), Alien's Command Drone. Fake game states. python tools/test_table_overhead.py"""
import os as _os
import sys as _sys
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from mkx import movedata  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState, _BLOCK_NAMES  # noqa: E402

FAILS = []
def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)

NONE, LOW, MID, OVERHEAD = _BLOCK_NAMES.index("none"), 2, 1, 3
def hash_of(char, func):
    return next(h for h, e in movedata._hashes(char).items() if e.get("func") == func)
DROP = hash_of("char_scorpion_b", "pFuncMinionDrop")
GRAB = hash_of("char_scorpion_b", "pFuncMinionGrab")
CHARGE = hash_of("char_scorpion_b", "pFuncMinionCharge")
DRONE = hash_of("char_alien_a", "pFuncCommandDrone")

class Script:
    def __init__(self, name="char_scorpion_b", act=0x5200, req=NONE, h=DROP, gap=450.0, z=0.0):
        self.name, self.act, self.req, self.h, self.gap, self.z = name, act, req, h, gap, z
        self.f, self.end = 499, 560
    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f
    def clock(self):
        f = self.frame()
        return f, f
    def read(self):
        me = Fighter(name="char_scorpion_a", life=1.0, meter=0.0, stamina=100.0, x=0.0, y=0.0, z=0.0,
                     action=0x0B00, flags=0, phase=0)
        opp = Fighter(name=self.name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=self.gap, z=self.z,
                      action=self.act, flags=0, phase=1, block_req=self.req, move_hash=self.h)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=opp)

class Pad:
    kind = "test"
    def set(self, direction=Dir.NONE, buttons=Btn.NONE): pass
    def release(self): pass
    def tap(self, *a, **k): pass

def threat(**kw):
    env = Env(Script(**kw), Pad())
    env.sync()
    while env.state.frame < 512:
        env.next_frame()
    return env.overhead_threat()

check("Minion Drop starting, the game says 'none': stand", threat() is True)
check("... 450 or 200 away alike", threat(gap=200.0) is True)
check("Minion Drop with a blank label (unknown code): stand", threat(req=len(_BLOCK_NAMES) + 3) is True)
check("Alien's Command Drone, 'none': stand", threat(name="char_alien_a", h=DRONE) is True)
check("Minion Grab (the table: low), 'none': no stand", threat(h=GRAB) is False)
check("Minion Charge (the table: mid), 'none': no stand", threat(h=CHARGE) is False)
check("no move hash, 'none': no stand", threat(h=0) is False)
check("the game's own 'low' wins over the table (Minion Drop hash, label low): no stand", threat(req=LOW) is False)
check("the game's own 'mid' wins: no stand", threat(req=MID) is False)
check("the game's 'overhead' still stands (any move)", threat(req=OVERHEAD, h=GRAB) is True)
check("not attacking (0x0000) with the drop's hash: no stand (no projectile tracked)", threat(act=0x0000) is False)
check("Env.read_block_height is on", Env.read_block_height is True)
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
