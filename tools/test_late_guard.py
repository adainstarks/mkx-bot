"""The late guard answers only an attack he began after the pick (12-11 22:2x, Env._late_key).

    python tools/test_late_guard.py
"""
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.sensory import AttackProps, Recovery  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, SO = "char_scorpion_a", "char_sonya_a"
KEY, S = 0x1234, 50          # his attack: its record key and the tick it began


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(action=0x0000, y=0.0, name=SC, phase=0, move_hash=0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0, action=action, flags=0,
                   phase=phase, move_hash=move_hash)


class Script:
    """The bot stands free; he begins an attack (start-up 10, reach 200) at tick S, 100 away."""
    def __init__(self, attack=True):
        self.f, self.attack = 0, attack

    def frame(self):
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        opp = (fighter(0x5200, 100.0, SO, 1, 0x77) if self.attack and self.f >= S
               else fighter(y=100.0, name=SO))
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(), p2=opp)

    def trait(self, idx):
        return "trait_sonya1"


class Pad:
    kind = "test"

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        pass

    def release(self):
        pass

    def tap(self, *a, **k):
        pass


class Rec:
    def recovery(self, idx, now):
        if idx != 1 or now < S:
            return None
        p = AttackProps(key=1, start=10, end=20, miss=0, hit=0, block=0, victim_hit=0, victim_block=0,
                        damage=0.0, block_damage=0.0, block_req=0, reach=200.0)
        return Recovery(move=KEY, started=S, props=p, reached=None, since=now - S, left=None, reached_tick=None)


def env_at(tick, attack=True):
    sc = Script(attack)
    e = Env(sc, Pad(), net_delay=3)
    e.sync()
    while e.state.frame < tick:
        e.next_frame()
    e._sensory = Rec()
    return e


e = env_at(S + 2)
k = e._his_attack_key()
check("the attack he is in is named by its record and start", k == (KEY, S), str(k))
check("his hit lands first: the guard is due", e._press_guard_due(30))
check("the same attack, already there at the pick: skipped", not e._press_guard_due(30, skip=k) and e.late_skips == 1,
      f"skips {e.late_skips}")
check("skipped again: counted once", not e._press_guard_due(30, skip=k) and e.late_skips == 1)
check("another attack than the one at the pick: due", e._press_guard_due(30, skip=(KEY, S - 40)))
check("ours lands first: not due", not e._press_guard_due(0, skip=None))
e2 = env_at(S + 2, attack=False)
check("he is not attacking: no key", e2._his_attack_key() is None)
check("off by default", Env.late_guard is False and Env._late_key is None)

src = open(_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "mkx", "env.py"),
           encoding="utf-8").read()
check("both late checks pass the pick's attack", src.count("skip=self._late_key") == 2)
check("the key is taken when the pick starts and cleared after", "self._late_key = self._his_attack_key()" in src
      and src.count("self._late_key = None") >= 1)

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
