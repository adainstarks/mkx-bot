"""Checks for the dead-fight guards (12-06), no game needed:
- jump_to_practice.fight_alive: a fight with both fighters at y 0 on every
  frame (or no state) is dead, one fighter off 0 on any frame is alive
- a jump that ends in a dead fight raises (so train_copies counts it failed
  and relaunches after 2), with 'dead fight' in the message, and the
  launcher's first jump retries on it
- the watchdog's reason for a dead fight starts with "the game", which
  run_copy relaunches the copy for
    python tools/test_dead_fight.py"""
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import jump_to_practice as jp  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  {detail}"))


class Reader:
    def __init__(self, ys):
        self.ys, self.i = ys, 0

    def read(self):
        y = self.ys[min(self.i, len(self.ys) - 1)]
        self.i += 1
        if y is None:
            return None
        return NS(p1=NS(y=y[0]), p2=NS(y=y[1]), frame=self.i)


check("both at y 0 the whole time: dead", not jp.fight_alive(Reader([(0.0, 0.0)]), seconds=0.3))
check("no state at all: dead", not jp.fight_alive(Reader([None]), seconds=0.3))
check("fighters at real spots: alive", jp.fight_alive(Reader([(436.9, 184.7)]), seconds=0.3))
check("a few dead frames first, then spawned: alive",
      jp.fight_alive(Reader([(0.0, 0.0)] * 5 + [(400.0, 700.0)]), seconds=1.0))
check("one fighter off 0 is enough (the other may stand at 0)", jp.fight_alive(Reader([(0.0, 250.0)]), seconds=0.3))
src = (ROOT / "tools" / "jump_to_practice.py").read_text()
check("the jump raises 'dead fight' when the fight is not alive",
      re.search(r"if not fight_alive\(reader\):\n(?:[ ]{8}[^\n]*\n){0,4}?[ ]{8}raise SystemExit\(f\"dead fight",
                src) is not None)
check("  and its message carries what the setup waits on (12-08, mkx/loadwait.summary)",
      re.search(r"if not fight_alive\(reader\):\n(?:[ ]{8}[^\n]*\n){0,3}?[ ]{8}out\[\"wait\"\] = loadwait\.summary\(proc\)",
                src) is not None)
lsrc = (ROOT / "tools" / "launch_copy.py").read_text()
check("the launcher's first jump retries once on a dead fight", 'if "dead fight" in str(e):' in lsrc)
tsrc = (ROOT / "tools" / "train_copies.py").read_text()
m = re.search(r'return end\("(the game\'s fight is dead[^"]*)"\)', tsrc)
check("the watchdog ends a block on a dead fight", m is not None)
check("  with a reason run_copy relaunches for (starts with 'the game')",
      m is not None and m.group(1).startswith(("the game", "its launcher")))
check("  run_copy relaunches on reasons starting 'the game'",
      'why.startswith(("the game", "its launcher"))' in tsrc)
check("a relaunch that reaches no fight closes the game(s) it started (no dead copy left holding memory)",
      "close_launched(log_path.read_text(" in tsrc and "(?:spawned|copy started): pid" in tsrc)
check("the launcher gives up after the first dead fight (12-14: the second jump was dead 31 of 31)",
      "if dead >= 1:" in lsrc and "giving up on this copy" in lsrc)
jsrc = (ROOT / "tools" / "jump_to_practice.py").read_text()
check("the dummy watch checks for a dead fight early (alive_check) instead of waiting out dummy_timeout",
      "alive_check: float = 6.0" in jsrc and 'out["dead_early"]' in jsrc and "checked_alive = True" in jsrc)
print()
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
