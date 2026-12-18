"""Checks for the per-fight stats rows (12-04 evening), no game needed.

Online a train.py run lasts until the fight unloads, so it ends inside a
phase (NoFight). These check that run_bot's totals survive that
(tally=), that the person's decisions are counted apart, that a stats row
reports the counters as differences, and that --online turns
--fight-stats on.

    python tools/test_fight_stats.py
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train  # noqa: E402
from mkx.env import NoFight, Outcome  # noqa: E402
from mkx.runner import Tally, run_bot  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


class Pad:
    def release(self):
        pass


class FightEnv:
    """Plays `n` decisions of 10 frames each, then the fight unloads."""

    def __init__(self, n):
        self.n, self.done, self.missed, self.pad = n, 0, 0, Pad()

    def sync(self):
        pass

    def obs(self):
        return 0

    def run(self, macro, a, on_frame=None):
        if self.done >= self.n:
            raise NoFight("fight unloaded")
        for _ in range(10):
            if on_frame is not None:
                on_frame(None, 0, 0)
        self.done += 1
        return Outcome(reward=0.0, dealt=0.01, taken=0.02, frames=10, state=None, ko=0)


bot = SimpleNamespace(macros=[SimpleNamespace(name="wait"), SimpleNamespace(name="1")],
                      act=lambda env: 1)

# 1. the fight unloads inside a phase: the caller's tally still has it all
env = FightEnv(7)
person_turns = {3, 4}                       # the person has the pad in decisions 3 and 4
t = Tally()
try:
    run_bot(env, bot, 60.0, None, report_every=1e9, human=lambda: env.done in person_turns, tally=t)
    check("NoFight reached the caller", False, True)
except NoFight as e:
    check("NoFight reached the caller", str(e), "fight unloaded")
check("decisions kept", t.decisions, 7)
check("frames kept", t.frames, 70)
check("person decisions", t.person, 2)
check("person frames", t.person_frames, 20)
check("person dealt", round(t.person_dealt, 3), 0.02)
check("person taken", round(t.person_taken, 3), 0.04)

# 2. without tally= run_bot works as before (returns its own totals)
env = FightEnv(1000)
t2 = run_bot(env, bot, 1.0, None, report_every=1e9)
check("own tally, 60 frames asked", (t2.decisions, t2.frames, t2.person), (6, 60, 0))

# 3. a stats row reports differences from the phase start
counters = dict(missed=5, early_links=1, rewinds=2, breakers=0, interrupts=3, press_guards=1,
                throws_seen=2, throws_escaped=1, block_confirms=4, hit_branches=1,
                confirm_misses=0, near_misses=2, ready_waits=6, ready_drops=1)
env = SimpleNamespace(int_log=[("a", 1)], throw_log=[("front", 0, 0, True)] * 2, combo_hist=[],
                      low_life_line=lambda: 0.25, **counters)
pbot = SimpleNamespace(masked_top=10, masked_xray=1, masked_stuff=0, stuff_applied=0,
                       masked_fbc=2, masked_fireball=0, policy=SimpleNamespace(step=123), epsilon=0.0)
c0 = train.phase_counters(env, pbot)
env.block_confirms += 3
env.hit_branches += 2
env.near_misses += 1
env.ready_waits += 4
env.ready_drops += 2
env.throws_seen += 1
env.throws_escaped += 1
env.throw_log.append(("back", 7, 2, True))
env.int_log += [("b", 2), ("c", 3)]
env.missed += 9
pbot.masked_top += 5
pbot.masked_fbc += 1
t = Tally()
for i in range(4):
    out = Outcome(reward=0.0, dealt=0.1, taken=0.05, frames=900, state=None, ko=0)
    t.add(out)
    if i == 0:
        t.add_person(out)
row = train.stats_row("eval", t, c0, env, pbot, person=True)
check("fbc_confirms", row["fbc_confirms"], [3, 2, 0, 1])
check("ready", row["ready"], [4, 2])
check("throws / escaped", (row["throws"], row["throws_escaped"]), (1, 1))
check("throw_log is this phase's", row["throw_log"], [("back", 7, 2, True)])
check("int_log is this phase's", row["int_log"], [("b", 2), ("c", 3)])
check("missed", row["missed"], 9)
check("out_of_reach / fbc picks", (row["out_of_reach_picks"], row["fbc_low_stamina_picks"]), (5, 1))
check("frames / minutes", (row["frames"], row["minutes"]), (3600, 1.0))
check("dealt / taken per min", (row["dealt_per_min"], row["taken_per_min"]), (0.4, 0.2))
check("step / decisions", (row["step"], row["decisions"]), (123, 4))
check("person", row["person"], {"decisions": 1, "minutes": 0.25, "dealt": 0.1, "taken": 0.05})
check("no person block offline", "person" in train.stats_row("eval", t, c0, env, pbot), False)

# 4. written as one JSON line, cut-short note in the printed line
with tempfile.TemporaryDirectory() as d:
    curve = Path(d) / "curve.jsonl"
    row.update(partial=True, end="fight unloaded")
    train.write_stats_row(curve, row, gate=False)
    lines = curve.read_text().splitlines()
    back = json.loads(lines[0])
    check("one row written", len(lines), 1)
    check("partial / end", (back["partial"], back["end"]), (True, "fight unloaded"))

# 5. --online turns --fight-stats on; offline it stays off unless asked
check("--online", train.parse_args(["--online"]).fight_stats, True)
check("offline default", train.parse_args([]).fight_stats, False)
check("--fight-stats", train.parse_args(["--fight-stats"]).fight_stats, True)

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
