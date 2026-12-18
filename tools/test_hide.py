"""Checks for hidden frames on the training copies (12-08, mkx/hide.py, train.py
--hide-frames; the A option of the A + B + C tournament), no game needed:
- Hider: his attack / throw / jump / dash starts out of a free state show k frames
  late (he is shown as the frame before); reactions to the bot show at once and end
  the hold; strings, walking, the rise and landing are not held; a second start in
  the window shows after the first; the frame going back resets; the bot itself and
  the frame are never changed; k = 0 changes nothing
- draw: the same run name gives the same k; the spread follows ONLINE_SPREAD
- Env with --hide-frames: the bot works from the hidden state, the recorder gets
  the true one, opp_hidden() during the hold, his game-AI records unknown then
- train.py: never online or in a takeover; auto is drawn by run name
- RunLoader on a recorded run with hide_frames 3: actions, rewards and the bot's
  own observation columns as with 0; his columns differ on some decisions

    python tools/test_hide.py [--runs DIR]
"""
import argparse
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import hide  # noqa: E402
from mkx.actions import action_set, route  # noqa: E402
from mkx.dataset import RunLoader, read_meta  # noqa: E402
from mkx.env import Env, NoFight, _HiddenSensory  # noqa: E402
from mkx.features import N_SCALAR, PER_FIGHTER  # noqa: E402
from mkx.hide import Hider  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, default=Path(r"C:\Users\adain\mkx-bot\data\runs"))
a = ap.parse_args()


def F(action=0x0000, move_hash=0, y=300.0, name="char_shinnok_f", life=1.0):
    return Fighter(name=name, life=life, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=0, move_hash=move_hash)


ME = F(name="char_scorpion_a", y=0.0)


def run_seq(opp_by_frame, k=3, me=0):
    """frame -> his fighter; returns frame -> (shown kind, shown hash, held)"""
    h = Hider(me, k)
    out = {}
    for f in sorted(opp_by_frame):
        o = opp_by_frame[f]
        s = GameState(frame=f, ticks=f, timer=99, p1=ME if me == 0 else o, p2=o if me == 0 else ME)
        t = h.apply(s)
        shown = t.p2 if me == 0 else t.p1
        mine = t.p1 if me == 0 else t.p2
        assert mine is ME and t.frame == f, "the bot's own fighter or the frame changed"
        out[f] = ((shown.action >> 8) & 0xFF, shown.move_hash, shown is not o, h.holding)
    return out


# -- Hider ---------------------------------------------------------------------------
seq = {f: F() for f in range(1, 10)}
seq.update({f: F(0x5200, 0xAAAA) for f in range(10, 16)})
o = run_seq(seq)
check("attack start: shown late for 3 frames (frames 10-12 show him neutral)",
      [o[f][0] for f in range(9, 15)], [0x00, 0x00, 0x00, 0x00, 0x52, 0x52])
check("attack start: held flag and holding during the hold",
      [(o[f][2], o[f][3]) for f in (10, 12, 13)], [(True, True), (True, True), (False, False)])

seq = {f: F() for f in range(1, 21)}
seq[21] = F(0x5200, 0xBBBB)
seq[22] = F(0x4600, 0x4646)
seq[23] = F(0x4600, 0x4646)
o = run_seq(seq)
check("a reaction to the bot shows at once and ends the hold", [o[f][:2] for f in (21, 22, 23)],
      [(0x00, 0), (0x46, 0x4646), (0x46, 0x4646)])

seq = {f: F() for f in range(1, 30)}
seq.update({30: F(0x5200, 0xC), 31: F(0x5200, 0xC), 32: F(0x5200, 0xC), 33: F(0x5200, 0xC),
            34: F(0x5200, 0xD), 35: F(0x5300, 0xD)})
o = run_seq(seq)
check("a string's next hit (attack to attack) is not held", [o[f][1] for f in (32, 33, 34, 35)], [0, 0xC, 0xD, 0xD])

seq = {f: F() for f in range(1, 40)}
seq.update({40: F(0x2004), 41: F(0x2005), 42: F(0x2005), 43: F(0x2005), 44: F(0x2005), 45: F(0x0000)})
o = run_seq(seq)
check("jump start held through its first air frames, then shown; landing not held",
      [(o[f][0], o[f][2]) for f in (40, 42, 43, 45)], [(0x00, True), (0x00, True), (0x20, False), (0x00, False)])

seq = {f: F() for f in range(1, 50)}
seq.update({50: F(0x2001), 51: F(0x2000), 52: F(0x2003), 53: F(0x0100), 54: F(0x0B00)})
o = run_seq(seq)
check("walking, the rise, crouch and block are not held", any(o[f][2] for f in range(50, 55)), False)

seq = {f: F() for f in range(1, 60)}
seq.update({60: F(0x5200, 0xE), 61: F(0x0000), 62: F(0x5200, 0xF), 63: F(0x5200, 0xF),
            64: F(0x5200, 0xF), 65: F(0x5200, 0xF)})
o = run_seq(seq)
check("two starts in the window: the first shows, then the second",
      [o[f][1] for f in range(60, 66)], [0, 0, 0, 0, 0, 0xF])

seq = {f: F() for f in range(90, 100)}
seq[100] = F(0x5200, 0x1)
o = run_seq(seq)
h = Hider(0, 3)
for f in range(90, 100):
    h.apply(GameState(frame=f, ticks=f, timer=99, p1=ME, p2=F()))
h.apply(GameState(frame=100, ticks=100, timer=99, p1=ME, p2=F(0x5200, 0x1)))
t = h.apply(GameState(frame=5, ticks=5, timer=99, p1=ME, p2=F(0x5200, 0x1)))
check("the fight frame going back resets the hold", (t.p2.move_hash, h.holding), (0x1, False))

seq = {f: F() for f in range(1, 10)}
seq.update({f: F(0x5200, 0xAAAA) for f in range(10, 15)})
o1 = run_seq(seq, me=1)
check("bot on P2: P1 is the one held", [o1[f][0] for f in (10, 12, 13)], [0x00, 0x00, 0x52])
s0 = GameState(frame=10, ticks=10, timer=99, p1=ME, p2=F(0x5200, 0xAAAA))
check("k = 0 gives the state back untouched", Hider(0, 0).apply(s0) is s0, True)
o4 = run_seq(seq, k=1)
check("k = 1: one frame late", [o4[f][0] for f in (10, 11)], [0x00, 0x52])

# -- draw ----------------------------------------------------------------------------
check("draw: the same run name, the same k", hide.draw("1208_1700_winpp_s1") == hide.draw("1208_1700_winpp_s1"), True)
c = Counter(hide.draw(f"run{i}") for i in range(20000))
tot = sum(hide.ONLINE_SPREAD.values())
worst = max(abs(c[k] / 20000 - w / tot) for k, w in hide.ONLINE_SPREAD.items())
check("draw: the spread follows ONLINE_SPREAD (within 1.5 points)", worst < 0.015, True)
print("     draw shares:", {k: round(c[k] / 20000, 3) for k in sorted(c)})


# -- Env -------------------------------------------------------------------------------
class ScriptReader:
    def __init__(self, polls, who):
        self.polls, self.i, self.who, self.p = list(polls), 0, who, None

    def clock(self):
        if self.i >= len(self.polls):
            raise RuntimeError("end of script")
        t, f = self.polls[self.i]
        self.i += 1
        return t, f

    def frame(self):
        return self.clock()[1]

    def ticks(self):
        return self.polls[max(self.i - 1, 0)][0]

    def read(self):
        t, f = self.polls[max(self.i - 1, 0)]
        p1, p2 = self.who(f)
        return GameState(frame=f, ticks=t, timer=99, p1=p1, p2=p2)

    def trait(self, idx):
        return None


class RecPad:
    kind = "test"

    def __init__(self):
        self.sets = []

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *x, **y):
        pass

    def close(self):
        pass


START = 1010


def who(f):
    me = F(name="char_scorpion_a", y=0.0)
    return me, (F(0x5200, 0x5151, y=200.0) if f >= START else F(y=200.0))


class Sens:
    def __init__(self):
        self.calls = []

    def recovery(self, idx, now):
        self.calls.append(("rec", idx))
        return "REC"

    def land_in(self, idx):
        return 7.0

    def obj(self, idx):
        return 1234


polls = [(5000 + k, 1000 + k) for k in range(0, 40)]
env = Env(ScriptReader(polls, who), RecPad(), hide_frames=3)
env._sensory = Sens()
env.sync()
seen, true, hid = {}, {}, {}
try:
    for _ in range(25):
        s = env.next_frame()
        seen[s.frame] = env.state.p2.move_hash
        true[s.frame] = env._true_state.p2.move_hash
        hid[s.frame] = env.opp_hidden()
except NoFight:
    pass
check("env: the bot sees his move 3 frames late", [seen.get(f) for f in range(START - 1, START + 4)],
      [0, 0, 0, 0, 0x5151])
check("env: the true state has it at once", [true.get(f) for f in range(START - 1, START + 2)], [0, 0x5151, 0x5151])
check("env: opp_hidden() during the hold only", [hid.get(f) for f in range(START - 1, START + 4)],
      [False, True, True, True, False])
plain = Env(ScriptReader(polls, who), RecPad())
plain.sync()
for _ in range(12):
    s = plain.next_frame()
check("env without --hide-frames: unchanged", (plain.state.p2.move_hash, plain._true_state is plain.state), (0x5151, True))

rec_states = []
env2 = Env(ScriptReader([(6000 + k, 1000 + k) for k in range(0, 60)], who), RecPad(), hide_frames=3)
env2._sensory = Sens()
env2.sync()
try:
    env2.run(route("test_hold", "w8 1 w4"), on_frame=lambda st, d, b: rec_states.append(
        (st.frame, st.p2.move_hash, env2.state.p2.move_hash)))
except NoFight:
    pass
at = {f: (r, b) for f, r, b in rec_states}
check("env.run: the recorder gets the true state while the bot sees the hidden one",
      at.get(START), (0x5151, 0))
check("env.run: both agree once his move shows", at.get(START + 3), (0x5151, 0x5151))

inner = Sens()
fake_env = SimpleNamespace(me=0, opp_hidden=lambda: True)
hs = _HiddenSensory(inner, fake_env)
check("hidden records: his recovery and landing unknown during the hold", (hs.recovery(1, 5), hs.land_in(1)), (None, None))
check("hidden records: the bot's own still read", (hs.recovery(0, 5), hs.land_in(0)), ("REC", 7.0))
fake_env.opp_hidden = lambda: False
check("hidden records: his read again once shown", (hs.recovery(1, 5), hs.land_in(1)), ("REC", 7.0))
check("hidden records: other reads pass through", hs.obj(1), 1234)

# -- train.py ------------------------------------------------------------------------
sys.argv = ["train.py"]
import train  # noqa: E402

base = dict(online=False, takeover=False)
check("train: a number", train.hide_frames_for(SimpleNamespace(hide_frames="3", **base), "r"), 3)
check("train: auto = drawn by run name",
      train.hide_frames_for(SimpleNamespace(hide_frames="auto", **base), "1208_1700_x_s1"), hide.draw("1208_1700_x_s1"))
check("train: never online", train.hide_frames_for(SimpleNamespace(hide_frames="3", online=True, takeover=False), "r"), 0)
check("train: never in a takeover", train.hide_frames_for(SimpleNamespace(hide_frames="auto", online=False, takeover=True), "r"), 0)
try:
    train.hide_frames_for(SimpleNamespace(hide_frames="40", **base), "r")
    bad = "accepted"
except SystemExit:
    bad = "refused"
check("train: out of range refused", bad, "refused")
check("train: the option parses", train.parse_args(["--hide-frames", "auto"]).hide_frames, "auto")

# -- RunLoader on a recorded run ----------------------------------------------------------
macros = [m.name for m in action_set("char_scorpion_a", "Hellfire")]
cand = []
for p in sorted(a.runs.glob("*/meta.json"))[-200:]:
    m = read_meta(p.parent) or {}
    if (m.get("bot") == "policy" and "_online" not in p.parent.name and "_exam" not in p.parent.name
            and not m.get("hide_frames") and any(x in (m.get("opp_char") or "") for x in ("shinnok", "tremor"))
            and len(list(p.parent.glob("chunk_*.npz"))) >= 3):
        cand.append(p.parent)
if not cand:
    print(f"skip loader check: no finished Shinnok / Tremor training run under {a.runs}")
else:
    run = cand[-2] if len(cand) > 1 else cand[-1]
    tmp = Path(tempfile.mkdtemp(prefix="hide_"))
    try:
        dst = tmp / run.name
        shutil.copytree(run, dst)
        base_out = RunLoader(dst, macros, extra=True).poll()
        meta = json.loads((dst / "meta.json").read_text())
        meta["hide_frames"] = 3
        (dst / "meta.json").write_text(json.dumps(meta))
        ld = RunLoader(dst, macros, extra=True)
        hid_out = ld.poll()
        check("loader: hide_frames read from meta", ld.hider.k, 3)
        check("loader: actions, rewards, frames and cuts unchanged",
              all(np.array_equal(base_out[k], hid_out[k]) for k in ("action", "reward", "frames", "cut")), True)
        mine = [0, 2, 4, 7, 12] + list(range(N_SCALAR, N_SCALAR + PER_FIGHTER))
        check("loader: the bot's own columns unchanged", bool(np.array_equal(base_out["obs"][:, mine],
                                                                          hid_out["obs"][:, mine])), True)
        diff = (base_out["obs"] != hid_out["obs"]).any(axis=1)
        check("loader: his columns differ on some decisions", int(diff.sum()) > 0, True)
        print(f"     {run.name}: {ld.hider.starts} starts of his, {ld.hider.held} frames held; "
              f"{int(diff.sum())} of {len(diff)} decisions see something different")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
