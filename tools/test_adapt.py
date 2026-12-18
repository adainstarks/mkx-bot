"""Checks for the in-fight adaptation (12-07, mkx/adapt.py FightAdapt, PolicyBot.adapt_mask,
the run_bot hooks, train.py --adapt), no game needed:
 1. outcomes on made-up frames (hit first / landed / traded / blocked / nothing), each
    decided as soon as it can no longer change; picks from far away, into his attack or
    out of a hit are not scored
 2. the stop: 2 of the move's last 3 uses hit first; it ages out after MAX_AGE; it is
    asked for only where picks are scored
 3. PolicyBot: the network's next choice is taken and counted; never everything left out;
    random picks respect it; off = nothing changes
 4. run_bot: every frame and pick reaches it; a pick a person took over is dropped
 5. train.py: --adapt auto by default, auto = on online / in a takeover; stats row counters
 6. replay of the recorded online fights 12-04..12-07 (read only, low priority): every
    scored pick's outcome equals an independent numpy count (scratchpad adapt_check.py's
    way), and which picks the live rule would have stopped

    "C:\\Program Files\\Python312\\python.exe" tools/test_adapt.py [--no-replay]
"""
import json
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.adapt import FightAdapt  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Outcome  # noqa: E402
from mkx.runner import Tally, run_bot  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


NEU, ATK, HIT, BLK = 0x00, 0x52, 0x46, 0x4A


def use(fa, name, me_hit=None, op_hit=None, op_block=None, me_block=None, frames=60, gap=100.0,
        op0=NEU, me0=NEU, stop_at=None):
    """The bot picks `name` and `frames` frames follow: the bot attacks from frame 1; a hit
    on it at me_hit (15 frames of 0x46), on him at op_hit; he blocks at op_block (one 0x46
    frame, then blockstun); the bot blocks at me_block. Returns the pick's frame index."""
    s = fa.pick(name)
    me = [me0] + [ATK] * (frames - 1)
    op = [op0] + [NEU] * (frames - 1)
    for t0, seq, kinds in ((me_hit, me, [HIT] * 15), (op_hit, op, [HIT] * 15),
                           (op_block, op, [HIT] + [BLK] * 12), (me_block, me, [HIT] + [BLK] * 12)):
        if t0 is not None:
            seq[t0:t0 + len(kinds)] = kinds
    for i in range(frames if stop_at is None else stop_at):
        fa.feed(me[i], op[i], gap)
    return s


def neutral(fa, n, gap=100.0, op=NEU, me=NEU):
    for _ in range(n):
        fa.feed(me, op, gap)


def outcome(**kw):
    fa = FightAdapt({"2"})
    fa.trace = []
    neutral(fa, 3)
    use(fa, "2", **kw)
    return [w for _, _, w in fa.trace]


# 1. outcomes ------------------------------------------------------------------------------
check("hit first", outcome(me_hit=8), ["hit first"])
check("landed", outcome(op_hit=12), ["landed"])
check("traded (his hit 3 frames after the bot's)", outcome(op_hit=10, me_hit=13), ["traded"])
check("6 frames apart is not a trade: landed", outcome(op_hit=10, me_hit=16), ["landed"])
check("6 frames apart the other way: hit first", outcome(me_hit=10, op_hit=16), ["hit first"])
check("he blocked", outcome(op_block=10), ["blocked"])
check("blocked, then hit: hit first", outcome(op_block=8, me_hit=25), ["hit first"])
check("the bot blocking his move is no hit on the bot", outcome(me_block=9), ["nothing"])
check("nothing", outcome(), ["nothing"])
check("a hit after the window (frame 45) does not count", outcome(me_hit=45), ["nothing"])
check("a hit on frame 44 counts", outcome(me_hit=44), ["hit first"])
check("from 300 away: not scored", outcome(me_hit=8, gap=300.0), [])
check("he is attacking on its first frame: not scored", outcome(me_hit=8, op0=ATK), [])
check("the bot is in a hit on its first frame: not scored", outcome(me_hit=8, me0=HIT), [])
check("he is in blockstun: not scored", outcome(me_hit=8, op0=BLK), [])
fa = FightAdapt({"2"})
check("a move not scored: pick() gives None", fa.pick("crouch"), None)


def resolved_after(n, **kw):
    fa = FightAdapt({"2"})
    fa.trace = []
    neutral(fa, 3)
    use(fa, "2", stop_at=n, **kw)
    return len(fa.trace)


# a hit first is known TRADE + LOOK frames after the hit (the next decision has it)
check("hit on frame 8: known after 18 frames, not 17", (resolved_after(17, me_hit=8), resolved_after(18, me_hit=8)),
      (0, 1))
check("landed on frame 12: known after 22 frames", (resolved_after(21, op_hit=12), resolved_after(22, op_hit=12)),
      (0, 1))
check("nothing: known after 49 frames", (resolved_after(48), resolved_after(49)), (0, 1))
fa = FightAdapt({"2"})
fa.trace = []
neutral(fa, 3)
s = fa.pick("2")
fa.cancel(s)
neutral(fa, 60)
check("a cancelled pick has no outcome", fa.trace, [])

# 2. the stop --------------------------------------------------------------------------------
fa = FightAdapt({"2", "d1"})
neutral(fa, 3)
use(fa, "2", me_hit=8)
check("one hit first: not stopped", fa.stopped(), set())
s1 = use(fa, "d1", op_hit=10)
use(fa, "2", me_hit=9)
check("two hit first of two: '2' stopped", fa.stopped(), {"2"})
check("... counted once, logged", (fa.stops, fa.log[-1][1:]), (1, ("2", ["hit first", "hit first"])))
neutral(fa, 1)
check("stopped_now after a neutral close frame", fa.stopped_now(), {"2"})
neutral(fa, 1, gap=300.0)
check("stopped_now from 300 away: nothing", fa.stopped_now(), set())
neutral(fa, 1, op=ATK)
check("stopped_now while he attacks: nothing", fa.stopped_now(), set())
neutral(fa, 1, me=HIT)
check("stopped_now while the bot is hit: nothing", fa.stopped_now(), set())
neutral(fa, 1, op=HIT)
check("stopped_now in a combo on him: nothing", fa.stopped_now(), set())
neutral(fa, 1)
check("... close and neutral again: stopped", fa.stopped_now(), {"2"})

fa = FightAdapt({"2"})
neutral(fa, 3)
use(fa, "2", me_hit=8)
use(fa, "2", op_hit=12)
check("hit first, landed: not stopped", fa.stopped(), set())
use(fa, "2", me_hit=8)
check("hit first, landed, hit first: stopped", fa.stopped(), {"2"})
use(fa, "2", op_block=10)
check("landed, hit first, blocked (last 3): not stopped", fa.stopped(), set())

fa = FightAdapt({"2"})
neutral(fa, 3)
first = use(fa, "2", me_hit=8)
use(fa, "2", me_hit=8)
check("stopped", fa.stopped(), {"2"})
neutral(fa, first + FightAdapt.MAX_AGE - fa.now)
check(f"{FightAdapt.MAX_AGE} frames after the first use: still stopped", fa.stopped(), {"2"})
neutral(fa, 1)
check("one frame later the first use is too old: not stopped", fa.stopped(), set())
check("the frame lists are trimmed", (fa.base > 0, len(fa.kinds_me) < 2100), (True, True))
use(fa, "2", me_hit=8)
check("one new hit first (both old uses too old): not stopped", fa.stopped(), set())
use(fa, "2", me_hit=8)
check("after the trim outcomes still work: two new ones stop it again", fa.stopped(), {"2"})

# 3. PolicyBot -----------------------------------------------------------------------------
macros = action_set("char_scorpion_a", "Hellfire")
names = [m.name for m in macros]
scored = train.adapt_scored("char_scorpion_a", "Hellfire", macros)
check("scored: 2, d1, b+3,2, throws; not block, crouch, wait, specials",
      [n in scored for n in ("2", "d+1", "b+3,2", "throw", "throw_f", "block", "crouch", "wait", "ex_spear")]
      if "d+1" in names else [n in scored for n in ("2", "d1", "b+3,2", "throw", "throw_f", "block", "crouch",
                                                     "wait", "ex_spear")],
      [True, True, True, True, True, False, False, False, False])
D1 = "d+1" if "d+1" in names else "d1"

me = SimpleNamespace(action=0, y=0.0, stamina=100.0, meter=0.0, life=1.0, phase=0, block_req=0,
                     name="char_scorpion_a", move_hash=0, z=0.0)
opp = SimpleNamespace(action=0, y=100.0, life=1.0, phase=0, block_req=0, name="char_tremor_a",
                      move_hash=0, z=0.0)
env = SimpleNamespace(seen=lambda: (me, opp), obs=lambda: np.zeros(4), aura_left=lambda lead=0: 0,
                      net_delay=0, free=lambda: True, opponent_in_hitstun=lambda: False)


class Policy:
    def q(self, obs):
        q = np.zeros(len(macros))
        q[names.index("2")], q[names.index(D1)], q[names.index("crouch")] = 3.0, 2.0, 1.0
        return q


def stopped_two():
    fa = FightAdapt(scored)
    neutral(fa, 3)
    use(fa, "2", me_hit=8)
    use(fa, "2", me_hit=8)
    neutral(fa, 1)
    return fa


pb = PolicyBot(macros, policy=Policy())
check("off (adapt None): the network's 2", names[pb.act(env)], "2")
pb.adapt = stopped_two()
check("2 stopped, close and neutral: its next choice", names[pb.act(env)], D1)
check("... counted", pb.masked_adapt, 1)
neutral(pb.adapt, 1, op=ATK)
check("he attacks on the last frame: 2 again, not counted", (names[pb.act(env)], pb.masked_adapt), ("2", 1))
neutral(pb.adapt, 1)
pb.epsilon, pb.rng = 1.0, np.random.default_rng(0)
picks = Counter(names[pb.act(env)] for _ in range(3000))
check("random picks never take the stopped move", picks["2"], 0)
pb.epsilon = 0.0


class Everything:
    def stopped_now(self):
        return set(names)


pb.adapt = Everything()
ok = pb.allowed(env)
check("everything stopped: nothing left out by it", (ok is None or bool(ok.any()), pb._ad_ok), (True, None))
check("... and the network's 2", names[pb.act(env)], "2")


# 4. run_bot -------------------------------------------------------------------------------
class Pad:
    def release(self):
        pass


class FightEnv:
    """n decisions of 10 frames each, both fighters neutral, 100 apart."""

    def __init__(self, n):
        self.n, self.done, self.missed, self.pad, self.t = n, 0, 0, Pad(), 0

    def sync(self):
        pass

    def obs(self):
        return 0

    def fighters(self, s=None):
        s = s if s is not None else self._state     # like Env: no argument = the state the bot sees
        return s.p1, s.p2

    def run(self, macro, a, on_frame=None):
        for _ in range(10):
            s = SimpleNamespace(p1=SimpleNamespace(action=0, y=0.0), p2=SimpleNamespace(action=0, y=100.0))
            self._state = s
            if on_frame is not None:
                on_frame(s, 0, 0)
            self.t += 1
        self.done += 1
        return Outcome(reward=0.0, dealt=0.0, taken=0.0, frames=10, state=None, ko=0)


rb = SimpleNamespace(macros=[SimpleNamespace(name="wait"), SimpleNamespace(name="2")], act=lambda env: 1,
                     adapt=FightAdapt({"2"}))
rb.adapt.trace = []
env4 = FightEnv(16)
# the person has the pad for decisions 3 and 4 (frames 30-49) and from frame 65 of decision 6
t = run_bot(env4, rb, 160 / 60, None, report_every=1e9,
            human=lambda: 30 <= env4.t < 50 or 65 <= env4.t < 70, tally=Tally())
check("run_bot: every frame fed", rb.adapt.now, 160)
check("picks at decision starts; the person's and the one taken over are dropped",
      [s for s, _, _ in rb.adapt.trace], [0, 10, 20, 50, 70, 80, 90, 100, 110])
check("... all 'nothing' (neutral)", set(w for _, _, w in rb.adapt.trace), {"nothing"})

# 5. train.py ------------------------------------------------------------------------------
P = train.parse_args
check("--adapt: auto by default, on, off",
      (P([]).adapt, P(["--adapt", "on"]).adapt, P(["--adapt", "off"]).adapt), ("auto", "on", "off"))
check("auto: off in training, on online, on in a takeover",
      (train.adapt_wanted(P([])), train.adapt_wanted(P(["--online"])),
       train.adapt_wanted(SimpleNamespace(adapt="auto", online=False, takeover=True))), (False, True, True))
check("on / off override", (train.adapt_wanted(P(["--adapt", "on"])),
                            train.adapt_wanted(P(["--online", "--adapt", "off"]))), (True, False))
counters = dict(missed=0, early_links=0, rewinds=0, breakers=0, interrupts=0, press_guards=0,
                throws_seen=0, throws_escaped=0, block_confirms=0, hit_branches=0,
                confirm_misses=0, near_misses=0, ready_waits=0, ready_drops=0)
senv = SimpleNamespace(int_log=[], throw_log=[], combo_hist=[], low_life_line=lambda: 0.25, **counters)
sbot = SimpleNamespace(masked_top=0, masked_xray=0, masked_stuff=0, stuff_applied=0, masked_fbc=0,
                       masked_fireball=0, policy=SimpleNamespace(step=1), epsilon=0.0, masked_adapt=2,
                       adapt=stopped_two())
c0 = train.phase_counters(senv, sbot)
sbot.masked_adapt += 3
use(sbot.adapt, D1, me_hit=8)
use(sbot.adapt, D1, me_hit=8)
tt = Tally()
tt.add(Outcome(reward=0.0, dealt=0.0, taken=0.0, frames=600, state=None, ko=0))
row = train.stats_row("eval", tt, c0, senv, sbot)
check("stats row: adapt picks / stops are this phase's", (row["adapt_picks"], row["adapt_stops"]), (3, 1))
check("... outcomes and log", (row["adapt_outcomes"].get("hit first"), [x[1] for x in row["adapt_log"]]),
      (4, ["2", D1]))
json.dumps(row)                                   # the row is written as JSON


# 6. replay --------------------------------------------------------------------------------
def contacts(kind):
    """As scratchpad pressure_gaps.py: (blocked, hit) contact openings of one fighter."""
    n = len(kind)
    blocked, hit = np.zeros(n, bool), np.zeros(n, bool)
    for f in np.flatnonzero((kind == HIT) & (np.r_[0, kind[:-1]] != HIT)):
        (blocked if np.isin(kind[f:f + 5], (0x4A, 0x4B)).any() else hit)[f] = True
    return blocked, hit


def replay():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)    # his game comes first
    except Exception:
        pass
    runs_dir = next((p for p in (ROOT / "data" / "runs", Path("C:/Users/adain/mkx-bot/data/runs"))
                     if p.is_dir() and any(p.glob("*_online*_s*"))), None)
    if runs_dir is None:
        print("skip replay: no recorded online runs")
        return
    ATT, BLKS = (0x52, 0x53), (0x4A, 0x4B)
    same = differ = late = runs = 0
    ref_fire, live_stop, both = Counter(), Counter(), 0
    stopped_out, rest_out = Counter(), Counter()
    diffs = []
    for d in sorted(runs_dir.glob("*_online*_s*")):
        if d.name[:4] not in ("1204", "1205", "1206", "1207"):
            continue
        try:
            m = json.loads((d / "meta.json").read_text())
            zs = [np.load(f) for f in sorted(d.glob("chunk_*.npz"))]
            if not zs or zs[0]["raw"].shape[1] < 17:
                continue
            raw = np.concatenate([z["raw"] for z in zs])
            act = np.concatenate([z["action"] for z in zs]).astype(int)
            cum = np.cumsum(np.concatenate([z["frames"] for z in zs]).astype(int))
        except Exception:
            continue
        runs += 1
        me_i = int(m.get("player", 0))
        a, b = (1, 9) if me_i == 0 else (9, 1)
        bk = (raw[:, a + 5].astype(np.int64) >> 8) & 0xFF
        ok = (raw[:, b + 5].astype(np.int64) >> 8) & 0xFF
        gap = np.abs(raw[:, 4] - raw[:, 12])
        n, mac = len(raw), m["macros"]
        first = np.concatenate([[0], cum[:-1]])
        # the independent count (adapt_check.py's way, K=3 N=2 60 s)
        _, b_hit = contacts(bk)
        o_blk, o_hit = contacts(ok)
        ref, fire, hist = {}, set(), defaultdict(deque)
        for k in range(len(act)):
            name = mac[act[k]] if act[k] < len(mac) else "?"
            s = int(first[k])
            if name not in scored or s >= n:
                continue
            if gap[s] > 250 or ok[s] in ATT or ok[s] == HIT or ok[s] in BLKS or bk[s] == HIT or bk[s] in BLKS:
                continue
            e = min(n, s + 45)
            q = np.flatnonzero(o_hit[s:e])
            h = np.flatnonzero(b_hit[s:e])
            q = s + int(q[0]) if len(q) else None
            h = s + int(h[0]) if len(h) else None
            if q is not None and h is not None and abs(q - h) <= 5:
                w = "traded"
            elif q is not None and (h is None or q < h):
                w = "landed"
            elif h is not None:
                w = "hit first"
            elif o_blk[s:e].any():
                w = "blocked"
            else:
                w = "nothing"
            hq = hist[name]
            while hq and (s - hq[0][0]) / 60.0 > 60.0:
                hq.popleft()
            if sum(r == "hit first" for _, r in list(hq)[-3:]) >= 2:
                fire.add(s)
            hq.append((s, w))
            ref[s] = (name, w)
        # the live code, fed frame by frame with the picks at the decision starts
        fa = FightAdapt(scored)
        fa.trace = []
        stops = set()
        bkl, okl, gl = bk.tolist(), ok.tolist(), gap.tolist()
        for k in range(len(act)):
            name = mac[act[k]] if act[k] < len(mac) else "?"
            s0, s1 = int(first[k]), int(cum[k])
            if name in scored:
                if name in fa.stopped_now():
                    stops.add(s0)
                fa.pick(name)
            for i in range(s0, min(s1, n)):
                fa.feed(bkl[i], okl[i], gl[i])
        live = {s: (nm, w) for s, nm, w in fa.trace}
        for s, v in ref.items():
            if s not in live:
                late += s + 49 > n          # its window runs past the recording's end
                if s + 49 <= n:
                    differ += 1
                    diffs.append((d.name, s, v, None))
            elif live[s] == v:
                same += 1
            else:
                differ += 1
                diffs.append((d.name, s, v, live[s]))
        differ += sum(1 for s in live if s not in ref)
        for s, (nm, w) in ref.items():
            rf, ls = s in fire, s in stops
            ref_fire[rf] += 1
            live_stop[ls] += 1
            both += rf and ls
            (stopped_out if ls else rest_out)[w] += 1
    check(f"replay of {runs} online fights: outcomes equal the independent count ({same} picks)",
          (differ, diffs[:3]), (0, []))
    print(f"      ({late} picks at a recording's end have no outcome yet, as live)")

    def rate(c):
        t = sum(c.values()) or 1
        return f"{sum(c.values())} picks: hit first {c['hit first'] / t:.0%}, landed {c['landed'] / t:.0%}"
    print(f"      the rule in hindsight (adapt_check.py) fires on {ref_fire[True]} picks; the live code "
          f"would have stopped {live_stop[True]} ({both} of them the same picks)")
    print(f"      picks the live code would have stopped: {rate(stopped_out)}")
    print(f"      all other scored picks:                 {rate(rest_out)}")
    check("the live code stops some picks, and they were hit first more often than the rest",
          live_stop[True] > 0 and stopped_out["hit first"] / max(1, sum(stopped_out.values()))
          > 1.5 * rest_out["hit first"] / max(1, sum(rest_out.values())), True)


if "--no-replay" not in sys.argv:
    replay()

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
