"""12-10 EX flame aura (an EX aura at the start of the 37% routes makes them 40% or more, for
one bar of meter): each plain aura cancel of a route goes EX with a bar held; where an X-ray follows
it, three bars keep it plain; @m3 alternatives keep theirs (actions.EX_AURA, ex_aura_spec). Off by default.
    python tools/test_ex_aura.py"""
import os as _os
import sys as _sys
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from mkx import actions as A  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)

X = A.ex_aura_spec
check("off by default", A.EX_AURA is False)
check("breaker reserve 2 by default (keep 2 bars)", A.EX_RESERVE == 2)
check("closing at his life 40% or less by default", abs(Env.ALL_OUT_LIFE - 0.40) < 1e-9)
A.EX_RESERVE = 0          # the 04:5x build: the forms below
check("plain aura, no X-ray after: {@m1 EX|plain}", X("2,1 w14 ?24 ~d,b,4 r 2,1,4") == "2,1 w14 ?24 {@m1 ~d,b,4+bl|~d,b,4} r 2,1,4")
check("an X-ray after it: three bars keep it plain",
      X("2,1 ?24 ~d,b,4 {@m3 xray r|~b,f,1 r}") == "2,1 ?24 {@m3 ~d,b,4|@m1 ~d,b,4+bl|~d,b,4} {@m3 xray r|~b,f,1 r}")
check("the watch form ~d,?b,4 too", X("2,1 w14 ~d,?b,4 r") == "2,1 w14 {@m1 ~d,?b,4+bl|~d,?b,4} r")
check("already EX: left alone", X("f+4 ?30 ~d,b,4+bl r 2,1,4") == "f+4 ?30 ~d,b,4+bl r 2,1,4")
check("inside a [...] pick: left alone", X("2,1 ?b24[~d,b,4 r 2,1,4] fbc") == "2,1 ?b24[~d,b,4 r 2,1,4] fbc")
check("inside an @m3 alternative: left alone (its bars are for the X-ray)",
      X("{@m3 @h3 @aura r f+4 ~d,b,4 r|@aura r f+4 ~d,b,4 r}") == "{@m3 @h3 @aura r f+4 ~d,b,4 r|@aura r f+4 {@m1 ~d,b,4+bl|~d,b,4} r}")
check("nested in an @m3 alternative: still left alone", X("{@m3 a {@c ~d,b,4 r|b}|c}") == "{@m3 a {@c ~d,b,4 r|b}|c}")
check("an X-ray only in a sibling alternative does not count",
      X("{@c ~d,b,4 r|@m3 xray r}") == "{@c {@m1 ~d,b,4+bl|~d,b,4} r|@m3 xray r}")
check("an X-ray after the enclosing group counts",
      X("{@c ~d,b,4 r|b} 2,1 {@m3 xray r|r}") == "{@c {@m3 ~d,b,4|@m1 ~d,b,4+bl|~d,b,4} r|b} 2,1 {@m3 xray r|r}")
check("a longer token is not an aura (~d,b,4,1)", X("~d,b,4,1 r") == "~d,b,4,1 r")
A.EX_RESERVE = 2
check("reserve 2, no X-ray after: EX with 3 bars, or with any bar when closing",
      X("2,1 w14 ?24 ~d,b,4 r 2,1,4") == "2,1 w14 ?24 {@m3 ~d,b,4+bl|@all @m1 ~d,b,4+bl|~d,b,4} r 2,1,4")
check("reserve 2, an X-ray after: 3 bars keep it plain, closing spends any bar",
      X("2,1 ?24 ~d,b,4 {@m3 xray r|~b,f,1 r}") == "2,1 ?24 {@m3 ~d,b,4|@all @m1 ~d,b,4+bl|~d,b,4} {@m3 xray r|~b,f,1 r}")
check("reserve 2: the watch form too", X("2,1 w14 ~d,?b,4 r") == "2,1 w14 {@m3 ~d,?b,4+bl|@all @m1 ~d,?b,4+bl|~d,?b,4} r")
A.EX_RESERVE = 1
check("reserve 1: EX with 2 bars", X("2,1 w14 ?24 ~d,b,4 r") == "2,1 w14 ?24 {@m2 ~d,b,4+bl|@all @m1 ~d,b,4+bl|~d,b,4} r")
check("reserve 1, an X-ray after: 3 kept, EX with 2",
      X("2,1 ?24 ~d,b,4 {@m3 xray r|r}") == "2,1 ?24 {@m3 ~d,b,4|@m2 ~d,b,4+bl|@all @m1 ~d,b,4+bl|~d,b,4} {@m3 xray r|r}")
A.EX_RESERVE = 0

# 12-10 pm: one-bar EX auras a route writes in (the jump-ins) keep the reserve too (reserve_written_ex)
W = A.reserve_written_ex
A.EX_RESERVE = 2
check("written-in, reserve 2: {@aura @m1 EX ...} -> EX with 3 bars, or with any bar when closing",
      W("{@aura @m1 ~d,b,4+bl r 2,1 w14|@aura ~d,b,4 r 2,1 w14}")
      == "{@aura @m3 ~d,b,4+bl r 2,1 w14|@aura @all @m1 ~d,b,4+bl r 2,1 w14|@aura ~d,b,4 r 2,1 w14}")
check("written-in, reserve 2, an X-ray after it: closing only (three bars stay for the X-ray)",
      W("{@c @aura @m1 ~d,b,4+bl r {@m3 xray r|r}|@c @aura ~d,b,4 r}")
      == "{@c @aura @all @m1 ~d,b,4+bl r {@m3 xray r|r}|@c @aura ~d,b,4 r}")
check("written-in: an EX aura outside any alternative is left alone (R_aura_f4_ex, the network's pick)",
      W("f+4 ?30 ~d,b,4+bl r 2,1,4") == "f+4 ?30 ~d,b,4+bl r 2,1,4")
check("written-in: the groups ex_aura_spec built (@all) are left alone",
      W("2,1 {@m3 ~d,b,4+bl|@all @m1 ~d,b,4+bl|~d,b,4} r") == "2,1 {@m3 ~d,b,4+bl|@all @m1 ~d,b,4+bl|~d,b,4} r")
check("written-in: the watch form ~d,?b,4+bl too",
      W("{@aura @m1 ~d,?b,4+bl r|x}") == "{@aura @m3 ~d,?b,4+bl r|@aura @all @m1 ~d,?b,4+bl r|x}")
A.EX_RESERVE = 1
check("written-in, reserve 1: EX with 2 bars or closing",
      W("{@aura @m1 ~d,b,4+bl r|x}") == "{@aura @m2 ~d,b,4+bl r|@aura @all @m1 ~d,b,4+bl r|x}")
A.EX_RESERVE = 0
check("written-in, reserve 0: as written", W("{@aura @m1 ~d,b,4+bl r|x}") == "{@aura @m1 ~d,b,4+bl r|x}")


def one_bar_ex(out):
    """EX aura presses in an alternative holding @m1 but not @all (a bar spent with no reserve, not closing)."""
    bad = 0
    for m in _re.finditer(r"~d,\??b,4\+bl", out):
        h, d, j = m.start(), 0, m.start() - 1
        while j >= 0:
            c = out[j]
            if c in "}]":
                d += 1
            elif c in "{[":
                if d == 0:
                    break
                d -= 1
            elif c == "|" and d == 0:
                break
            j -= 1
        conds = [t for t in out[j + 1:h].split() if t.startswith("@")]
        bad += "@m1" in conds and "@all" not in conds
    return bad


import re as _re  # noqa: E402
KEY = ("char_scorpion_a", "Hellfire")
for reserve, want in ((2, 0), (0, None)):
    A.EX_AURA, A.CLOSEOUT, A.EX_RESERVE = True, True, reserve
    tables = list(A.CONVERT[KEY].items()) + list(A.ROUTES[KEY].items())
    left = {n: one_bar_ex(A.meter_spec(A.fill_gaps(sp, A.route_gaps(KEY[0], KEY[1], n)))) for n, sp in tables}
    jf = left["jump_f"]
    A.EX_AURA, A.CLOSEOUT, A.EX_RESERVE = False, False, 0
    if want == 0:
        check("reserve 2, every route: no one-bar EX aura left outside closing",
              sum(left.values()) == 0, {n: v for n, v in left.items() if v})
    else:
        check("reserve 0 (the 04:5x build): the jump-ins keep their one-bar EX auras", jf > 0, jf)

before = [repr(m) for m in A.action_set("char_scorpion_j", "Hellfire")]
A.EX_AURA = True
on = A.action_set("char_scorpion_j", "Hellfire")
A.EX_AURA = False
check("switched off again: the moves are as before", [repr(m) for m in A.action_set("char_scorpion_j", "Hellfire")] == before)
check("on: same moves, same order", [m.name for m in on] == [m.name for m in A.action_set("char_scorpion_j", "Hellfire")])
changed = {m.name for m, b in zip(on, before) if repr(m) != b}
check("on: 32 moves carry it", len(changed) == 32, sorted(changed))
for n in ("R_aura_21", "R_aura_b12", "R_aura_f4", "2,1~aura", "b+1,2~aura", "f+4~aura", "2,1", "b+1,2", "f4", "3"):
    check(f"on: {n} has it", n in changed)
for n in ("R_aura_f4_ex", "R_aura_f4_ex2", "R_123", "1,2,3~tele", "2,1~fbc"):
    check(f"on: {n} unchanged", n not in changed)
A.WATCH_FORMS, A.EX_AURA, A.CLOSEOUT = True, True, True
both = A.action_set("char_scorpion_j", "Hellfire")
A.WATCH_FORMS, A.EX_AURA, A.CLOSEOUT = False, False, False
check("with the string-watch forms and the close-out too: every move builds, same names",
      [m.name for m in both] == [m.name for m in on])

HIT_AFTER, HIT = 6, 0.01
class Script:
    """The bot free at 0, him 100 away in a hit reaction the whole time; each new attack button the bot presses
    hits him HIT_AFTER frames later (every confirm passes, each hit fresh)."""
    def __init__(self, meter, life0=1.0):
        self.meter, self.f, self.life, self.pad = meter, 499, life0, None
    def frame(self):
        self.f += 1
        sets = self.pad.sets if self.pad else []
        k = len(sets) - HIT_AFTER
        if k >= 0 and sets[k][1] & ATK and (k == 0 or not sets[k - 1][1] & ATK & sets[k][1]):
            self.life = max(0.05, self.life - HIT)
        return self.f
    def clock(self):
        f = self.frame()
        return f, f
    def read(self):
        me = Fighter(name="char_scorpion_a", life=0.8, meter=self.meter, stamina=100.0, x=0.0, y=0.0, z=0.0,
                     action=0x0000, flags=0, phase=0, move_hash=0)
        op = Fighter(name="char_kunglao_a", life=self.life, meter=0.0, stamina=100.0, x=0.0, y=100.0, z=0.0,
                     action=0x4600, flags=0, phase=0, move_hash=0, block_req=-1, can_block=False)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=op)
class RecPad:
    kind = "test"
    def __init__(self):
        self.sets = []
    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((int(direction), int(buttons)))
    def release(self):
        self.set(Dir.NONE, Btn.NONE)
    def tap(self, *a, **k):
        pass
def timeline(name, meter, life0=1.0, reserve=0):
    A.EX_AURA, A.EX_RESERVE = True, reserve
    m = next(x for x in A.action_set("char_scorpion_j", "Hellfire") if x.name == name)
    A.EX_AURA, A.EX_RESERVE = False, 0
    pad = RecPad()
    script = Script(meter, life0)
    script.pad = pad
    env = Env(script, pad)
    env.sync()
    env.next_frame()
    env.run(m)
    return pad.sets, env
BK, BL = int(Btn.BK), int(Btn.BLOCK)
ATK = int(Btn.FP) | int(Btn.BP) | int(Btn.FK) | int(Btn.BK)
def aura_frames(sets):
    """frames pressing 4 (BK) while holding back after a down: the aura's button"""
    return [i for i, (d, b) in enumerate(sets) if b & BK and i >= 2 and any(sets[j][0] for j in range(max(0, i - 6), i))]
for name in ("R_aura_21", "R_aura_b12", "R_aura_f4"):
    p0, _ = timeline(name, 0.20)
    p1, _ = timeline(name, 0.34)
    diff = [i for i, (a, b) in enumerate(zip(p0, p1)) if a != b]
    # the scripted bot never enters a move state, so the route ends at the `r` after the aura (the same text follows
    # the group in both forms): the comparison covers the starter, its confirm and the aura press
    check(f"{name}: no bar and one bar play the same frames through the aura", len(p0) == len(p1) >= 30, (len(p0), len(p1)))
    check(f"{name}: the only differences are block held with the aura's 4",
          len(diff) == 3 and all(p1[i][1] == p0[i][1] | BL and p0[i][0] == p1[i][0] and p1[i][1] & BK for i in diff),
          [(i, p0[i], p1[i]) for i in diff[:4]])
for name, meter, ex in (("2,1~aura", 0.34, True), ("2,1~aura", 0.20, False), ("2,1~aura", 1.0, False),
                        ("R_aura_21", 1.0, True)):
    p, _ = timeline(name, meter)
    hits = [i for i in aura_frames(p)]
    first = hits[0] if hits else None
    check(f"{name} at {meter:.2f} meter: the first aura press is {'EX' if ex else 'plain'}",
          first is not None and bool(p[first][1] & BL) == ex, (first, p[first] if first is not None else None))
def first_aura_ex(name, meter, life0, reserve=2):
    p, env = timeline(name, meter, life0, reserve)
    hits = aura_frames(p)
    return (bool(p[hits[0]][1] & BL) if hits else None), env
# reserve 2 (keep 2 bars; all out when the bot needs damage to close it out)
for name, meter, life0, ex, why in (
        ("R_aura_21", 0.34, 1.0, False, "one bar, not closing: kept for a breaker"),
        ("R_aura_21", 0.67, 1.0, False, "two bars, not closing: both kept"),
        ("R_aura_21", 1.0, 1.0, True, "three bars, no X-ray after: one above the reserve"),
        ("R_aura_21", 0.34, 0.30, True, "one bar, him at 30%: closing, no reserve"),
        ("2,1~aura", 1.0, 1.0, False, "three bars, an X-ray after: kept for it"),
        ("2,1~aura", 0.67, 0.30, True, "two bars, him at 30%: closing"),
        ("2,1~aura", 0.34, 0.45, False, "one bar, him at 45%: not closing"),
        ("2,1~aura", 0.20, 0.30, False, "no bar: plain even when closing")):
    got, _ = first_aura_ex(name, meter, life0)
    check(f"reserve 2: {name} at {meter:.2f} meter, him {life0:.0%}: {'EX' if ex else 'plain'} ({why})", got is ex, got)
Env.ALL_OUT_LIFE = 0.50
got, _ = first_aura_ex("2,1~aura", 0.34, 0.45)
check("--all-out-life 50: him at 45% is closing", got is True, got)
Env.ALL_OUT_LIFE = 0.40
e = Env(Script(0.0), RecPad())
op = Script(0.0).read().p2
check("Env.all_out: 40% is closing", e.all_out(op.__class__(**{**op.__dict__, "life": 0.40})) is True)
check("Env.all_out: 41% is not", e.all_out(op.__class__(**{**op.__dict__, "life": 0.41})) is False)
e30, e100 = Env(Script(0.0, 0.30), RecPad()), Env(Script(0.0, 1.0), RecPad())
e30.sync()
e100.sync()
check("the @all route condition: him at 30% holds", e30._best_ok(["all"], []) is True)
check("the @all route condition: him at 100% does not", e100._best_ok(["all"], []) is False)
# 12-10: save breakers, but close out the rounds that win the match (--all-out-round)
check("Env.match_point: none by default (his life only)", Env.match_point is None and e100.match_point is None)
e100.match_point = lambda: True
check("a round that wins the match is closing at 100%", e100.all_out() is True and e100._best_ok(["all"], []) is True)
e100.match_point = lambda: False
check("not a match-winning round: his life decides", e100.all_out() is False)
def _boom():
    raise RuntimeError("no count")
e100.match_point = _boom
check("a failing count is not closing (never in the way)", e100.all_out() is False)
def first_aura_ex_mp(name, meter, life0, mp, reserve=2):
    A.EX_AURA, A.EX_RESERVE = True, reserve
    m = next(x for x in A.action_set("char_scorpion_j", "Hellfire") if x.name == name)
    A.EX_AURA, A.EX_RESERVE = False, 0
    pad = RecPad()
    script = Script(meter, life0)
    script.pad = pad
    env = Env(script, pad)
    env.match_point = mp
    env.sync()
    env.next_frame()
    env.run(m)
    hits = aura_frames(pad.sets)
    return bool(pad.sets[hits[0]][1] & BL) if hits else None
for name, meter, mp, ex, why in (
        ("R_aura_21", 0.34, True, True, "one bar, him at 100%, the round wins the match: all out"),
        ("R_aura_21", 0.34, False, False, "one bar, him at 100%, not a match-winning round: kept"),
        ("2,1~aura", 0.67, True, True, "two bars, an X-ray after, match-winning round: EX"),
        ("2,1~aura", 0.20, True, False, "no bar: plain")):
    got = first_aura_ex_mp(name, meter, 1.0, lambda v=mp: v)
    check(f"match point: {name} at {meter:.2f} meter: {'EX' if ex else 'plain'} ({why})", got is ex, got)
# train.py's count, the same lines (a fresh MatchEnd after each finished match) on a made-up match and rematch
from mkx.match_end import MatchEnd  # noqa: E402
def replay(mode, seq):
    score = [MatchEnd()]
    def match_point():
        d = score[0]
        if not d.in_round:
            return False
        if mode == "decider":
            return d.wins >= 1 and d.losses >= 1
        return d.wins >= 1
    out = []
    for f, mine, theirs in seq:
        if score[0].step(f, mine, theirs):
            score[0] = MatchEnd()
        out.append(match_point())
    return out
def ko(f0, f1, mine, theirs, step=10):
    return [(f, mine, theirs) for f in range(f0, f1, step)]
seq = (ko(0, 1000, 1.0, 1.0) + ko(1000, 1100, 0.6, 0.0)            # round 1: the bot wins
       + ko(1300, 2300, 1.0, 1.0) + ko(2300, 2400, 0.5, 0.0)       # round 2: wins again, 2-0
       + ko(2400, 2800, 0.5, 0.0)                                  # post-match screens
       + ko(30, 1000, 1.0, 1.0) + ko(1000, 1100, 0.0, 0.7)         # the rematch: round 1, the bot loses
       + ko(1300, 2300, 1.0, 1.0) + ko(2300, 2400, 0.4, 0.0)       # round 2: 1-1
       + ko(2600, 3600, 1.0, 1.0))                                 # round 3
mp = replay("match", seq)
i_r1, i_r2 = 50, 100 + 50                                          # rows inside round 1 and round 2
i_rem1 = len(ko(0, 1000, 1, 1)) + 10 + 100 + 10 + 40 + 50
i_rem2 = i_rem1 - 50 + 97 + 10 + 50
i_rem3 = len(seq) - 20
check("count: round 1 of a match is not match point", mp[i_r1] is False)
check("count: round 2 after a won round 1 is match point", mp[i_r2] is True)
check("count: the rematch's round 1 is not (a fresh count after 2-0)", mp[i_rem1] is False, i_rem1)
check("count: the rematch's round 2 after a lost round 1 is not", mp[i_rem2] is False, i_rem2)
check("count: the rematch's round 3 at 1-1 is", mp[i_rem3] is True)
dc = replay("decider", seq)
check("decider: round 2 at 1-0 is not", dc[i_r2] is False)
check("decider: round 3 at 1-1 is", dc[i_rem3] is True)
src = open("train.py", encoding="utf-8").read()
check("train.py: --all-out-round, default match",
      'ap.add_argument("--all-out-round", choices=("match", "decider", "off"), default="match"' in src)
check("train.py: the env gets the count after it is built",
      src.index("env = Env(reader, pad") < src.index("env.match_point = match_point"))
check("train.py: the count is stepped every decision and starts fresh after a match",
      "if score[0].step(st.frame, st.fighter(me).life, st.fighter(1 - me).life):\n                score[0] = MatchEnd()" in src)
check("train.py: the same match-point rule as this test",
      "return d.wins >= 1 and d.losses >= 1\n        return d.wins >= 1" in src)
check("train.py: recorded in meta", 'meta["all_out_round"] = args.all_out_round' in src)
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
