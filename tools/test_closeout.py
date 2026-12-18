"""12-10 meter close-out (only when it wins a round for the bot): a route's takedown
ender goes EX only when the EX one kills and the plain one would not (actions.CLOSEOUT, closeout_spec; the
route condition @k). Off by default. python tools/test_closeout.py"""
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

G = "{@m1 @h5.5 @k7.5 ~b,f,4+bl r|~b,f,4 r}"
GJ = "{@m1 @h3.6 @k4.8 ~b,f,4+bl r|~b,f,4 r}"      # after the spear's jump-in (lab 12-10: 3.7-3.9 / 4.9-5.1)
GC = "{@m1 @h2.3 @k3.2 ~b,f,4+bl r|~b,f,4 r}"      # the corner slam's 2,1,4 ender (lab 12-10: 2.4 / 3.3)
check("off by default", A.CLOSEOUT is False)
check("after the spear's jump-in: its window", A.closeout_spec("~b,f,1 r jf w17 j2 ?+20 w4 f+4 ?+50 ~b,f,4 r")
      == "~b,f,1 r jf w17 j2 ?+20 w4 f+4 ?+50 " + GJ)
check("the corner slam's ender: its window", A.closeout_spec("j1 ?+40 r w12 2,1 ?+30 r 2,1,4 w24 ?24 ~b,f,4 r")
      == "j1 ?+40 r w12 2,1 ?+30 r 2,1,4 w24 ?24 " + GC)
check("an unmeasured lead-in stays plain (f+4 w22 ?24)", A.closeout_spec("f+4 w22 ?24 ~b,f,4 r") == "f+4 w22 ?24 ~b,f,4 r")
check("an unmeasured lead-in stays plain (the FBC ending)",
      A.closeout_spec("fbc6.8 near180 1,1,4 w24 ?24 ~b,f,4 r") == "fbc6.8 near180 1,1,4 w24 ?24 ~b,f,4 r")
check("each alternative by its own lead-in",
      A.closeout_spec("{@mid jf w17 j2 ?+20 w4 f+4 ?+50 ~b,f,4 r|@c 2,1 ?+30 r 2,1,4 w24 ?24 ~b,f,4 r|f+4 w22 ?24 ~b,f,4 r}")
      == "{@mid jf w17 j2 ?+20 w4 f+4 ?+50 " + GJ + "|@c 2,1 ?+30 r 2,1,4 w24 ?24 " + GC + "|f+4 w22 ?24 ~b,f,4 r}")
check("a window passed in: every plain ender takes it", A.closeout_spec("f+4 w22 ?24 ~b,f,4 r", (5.5, 7.5)) == "f+4 w22 ?24 " + G)
check("an EX takedown is left alone", A.closeout_spec("f+4 ?24 ~b,f,4+bl r") == "f+4 ?24 ~b,f,4+bl r")
check("inside a [...] pick it is left alone", A.closeout_spec("[~b,f,4 r] fbc16.6 [2,1|th]") == "[~b,f,4 r] fbc16.6 [2,1|th]")
check("every ender in a group is changed (window passed)",
      A.closeout_spec("{@mid j2 ~b,f,4 r|f+4 ~b,f,4 r}", (5.5, 7.5)) == "{@mid j2 " + G + "|f+4 " + G + "}")
check("thresholds can be passed", A.closeout_spec("~b,f,4 r", (6, 9)) == "{@m1 @h6 @k9 ~b,f,4+bl r|~b,f,4 r}")

before = [repr(m) for m in A.action_set("char_scorpion_j", "Hellfire")]
A.CLOSEOUT = True
on = A.action_set("char_scorpion_j", "Hellfire")
A.CLOSEOUT = False
after_off = [repr(m) for m in A.action_set("char_scorpion_j", "Hellfire")]
check("switched off again: the moves are as before", after_off == before)
names = [m.name for m in on]
check("on: the same moves in the same order (the net's outputs line up)",
      names == [m.name for m in A.action_set("char_scorpion_j", "Hellfire")])
def groups(steps, out):
    for st in steps:
        for conds, sub in (st.best or ()):
            out.append(conds)
            groups(sub, out)
    return out
changed = [m for m, b in zip(on, before) if repr(m) != b]
check("on: the moves with a measured lead-in carry it (18)", len(changed) == 18, [m.name for m in changed])
check("on: each changed move has a jump-in or a corner-slam window",
      all(any(g in groups(m.steps, []) for g in (("m1", "h3.6", "k4.8"), ("m1", "h2.3", "k3.2"))) for m in changed))
for n in ("R_aura_21", "R_aura_b12", "2,1,4~tele", "b+1,2~aura", "R_aura_f4_tight"):
    check(f"on: {n} has it", n in {m.name for m in changed})
for n in ("R_123", "R_spear", "R_b3", "R_tele", "R_aura_f4_ex2", "1,2,3~tele"):
    check(f"on: {n} unchanged (no measured plain takedown ender)", n not in {m.name for m in changed})
tight = next(m for m in on if m.name == "R_aura_f4_tight")
check("on: R_aura_f4_tight carries both windows (midscreen jump-in, corner slam)",
      {("m1", "h3.6", "k4.8"), ("m1", "h2.3", "k3.2")} <= set(groups(tight.steps, [])))

class Script:
    def __init__(self, meter, life):
        self.meter, self.life, self.f = meter, life, 499
    def frame(self):
        self.f += 1
        return self.f
    def clock(self):
        f = self.frame()
        return f, f
    def read(self):
        me = Fighter(name="char_scorpion_a", life=0.5, meter=self.meter, stamina=100.0, x=0.0, y=0.0, z=0.0,
                     action=0x5200, flags=0, phase=3)
        opp = Fighter(name="char_kunglao_a", life=self.life, meter=0.0, stamina=100.0, x=0.0, y=100.0, z=50.0,
                      action=0x4600, flags=0, phase=0)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=opp)
class Pad:
    kind = "test"
    def set(self, direction=Dir.NONE, buttons=Btn.NONE): pass
    def release(self): pass
    def tap(self, *a, **k): pass
def ok(meter, life):
    env = Env(Script(meter, life), Pad())
    env.sync()
    for _ in range(10):
        env.next_frame()
    return env._best_ok(("m1", "h5.5", "k7.5"), ())
check("a bar, him at 6%: EX (it kills, the plain one would not)", ok(0.34, 0.06) is True)
check("a bar, him at 7.5%: EX", ok(0.34, 0.075) is True)
check("a bar, him at 5%: plain (the plain one kills already)", ok(0.34, 0.05) is False)
check("a bar, him at 8%: plain (the EX one would not kill)", ok(0.34, 0.08) is False)
check("under a bar (0.30), him at 6%: plain", ok(0.30, 0.06) is False)
check("3 bars, him at 6%: EX", ok(1.0, 0.06) is True)
def okw(meter, life, w):
    env = Env(Script(meter, life), Pad())
    env.sync()
    for _ in range(10):
        env.next_frame()
    return env._best_ok(("m1", "h%g" % w[0], "k%g" % w[1]), ())
check("jump-in window, him at 4.2%: EX", okw(0.34, 0.042, (3.6, 4.8)) is True)
check("jump-in window, him at 3.5%: plain (it kills already)", okw(0.34, 0.035, (3.6, 4.8)) is False)
check("jump-in window, him at 5.0%: plain (the EX one may not kill)", okw(0.34, 0.050, (3.6, 4.8)) is False)
check("corner window, him at 3.0%: EX", okw(0.34, 0.030, (2.3, 3.2)) is True)
src = open("train.py", encoding="utf-8").read()
check("train.py: --closeout, default off, set before the routes are built",
      'ap.add_argument("--closeout", choices=("on", "off"), default="off"' in src
      and src.index('_actions.CLOSEOUT = args.closeout == "on"') < src.index("macros = action_set(mine.name"))
check("train.py: recorded in meta", 'meta["closeout"]' in src)
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
