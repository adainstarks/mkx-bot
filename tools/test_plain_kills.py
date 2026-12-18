"""12-11 no EX aura when the plain route kills: with actions.PLAIN_KILLS each EX aura alternative also needs his life above P, the plain aura's
measured damage from there for that macro (AURA_PLAIN_REST, else AURA_PLAIN_DEFAULT); the bare EX aura of the
network's own EX routes becomes {@hP EX|plain}. Off by default (train.py --plain-kills auto = on online).
    python tools/test_plain_kills.py"""
import importlib.util as _ilu
import os as _os
import re as _re
import subprocess as _sp
import sys as _sys
import tempfile as _tf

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


KEY = ("char_scorpion_a", "Hellfire")
EXT = ("~d,b,4+bl", "~d,?b,4+bl")
check("off by default", A.PLAIN_KILLS is False)
check("default P is the lowest measured median (9)", A.AURA_PLAIN_DEFAULT == 9.0)
check("P for 1,1 (12-11 m21: EX aura at his 5.6%) is 14", A.plain_rest("1,1") == 14.0)
check("an unmeasured macro gets the default", A.plain_rest("no_such_macro") == 9.0 and A.plain_rest(None) == 9.0)
names = set(A.CONVERT[KEY]) | set(A.ROUTES[KEY])
check("every name in the table is a route or a conversion", set(A.AURA_PLAIN_REST) <= names,
      sorted(set(A.AURA_PLAIN_REST) - names))

# 1. the group forms
X = A.ex_aura_spec
check("group, no X-ray after, P 14: both EX alternatives hold @h14",
      X("1,1 w4 ~d,b,4 r 2,1,4", 14.0) == "1,1 w4 {@m3 @h14 ~d,b,4+bl|@all @m1 @h14 ~d,b,4+bl|~d,b,4} r 2,1,4")
check("group with an X-ray after: the @m3 alternative stays plain, the closing one holds @hP",
      X("2,1 ?24 ~d,b,4 {@m3 xray r|~b,f,1 r}", 30.0)
      == "2,1 ?24 {@m3 ~d,b,4|@all @m1 @h30 ~d,b,4+bl|~d,b,4} {@m3 xray r|~b,f,1 r}")
check("no pk: as before", X("1,1 w4 ~d,b,4 r", None) == X("1,1 w4 ~d,b,4 r"))
W = A.reserve_written_ex
check("a written one-bar EX alternative: both rebuilt alternatives hold @hP",
      W("{@aura @m1 ~d,b,4+bl r 2,1|r 2,1}", 15.0) == "{@aura @m3 @h15 ~d,b,4+bl r 2,1|@aura @all @m1 @h15 ~d,b,4+bl r 2,1|r 2,1}",
      W("{@aura @m1 ~d,b,4+bl r 2,1|r 2,1}", 15.0))
check("a written alternative that already holds an @h keeps its own", "@h15" not in W("{@h11 @m1 ~d,b,4+bl r|r}", 15.0))
B = A.plain_kills_bare
check("bare EX aura (R_aura_f4_ex form): {@hP EX|plain}",
      B("f+4 w20 ?30 ~d,b,4+bl r 2,1,4", 30.0) == "f+4 w20 ?30 {@h30 ~d,b,4+bl|~d,b,4} r 2,1,4")
check("bare: one inside a group or a pick is left alone",
      B("{@m1 ~d,b,4+bl r|r} ?b24[~d,b,4+bl r]", 30.0) == "{@m1 ~d,b,4+bl r|r} ?b24[~d,b,4+bl r]")
check("bare: a longer token is not an EX aura", B("~d,b,4+bl,1 r", 30.0) == "~d,b,4+bl,1 r")

# 2. off = byte for byte what the committed code builds
src = _sp.run(["git", "show", "HEAD:mkx/actions.py"], capture_output=True, text=True, encoding="utf-8").stdout
tmp = _os.path.join(_tf.mkdtemp(), "actions_head.py")
open(tmp, "w", encoding="utf-8").write(_re.sub(r"from \.(\w*)", lambda m: "from mkx" + ("." + m.group(1) if m.group(1) else ""), src))
spec = _ilu.spec_from_file_location("actions_head", tmp)
H = _ilu.module_from_spec(spec)
_sys.modules["actions_head"] = H
spec.loader.exec_module(H)
for mod in (A, H):
    mod.EX_AURA, mod.CLOSEOUT, mod.EX_RESERVE = True, True, 2
A.PLAIN_KILLS = False
tables = list(A.CONVERT[KEY].items()) + list(A.ROUTES[KEY].items())
same = [n for n, sp in tables
        if A.meter_spec(A.fill_gaps(sp, A.route_gaps(KEY[0], KEY[1], n)), n)
        == H.meter_spec(H.fill_gaps(sp, H.route_gaps(KEY[0], KEY[1], n)))]
check(f"PLAIN_KILLS off: every route and conversion spec as the committed code builds it ({len(same)} of {len(tables)})",
      len(same) == len(tables), sorted(set(n for n, _ in tables) - set(same))[:8])


# 3. on: every EX aura alternative holds @hP with its macro's P; no bare EX aura left
def ex_alts(out):
    """(leading conditions of each alternative whose body starts with an EX aura, count of bare EX auras)."""
    found, bare, depth = [], 0, 0
    for m in _re.finditer(r"[{}\[\]|]|~d,\??b,4\+bl(?=[ |}]|$)", out):
        t = m.group(0)
        if t in "{[":
            depth += 1
        elif t in "}]":
            depth -= 1
        elif t.startswith("~"):
            j = m.start()
            k = max(out.rfind("{", 0, j), out.rfind("|", 0, j), out.rfind("[", 0, j))
            pre = out[k + 1:j].split()
            if depth == 0:
                bare += 1
            elif k >= 0 and out[k] != "[" and all(w.startswith("@") for w in pre):
                found.append(pre)
    return found, bare


A.PLAIN_KILLS = True
bad, nex, nbare = {}, 0, 0
for n, sp in tables:
    out = A.meter_spec(A.fill_gaps(sp, A.route_gaps(KEY[0], KEY[1], n)), n)
    alts, bare = ex_alts(out)
    want = f"@h{A.plain_rest(n):g}"
    nex += len(alts)
    nbare += bare
    miss = [a for a in alts if not any(c.startswith("@h") for c in a)]
    wrong = [a for a in alts if any(c.startswith("@h") for c in a) and want not in a and not any(
        c.startswith("@h") and c != want for c in a)]
    if miss or wrong or bare:
        bad[n] = (miss[:2], wrong[:2], bare)
check(f"PLAIN_KILLS on: all {nex} EX aura alternatives hold an @h, no bare EX aura left", not bad and nex > 0,
      dict(list(bad.items())[:4]))
out = A.meter_spec(A.fill_gaps(A.CONVERT[KEY]["1,1"], A.route_gaps(KEY[0], KEY[1], "1,1")), "1,1")
check("1,1's conversion: its EX auras hold @h14", "@h14 ~d,b,4+bl" in out or "@h14 ~d,?b,4+bl" in out, out[:160])
out = A.meter_spec(A.fill_gaps(A.ROUTES[KEY]["R_aura_f4_ex"], A.route_gaps(KEY[0], KEY[1], "R_aura_f4_ex")),
                   "R_aura_f4_ex")
check("R_aura_f4_ex: its bare EX aura is {@h30 EX|plain}", "{@h30 ~d,b,4+bl|~d,b,4}" in out, out[:120])

# 4. the whole action set builds and parses with it on
try:
    ms = A.action_set("char_scorpion_j", "Hellfire")
    check(f"action_set builds with EX_AURA + CLOSEOUT + PLAIN_KILLS on ({len(ms)} macros)", len(ms) > 50)
except Exception as e:      # noqa: BLE001
    check("action_set builds with EX_AURA + CLOSEOUT + PLAIN_KILLS on", False, repr(e))
A.EX_AURA, A.CLOSEOUT, A.PLAIN_KILLS = False, False, False


# 5. the condition itself: @h14 holds above 14%, not at or below
class Script:
    def __init__(self, life):
        self.f, self.life = 499, life

    def frame(self):
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        me = Fighter(name="char_scorpion_a", life=1.0, meter=1.0, stamina=100.0, x=0.0, y=0.0, z=0.0,
                     action=0, flags=0, phase=0, move_hash=0)
        op = Fighter(name="char_kano_a", life=self.life, meter=0.0, stamina=100.0, x=0.0, y=150.0, z=0.0,
                     action=0, flags=0, phase=0, move_hash=0)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=op)


class Pad:
    kind = "test"

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        pass

    def release(self):
        pass

    def tap(self, *a, **k):
        pass


for life, want in ((0.056, False), (0.14, False), (0.20, True)):
    env = Env(Script(life), Pad())
    env.sync()
    env.next_frame()
    env.next_frame()
    got = env._best_ok(["all", "m1", "h14"], [])
    check(f"his life {life * 100:.1f}%, closing, a bar: the EX alternative @all @m1 @h14 holds = {want}", got is want, got)
src = open("train.py", encoding="utf-8").read()
check("train.py: --plain-kills auto = on with --online",
      '_actions.PLAIN_KILLS = args.plain_kills == "on" or (args.plain_kills == "auto" and bool(args.online))' in src)
check("train.py: recorded in meta", 'meta["plain_kills"]' in src)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
