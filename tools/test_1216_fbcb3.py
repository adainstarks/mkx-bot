"""12-16 the FBC on a blocked b+3 (train.py --fbc-b3 RATE --fbc-b3-form full|short; mkx/actions.py FBC_B3,
mkx/env.py @blk). Run with the torch venv: python tools/test_1216_fbcb3.py"""
import os as _os
import sys as _sys
import types as _types
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
import mkx.actions as _A  # noqa: E402
from mkx.env import Env as _Env  # noqa: E402
import train  # noqa: E402

FAILS = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


def _sets(low=True, combo=0.0, b3=0.0, form="full"):
    _A.LOW_CONVERT, _A.FBC_COMBO, _A.FBC_B3, _A.FBC_B3_FORM = low, combo, b3, form
    out = {m.name: m for m in _A.action_set("char_scorpion_a", "Hellfire")}
    _A.LOW_CONVERT, _A.FBC_COMBO, _A.FBC_B3, _A.FBC_B3_FORM = False, 0.0, 0.0, "full"
    return out


def _misses(steps, acc=None):
    acc = [] if acc is None else acc
    for st in steps:
        if st.on_miss:
            acc.append(st.on_miss)
        for _, sub in st.best:
            _misses(sub, acc)
        for sub in st.choice:
            _misses(sub, acc)
    return acc


FB_FULL = tuple(_A.route_steps("fbc16.6 near180 " + _A._FBC_MIX))
FB_SHORT = tuple(_A.route_steps("b+1 fbt16.6 near180 " + _A._FBC_MIX))
REST = {"b+3,2,f+2": tuple(_A.route_steps("w1 2,f+2")), "b+3,2": tuple(_A.route_steps("w1 2"))}

base = _sets(low=True, combo=1.0)
off = _sets(low=True, combo=1.0, b3=0.0)
check("--fbc-b3 0: every macro exactly as before", {n: m.steps for n, m in base.items()}
      == {n: m.steps for n, m in off.items()})

on = _sets(low=True, combo=1.0, b3=1.0)
check("--fbc-b3 1.0: only b+3,2,f+2, b+3,2 and the punishes' R_b3, b3 change",
      sorted(n for n in base if base[n].steps != on[n].steps) == ["R_b3", "b+3,2", "b+3,2,f+2", "b3"])
ok = True
for name in ("b+3,2,f+2", "b+3,2"):
    ms = _misses(on[name].steps)
    ok &= len(ms) >= 2          # the FBC combo's ~d,?b,1 and the spear's ~b,?f,1 confirms
    for m in ms:
        ok &= len(m) == 1 and len(m[0].best) == 2
        (c1, a1), (c2, a2) = m[0].best
        ok &= c1 == ("blk", "s78") and tuple(a1) == FB_FULL and c2 == () and tuple(a2) == REST[name]
check("--fbc-b3 1.0: every b+3 confirm misses into {@blk @s78 FBC | the string's rest}", ok)
# the hit paths are untouched: strip the miss branches and compare with the old ones
import dataclasses as _dc  # noqa: E402


def _strip(steps):
    out = []
    for st in steps:
        st = _dc.replace(st, on_miss=(), best=tuple((c, _strip(s)) for c, s in st.best),
                         choice=tuple(_strip(s) for s in st.choice))
        out.append(st)
    return tuple(out)


check("--fbc-b3 1.0: the hit paths are the same as before",
      all(_strip(on[n].steps) == _strip(base[n].steps) for n in ("b+3,2,f+2", "b+3,2")))

part = _sets(low=True, combo=1.0, b3=0.36)
m = _misses(part["b+3,2,f+2"].steps)[0][0]
ch = m.best[0][1][0].choice if m.best and m.best[0][1] else ()
check("--fbc-b3 0.36: 7 of 20 FBC, 13 the string's rest",
      m.best[0][0] == ("blk", "s78") and len(ch) == 20 and sum(tuple(c) == FB_FULL for c in ch) == 7
      and sum(tuple(c) == REST["b+3,2,f+2"] for c in ch) == 13 and tuple(m.best[1][1]) == REST["b+3,2,f+2"])

short = _sets(low=True, combo=1.0, b3=1.0, form="short")
forms = []
spec = _A.fbc_b3_miss("~d,?b,1", "w1 2", rate=1.0)
_A.FBC_B3_FORM = "short"
spec_s_d, spec_s_b = _A.fbc_b3_miss("~d,?b,1", "w1 2", rate=1.0), _A.fbc_b3_miss("~b,?f,1", "w1 2", rate=1.0)
_A.FBC_B3_FORM = "full"
check("--fbc-b3-form short: b+1 + the FBC tail after a d-held confirm, the full fbc after a b-held one",
      "b+1 fbt16.6" in spec_s_d and "fbc16.6" in spec_s_b and "fbt" not in spec_s_b and "fbc16.6" in spec
      and any(tuple(x[0].best[0][1]) == FB_SHORT for x in _misses(short["b+3,2,f+2"].steps))
      and any(tuple(x[0].best[0][1]) == FB_FULL for x in _misses(short["b+3,2,f+2"].steps)))
_nl_on, _nl_off = _sets(low=False, b3=1.0), _sets(low=False)
check("without --low-convert, --fbc-b3 changes only the punishes' R_b3 and b3",
      sorted(n for n in _nl_off if _nl_off[n].steps != _nl_on[n].steps) == ["R_b3", "b3"])

# 12-16 01:1x the punishes' b+3 routes: the FBC when blocked, else the route stops (a best step nothing holds)
NEVER = tuple(_A.route_steps(_A._NEVER))
ok = True
for name, n_conf in (("R_b3", 1), ("b3", 3)):      # b3 with --fbc-combo: the aura / FBC combo / plain alternatives
    ms = _misses(on[name].steps)
    ok &= len(ms) == n_conf
    for m in ms:
        ok &= len(m) == 1 and len(m[0].best) == 1 and m[0].best[0][0] == ("blk", "s78") \
            and tuple(m[0].best[0][1]) == FB_FULL
    ok &= _strip(on[name].steps) == _strip(base[name].steps)
check("--fbc-b3 1.0: R_b3 and b3 miss into {@blk @s78 FBC} and nothing else; hit paths as before", ok)
check("the stop alternative never holds (no stamina reaches 101)",
      len(NEVER) == 1 and NEVER[0].best[0][0] == ("s101",)
      and not _Env._best_ok(_types.SimpleNamespace(seen=lambda: (_types.SimpleNamespace(stamina=100.0, y=0.0),
                                                                  _types.SimpleNamespace(action=0, y=100.0, life=1.0)),
                                                    _neutral_dash_cached=lambda alt: False, pursuit_on=lambda: False,
                                                    CLONE_RULE=False, _tele_starts=lambda alt: (),
                                                    wall_gaps=lambda: (500.0, 500.0), CORNER=220, EX_BAR=0.33332),
                            ("s101",), NEVER[0].best[0][1]))
part_p = _sets(low=True, combo=1.0, b3=0.36)
mp = _misses(part_p["R_b3"].steps)[0][0]
chp = mp.best[0][1][0].choice if mp.best and mp.best[0][1] else ()
check("--fbc-b3 0.36 on R_b3: 7 of 20 FBC, 13 stop; nothing else when not blocked",
      len(mp.best) == 1 and mp.best[0][0] == ("blk", "s78") and len(chp) == 20
      and sum(tuple(c) == FB_FULL for c in chp) == 7 and sum(tuple(c) == NEVER for c in chp) == 13)
sm = _misses(short["b3"].steps)
check("--fbc-b3-form short on b3: the FBC combo's d-held confirm gets b+1 + tail, the b-held ones the full fbc",
      sorted(tuple(x[0].best[0][1]) == FB_SHORT for x in sm) == [False, False, True]
      and all(tuple(x[0].best[0][1]) in (FB_SHORT, FB_FULL) for x in sm))
check("fbc_b3_route leaves other specs and rate 0 alone",
      _A.fbc_b3_route("1,2,3 w3", rate=1.0) == "1,2,3 w3"
      and _A.fbc_b3_route("b+3 ~b,?f,1 r", rate=0.0) == "b+3 ~b,?f,1 r"
      and _A.fbc_b3_route("b+3 w3 ~b,f,?1 r", rate=1.0) == "b+3 w3 ~b,f,?1 r")


# @blk: he is in blockstun on the seen state
def _stub(opp_action, stamina=100.0):
    me = _types.SimpleNamespace(stamina=stamina, y=0.0, meter=0.0, life=1.0)
    opp = _types.SimpleNamespace(action=opp_action, y=100.0, life=1.0)
    return _types.SimpleNamespace(_neutral_dash_cached=lambda alt: False, pursuit_on=lambda: False,
                                  CLONE_RULE=False, _tele_starts=lambda alt: (), seen=lambda: (me, opp),
                                  wall_gaps=lambda: (500.0, 500.0), CORNER=220, EX_BAR=0.33332)


check("@blk holds in blockstun (0x4A, 0x4B), not in a hit reaction or free",
      _Env._best_ok(_stub(0x4A00), ("blk",), ()) and _Env._best_ok(_stub(0x4B12), ("blk",), ())
      and not _Env._best_ok(_stub(0x4600), ("blk",), ()) and not _Env._best_ok(_stub(0x0000), ("blk",), ()))
check("@blk @s78: no FBC under the run's stamina",
      not _Env._best_ok(_stub(0x4A00, stamina=68.0), ("blk", "s78"), ())
      and _Env._best_ok(_stub(0x4A00, stamina=80.0), ("blk", "s78"), ()))

a = train.parse_args(["--pid", "1", "--fbc-b3", "0.36", "--fbc-b3-form", "short"])
d = train.parse_args(["--pid", "1"])
check("train.py --fbc-b3 0.36 --fbc-b3-form short parse; off / full unless given",
      a.fbc_b3 == 0.36 and a.fbc_b3_form == "short" and d.fbc_b3 == 0.0 and d.fbc_b3_form == "full")

# 12-16 18:4x --fbc-b3-hold / --fbc-b3-gate (the A/B: the run 5 frames late, the fireball only at contact frame 10)
check("defaults (hold 16, no gate): the FBC branch exactly as tested",
      _A.fbc_b3_miss("~b,?f,1", None, rate=1.0) == "{@blk @s78 fbc16.6 near180 " + _A._FBC_MIX + "}"
      and _A.fbc_b3_miss("~d,?b,1", "w1 2", rate=1.0) == "{@blk @s78 fbc16.6 near180 " + _A._FBC_MIX + "|w1 2}")
_A.FBC_B3_HOLD, _A.FBC_B3_GATE = 5, 10
g_b = _A.fbc_b3_miss("~b,?f,1", None, rate=1.0)
_A.FBC_B3_FORM = "short"
g_d = _A.fbc_b3_miss("~d,?b,1", "w1 2", rate=1.0)
_A.FBC_B3_FORM = "full"
gated = _sets(low=True, combo=1.0, b3=1.0)
_A.FBC_B3_HOLD, _A.FBC_B3_GATE = 16, 0
FB5 = tuple(_A.route_steps("fbc5.6 near180 " + _A._FBC_MIX))
check("--fbc-b3-hold 5 --fbc-b3-gate 10: {@blk @s78 @ck10 fbc5.6 ...} (short form: b+1 fbt5.6)",
      g_b == "{@blk @s78 @ck10 fbc5.6 near180 " + _A._FBC_MIX + "}"
      and g_d == "{@blk @s78 @ck10 b+1 fbt5.6 near180 " + _A._FBC_MIX + "|w1 2}")
ok = True
for name in ("b+3,2,f+2", "b+3,2", "R_b3", "b3"):
    for mm in _misses(gated[name].steps):
        ok &= mm[0].best[0][0] == ("blk", "s78", "ck10") and tuple(mm[0].best[0][1]) == FB5
    ok &= _strip(gated[name].steps) == _strip(base[name].steps)
check("gated, hold 5: every b+3 confirm's FBC branch has @ck10 and the 5-frame hold; hit paths as before", ok)
check("the 5-frame hold: 1 held 5 frames after b+1, then the run (11 frames sooner than 16)",
      [s.frames for s in FB5[:7]] == [2, 2, FB5[2].frames, 5, 2, 2, 6] and FB5[3].frames == 5)


def _stub_ck(react_at, move_at):
    st = _stub(0x4A00)
    st._opp_react_at, st._my_move_at = react_at, move_at
    return st


check("@ck10: his reaction began 10 frames into the bot's move yes, 11 no, before the move no",
      _Env._best_ok(_stub_ck(110, 100), ("ck10",), ()) and _Env._best_ok(_stub_ck(100, 100), ("ck10",), ())
      and not _Env._best_ok(_stub_ck(111, 100), ("ck10",), ()) and not _Env._best_ok(_stub_ck(95, 100), ("ck10",), ())
      and not _Env._best_ok(_stub_ck(110, 100), ("blk", "s78", "ck9"), ()))
a2 = train.parse_args(["--pid", "1", "--fbc-b3-hold", "5", "--fbc-b3-gate", "10"])
check("train.py --fbc-b3-hold 5 --fbc-b3-gate 10 parse; 16 / 0 unless given",
      a2.fbc_b3_hold == 5 and a2.fbc_b3_gate == 10 and d.fbc_b3_hold == 16 and d.fbc_b3_gate == 0)

# 12-16 20:1x --fbc-b3-after guard (the gated A/B: the run at +24, still hit after 12 of 14; the CPU presses at once)
check("default after: the mix at once, as tested", _A.FBC_B3_AFTER == "mix" and d.fbc_b3_after == "mix"
      and _A.fbc_b3_miss("~b,?f,1", None, rate=1.0) == "{@blk @s78 fbc16.6 near180 " + _A._FBC_MIX + "}")
_A.FBC_B3_HOLD, _A.FBC_B3_GATE, _A.FBC_B3_AFTER = 5, 10, "guard"
k_b = _A.fbc_b3_miss("~b,?f,1", None, rate=1.0)
k_r = _A.fbc_b3_miss("~d,?b,1", "w1 2", rate=0.36)
guarded = _sets(low=True, combo=1.0, b3=1.0)
_A.FBC_B3_HOLD, _A.FBC_B3_GATE, _A.FBC_B3_AFTER = 16, 0, "mix"
FBG = tuple(_A.route_steps("fbc5.6 near180 guard24 w2 " + _A._FBC_MIX))
check("--fbc-b3-after guard: {@blk @s78 @ck10 fbc5.6 near180 guard24 w2 <mix>}; at 0.36 7 of 20, else the rest",
      k_b == "{@blk @s78 @ck10 fbc5.6 near180 guard24 w2 " + _A._FBC_MIX + "}"
      and k_r.count("fbc5.6 near180 guard24 w2 ") == 7 and k_r.count("w1 2") == 14)
ok = True
for name in ("b+3,2,f+2", "b+3,2", "R_b3", "b3"):
    for mm in _misses(guarded[name].steps):
        ok &= mm[0].best[0][0] == ("blk", "s78", "ck10") and tuple(mm[0].best[0][1]) == FBG
    ok &= _strip(guarded[name].steps) == _strip(base[name].steps)
check("guard after, hold 5, gate 10: every b+3 confirm's FBC branch ends in the guard and the mix; hit paths as before",
      ok)
gi = [i for i, s in enumerate(FBG) if s.guard]
check("the guard: 24 frames, after the run's near180, then 2 frames of nothing and the mix",
      len(gi) == 1 and FBG[gi[0]].frames == 24 and FBG[gi[0] - 1].if_near == 180 and FBG[gi[0] + 1].frames == 2
      and not FBG[gi[0] + 1].buttons and bool(FBG[gi[0] + 2].choice) and FBG[:gi[0]] == FB5[:gi[0]])
a3 = train.parse_args(["--pid", "1", "--fbc-b3-after", "guard"])
check("train.py --fbc-b3-after guard parse; mix unless given", a3.fbc_b3_after == "guard")

# 12-16 22:1x guardN.C and --fbc-b3-after fullguard (the hk A/B: his delayed press beat the guard's 3 calm frames)
g0, g1, g2 = _A.route_steps("guard30"), _A.route_steps("guard24"), _A.route_steps("guard24.24")
check("guard tokens: guard30 / guard24 end after 3 calm frames as before, guard24.24 after 24",
      (g0[0].frames, g0[0].guard_calm, g1[0].frames, g1[0].guard_calm, g2[0].frames, g2[0].guard_calm)
      == (30, 3, 24, 3, 24, 24) and g0[0].guard and g2[0].guard)
_A.FBC_B3_HOLD, _A.FBC_B3_GATE, _A.FBC_B3_AFTER = 5, 10, "fullguard"
k_f = _A.fbc_b3_miss("~b,?f,1", None, rate=1.0)
full = _sets(low=True, combo=1.0, b3=1.0)
_A.FBC_B3_AFTER = "guard"
k_g = _A.fbc_b3_miss("~b,?f,1", None, rate=1.0)
_A.FBC_B3_HOLD, _A.FBC_B3_GATE, _A.FBC_B3_AFTER = 16, 0, "mix"
FBF = tuple(_A.route_steps("fbc5.6 near180 guard24.24 w2 " + _A._FBC_MIX))
check("--fbc-b3-after fullguard: {@blk @s78 @ck10 fbc5.6 near180 guard24.24 w2 <mix>}; guard unchanged",
      k_f == "{@blk @s78 @ck10 fbc5.6 near180 guard24.24 w2 " + _A._FBC_MIX + "}"
      and k_g == "{@blk @s78 @ck10 fbc5.6 near180 guard24 w2 " + _A._FBC_MIX + "}")
ok = True
for name in ("b+3,2,f+2", "b+3,2", "R_b3", "b3"):
    for mm in _misses(full[name].steps):
        ok &= mm[0].best[0][0] == ("blk", "s78", "ck10") and tuple(mm[0].best[0][1]) == FBF
    ok &= _strip(full[name].steps) == _strip(base[name].steps)
fi = [i for i, s in enumerate(FBF) if s.guard]
check("fullguard: every b+3 confirm's FBC branch ends in the 24-calm guard and the mix; the rest as guard's",
      ok and len(fi) == 1 and FBF[fi[0]].guard_calm == 24 and FBF[fi[0]].frames == 24
      and FBF[:fi[0]] == FBG[:fi[0]] and FBF[fi[0] + 1:] == FBG[fi[0] + 1:])
a4 = train.parse_args(["--pid", "1", "--fbc-b3-after", "fullguard"])
check("train.py --fbc-b3-after fullguard parse", a4.fbc_b3_after == "fullguard")

print("\nall ok" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
