"""12-18 aura tail gate (actions.aura_tail_spec, train.py --aura-tail-gap): every aura cancel's tail is guarded by
{@gN ...}, nothing else changes, every route parses, off = as before."""
import os as _os, re, sys as _sys
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT); _os.chdir(_ROOT)
_sys.modules["vgamepad"] = None
import mkx.actions as A
FAILS = []
def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"  {info}"))
    if not ok:
        FAILS.append(name)
K = ("char_scorpion_a", "Hellfire")
cap = {}
_route = A.route
def spy(name, spec, *a, **k):
    cap[name] = spec
    return _route(name, spec, *a, **k)
A.route = spy
# as train.py sets them online (the meter forms on, X-rays at 50)
A.EX_AURA, A.CLOSEOUT, A.XRAY_MIN = True, True, 50.0
def build(gap):
    A.AURA_TAIL_GAP = gap
    cap.clear()
    A.pro_macros(*K); A.convert_routes(*K)
    return dict(cap)
off, on = build(0.0), build(230.0)
check("same routes built", set(off) == set(on), (len(off), len(on)))
n_aura = n_tail = 0
bad = []
for name, sp in on.items():
    for m in A._AURA_CANCEL_RE.finditer(sp):
        n_aura += 1
    starts = A._aura_tail_starts(sp)
    n_tail += len(starts)
    for s in starts:
        if not sp.startswith("{@g230 ", s):
            bad.append((name, sp[s - 12:s + 30]))
check("every aura cancel's tail is guarded {@g230 ...}", not bad and n_tail > 0, bad[:3])
print(f"     {n_aura} aura cancels, {n_tail} tails guarded, in {sum(1 for sp in on.values() if '{@g230 ' in sp)} routes")
strip = lambda sp: re.sub(r"\{@g230 ", "", sp)
diff = [n for n in on if strip(on[n]).count("}") - on[n].count("{@g230 ") != strip(off[n]).count("}") or
        strip(on[n]).replace("}", "") != off[n].replace("}", "")]
check("nothing else changed (the routes minus the guards are the old ones)", not diff, diff[:3])
errs = []
for n, sp in on.items():
    try:
        A.route_steps(sp)
    except Exception as e:
        errs.append((n, repr(e)[:80]))
check("all routes parse", not errs, errs[:3])
# the guard parses into a one-alternative group whose condition is g230
st = A.route_steps("2,1 w14 ?24 ~d,b,4 r {@g230 2,1,4 w24 ?24 ~d,b,3 r}")
grp = [x for x in st if getattr(x, "best", ())]
check("the guard is a {...} step with the condition g230",
      len(grp) == 1 and len(grp[0].best) == 1 and tuple(grp[0].best[0][0]) == ("g230",), grp and grp[0].best)
check("a route with no aura is untouched", A.aura_tail_spec("2,1 w14 ?24 ~d,b,3 r 2,1 w14 ?24", 230) == "2,1 w14 ?24 ~d,b,3 r 2,1 w14 ?24")
check("an aura with no tail is untouched", A.aura_tail_spec("2,1 w14 ?24 ~d,b,4 r", 230) == "2,1 w14 ?24 ~d,b,4 r")
check("idempotent", all(A.aura_tail_spec(sp, 230) == sp for sp in on.values()))
check("the group form: each alternative's tail", A.aura_tail_spec("~d,b,4 {@m3 @bc r 2,1,4 xray r|r 2,1,4 w24 ?24}", 230)
      == "~d,b,4 {@m3 @bc r {@g230 2,1,4 xray r}|r {@g230 2,1,4 w24 ?24}}")
src = open(_os.path.join(_ROOT, "train.py"), encoding="utf-8").read()
check("train.py: --aura-tail-gap 230 by default, set before the routes are built, in meta",
      '"--aura-tail-gap", type=float, default=230.0' in src and "_actions.AURA_TAIL_GAP = max(0.0, float(args.aura_tail_gap))" in src
      and src.index("_actions.AURA_TAIL_GAP =") < src.index("pro_macros(") if "pro_macros(" in src else True)
print()
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)
