"""12-18 raw-4 branch (actions.raw4_spec, the ?N[spec] confirm, train.py --raw4): only the routes opening with the
blind 2,1,4 change; there the 2,1's confirm keeps the rest as written and its miss plays the spear and its tail
after the 4's own hit; no EX is added; every route parses; the env's miss branch starts with a fresh old_block;
off (or with --confirm-214) = as before."""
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
    cap[(len(cap), name)] = spec
    return _route(name, spec, *a, **k)
A.route = spy
A.EX_AURA, A.CLOSEOUT, A.XRAY_MIN, A.AURA_TAIL_GAP = True, True, 50.0, 230.0   # as online
def build(raw4, c214=False):
    A.RAW4, A.CONFIRM_214 = raw4, c214
    cap.clear()
    A.pro_macros(*K); A.convert_routes(*K)
    return {k[1] + f"#{k[0]}": v for k, v in cap.items()}
off, on = build(False), build(True)
check("same routes built", list(off) == list(on), (len(off), len(on)))
changed = [n for n in on if on[n] != off[n]]
check("only the blind 2,1,4 openers change", sorted(set(n.split("#")[0] for n in changed)) == ["2,1,4", "2,1,4~tele"],
      changed)
for n in changed:
    a, b = off[n], on[n]
    check(f"{n}: opens 2,1,4 w24 ?3[...]", b.startswith("2,1,4 w24 ?3[?+20 r ~b,f,1 ?60 r f+4 w20 ?24 "), b[:80])
    # the branch removed = the route as before, the 2,1's confirm cut to 3 frames
    d, j = 0, b.index("[")
    for k in range(j, len(b)):
        d += (b[k] in "[{") - (b[k] in "]}")
        if d == 0:
            break
    branch, rest = b[j + 1:k], b[k + 1:]
    check(f"{n}: the rest as written", "2,1,4 w24 ?24" + rest == a, (rest[:60], a[:60]))
    check(f"{n}: no EX in the branch", "+bl" not in branch, branch)
    check(f"{n}: the spear tail's aura guarded", "~d,b,4 r {@g230 " in branch, branch[:200])
    st = A.route_steps(b)
    q = [s for s in st if s.until_hit and s.on_miss]
    check(f"{n}: a 3-frame confirm with the branch", len(q) == 1 and q[0].frames == 3 and not q[0].fresh, q)
    br = q[0].on_miss if q else ()
    check(f"{n}: branch waits for a fresh hit first", bool(br) and br[0].until_hit and br[0].fresh and br[0].frames == 20)
bad = []
for n, sp in on.items():
    try:
        A.route_steps(sp)
    except Exception as e:      # noqa: BLE001
        bad.append((n, str(e)[:80]))
check("every route parses", not bad, bad[:3])
c214 = build(True, c214=True)
c214_off = build(False, c214=True)
check("with --confirm-214 the raw-4 branch stays out", c214 == c214_off)
# grammar: ?N[spec]
st = A.route_steps("2,1 w14 ?5[w2 3] ~d,b,4")
q = [x for x in st if x.until_hit]
check("?5[w2 3] parses as a 5-frame confirm with a miss branch",
      len(q) == 1 and q[0].frames == 5 and q[0].on_miss and q[0].on_miss[0].frames == 2 and any(x.special for x in st), q)
# env: the miss branch gets a fresh old_block
src = open(_os.path.join(_ROOT, "mkx", "env.py"), encoding="utf-8").read()
check("env: miss branch plays with [self.starter_failed()]",
      "self._play(Macro(macro.name, st.on_miss), frame, acc, [self.starter_failed()])" in src)
tsrc = open(_os.path.join(_ROOT, "train.py"), encoding="utf-8").read()
check("train.py: --raw4 default on, set before the routes, in the meta",
      re.search(r'"--raw4", choices=\["on", "off"\], default="on"', tsrc) is not None
      and '_actions.RAW4 = args.raw4 == "on"' in tsrc and 'meta["raw4"] = args.raw4' in tsrc)
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED")
_sys.exit(1 if FAILS else 0)
