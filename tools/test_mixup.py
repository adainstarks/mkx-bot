"""Checks for the near-tie mixup (12-07, train.py --mixup-margin, mkx/bots.py
PolicyBot._mixup), no game needed:

- off by default: the best move every time, nothing counted
- on: in a free moment only allowed moves within the margin of the best allowed
  move come out, each about equally often; the counters (free picks, picks with
  a near move, picks changed) add up
- a masked best move: the mixup works around the best allowed move, never picks
  the masked one, and the mask counter still counts the masked best
- no masks at all (allowed() gives None): every move within the margin
- the best move, and nothing counted as free, when the opponent is in hitstun,
  when the bot is not free, or with a combo on the bot
- exploration unchanged: the same seed gives the same exploration draws with
  the mixup on (its own random stream)
- train.py takes --mixup-margin (default 0)
- tools/analysis/online_fights.py --ab: an arm with a margin shows how many free
  picks it changed, and the margin's own effect line comes out with three arms

    python tools/test_mixup.py [--runs DIR]
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.actions import action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402

PY = sys.executable
fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, default=ROOT / "data" / "runs")
a = ap.parse_args()

macros = action_set("char_scorpion_a", "Hellfire")
names = [m.name for m in macros]
me = SimpleNamespace(action=0, y=0.0, stamina=100.0, meter=0.0, life=1.0, phase=0, block_req=0,
                     name="char_scorpion_a", move_hash=0, z=0.0)
opp = SimpleNamespace(action=0, y=300.0, life=1.0, phase=0, block_req=0, name="char_tremor_a", move_hash=0, z=0.0)
st = {"free": True, "hit": False}
env = SimpleNamespace(seen=lambda: (me, opp), obs=lambda: np.zeros(4), aura_left=lambda lead=0: 0, net_delay=0,
                      free=lambda: st["free"], opponent_in_hitstun=lambda: st["hit"], combo_taken=0.0)
Q = {"q": np.zeros(len(macros))}


class Policy:
    def q(self, obs):
        return Q["q"].copy()


def new_bot(margin=0.0, seed=0, eps=0.0):
    b = PolicyBot(macros, policy=Policy(), epsilon=eps, seed=seed)
    b.mixup_margin = margin
    b.mix_rng = np.random.default_rng(1)
    return b


ok0 = PolicyBot(macros, policy=Policy()).allowed(env)
allowed = [i for i in range(len(macros)) if ok0 is None or ok0[i]]
masked = [i for i in range(len(macros)) if ok0 is not None and not ok0[i]]
pref = [names.index(n) for n in ("walk_f", "crouch", "block", "walk_b", "block_low") if n in names]
cand = [i for i in pref if i in allowed] + [i for i in allowed if i not in pref]
I1, I2, I3, I4 = cand[:4]
print(f"     {len(allowed)} of {len(macros)} moves allowed at 300 away; using {names[I1]}, {names[I2]}, "
      f"{names[I3]} (near) and {names[I4]} (not near); masked: {len(masked)}")


def set_q(**v):
    q = np.full(len(macros), -1.0)
    for i, x in v.items():
        q[int(i[1:])] = x
    Q["q"] = q


def picks(b, n):
    return [b.act(env) for _ in range(n)]


# ---- off
set_q(**{f"i{I1}": 1.0, f"i{I2}": 0.97, f"i{I3}": 0.96, f"i{I4}": 0.90})
b = new_bot()
check("off by default: the best move every time, nothing counted",
      (b.mixup_margin, set(picks(b, 200)), b.mixup_free, b.mixup_near, b.mixup_changed), (0.0, {I1}, 0, 0, 0))

# ---- on
b = new_bot(0.05)
p = picks(b, 3000)
freq = {names[i]: round(p.count(i) / len(p), 3) for i in sorted(set(p))}
print(f"     margin 0.05, 3000 picks: {freq}")
check("on: only the allowed moves within the margin come out", set(p), {I1, I2, I3})
check("on: each about a third (0.30-0.37)", all(0.30 <= p.count(i) / len(p) <= 0.37 for i in (I1, I2, I3)), True)
check("on: counters (free, near, changed = the picks that were not the best)",
      (b.mixup_free, b.mixup_near, b.mixup_changed), (3000, 3000, sum(x != I1 for x in p)))
set_q(**{f"i{I1}": 1.0, f"i{I2}": 0.90, f"i{I3}": 0.80})
b = new_bot(0.05)
check("on, no move within the margin: the best move, counted free but not near",
      (set(picks(b, 100)), b.mixup_free, b.mixup_near, b.mixup_changed), ({I1}, 100, 0, 0))

# ---- a masked best move
if masked:
    M = masked[0]
    set_q(**{f"i{M}": 2.0, f"i{I1}": 1.0, f"i{I2}": 0.98, f"i{I4}": 0.80})
    b = new_bot(0.05)
    p = picks(b, 600)
    check(f"masked best ({names[M]}): picks around the best allowed move, never the masked one",
          (set(p), b.masked_top), ({I1, I2}, 600))
else:
    print("skip the masked-best check: nothing masked at this range")

# ---- no masks at all
set_q(**{f"i{I1}": 1.0, f"i{I2}": 0.97, f"i{I3}": 0.96, f"i{I4}": 0.90})
J = masked[0] if masked else cand[5]
Q["q"][J] = 0.99
b = new_bot(0.05)
b.allowed = lambda e: None
check("no masks (allowed() gives None): every move within the margin", set(picks(b, 2000)), {I1, I2, I3, J})

# ---- not a free moment
set_q(**{f"i{I1}": 1.0, f"i{I2}": 0.97, f"i{I3}": 0.96})
for label, key, val in (("opponent in hitstun", "hit", True), ("the bot not free", "free", False)):
    st.update(free=True, hit=False)
    st[key] = val
    b = new_bot(0.05)
    check(f"{label}: the best move, nothing counted", (set(picks(b, 200)), b.mixup_free), ({I1}, 0))
st.update(free=True, hit=False)
env.combo_taken = 0.2
b = new_bot(0.05)
check("a combo on the bot: the best move, nothing counted", (set(picks(b, 200)), b.mixup_free), ({I1}, 0))
env.combo_taken = 0.0

# ---- exploration unchanged
b0, b1 = new_bot(0.0, seed=7, eps=0.3), new_bot(0.05, seed=7, eps=0.3)
p0, p1 = picks(b0, 600), picks(b1, 600)
explored = [k for k, x in enumerate(p0) if x != I1]
check("exploration unchanged: same draws with the mixup on (random state, the explored picks)",
      (b0.rng.bit_generator.state == b1.rng.bit_generator.state, all(p1[k] == p0[k] for k in explored),
       len(explored) > 50), (True, True, True))

# ---- train.py
r = subprocess.run([PY, "-c", "import sys; sys.argv=['x']; import train; "
                    "d = train.parse_args(['--weights', 'w.npz']); g = train.parse_args(['--weights', 'w.npz', "
                    "'--mixup-margin', '0.05']); print(repr((d.mixup_margin, g.mixup_margin)))"],
                   capture_output=True, text=True, cwd=ROOT, timeout=120)
check("train.py --mixup-margin (default 0)", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:],
      "(0.0, 0.05)")

# ---- the online A/B reader
src = sorted(p.parent for p in a.runs.glob("*online*/meta.json") if p.parent.name[:11] >= "1205_0902")
src = [p for p in src if any(p.glob("chunk_*.npz"))][:30]
if len(src) < 12:
    print(f"skip the reader checks: {len(src)} online runs since 1205_0902 under {a.runs}")
else:
    tmp = Path(tempfile.mkdtemp(prefix="mx_"))
    try:
        arms = (("m", "weights/hellfire_h6m/latest.npz", 0.0), ("o", "weights/hellfire_h6o/latest.npz", 0.0),
                ("x", "weights/hellfire_h6m/latest.npz", 0.05))
        want_free = want_changed = 0
        for k, p in enumerate(src):
            q = tmp / "runs" / p.name
            shutil.copytree(p, q)
            arm, wts, mg = arms[k % 3]
            m = json.loads((q / "meta.json").read_text())
            m.update(ab="mx", arm=arm, ab_block=f"t:{k // 3}", weights=wts, mixup_margin=mg)
            (q / "meta.json").write_text(json.dumps(m, indent=1))
            if arm == "x" and (q / "curve.jsonl").exists():
                rows = [json.loads(x) for x in (q / "curve.jsonl").read_text().splitlines() if x.strip()]
                for row in rows:
                    row.update(mixup_free=10, mixup_near=6, mixup_changed=4)
                want_free, want_changed = want_free + 10 * len(rows), want_changed + 4 * len(rows)
                (q / "curve.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        r = subprocess.run([PY, str(ROOT / "tools" / "analysis" / "online_fights.py"), "--runs", str(tmp / "runs"),
                            "--ab", "mx"], capture_output=True, text=True, timeout=600)
        lines = r.stdout.splitlines()
        mixl = [x for x in lines if "near-tie mixup" in x]
        fac = [x for x in lines if x.startswith("mixup margin: 0.05 minus 0.0")]
        print("     " + (mixl[0] if mixl else r.stderr[-400:]))
        check("reader --ab: the margin's arm shows the free picks it changed",
              (r.returncode, len(mixl), mixl[0].split()[0] if mixl else None,
               f"changed {want_changed} of {want_free}" in (mixl[0] if mixl else "")), (0, 1, "x", True))
        check("reader --ab: the margin's own effect line with three arms", len(fac), 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not fails else f"{fails} FAILED")
