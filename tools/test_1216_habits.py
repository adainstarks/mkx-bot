"""12-16 (docs/BOLT_ONS.md part 4): the habit block (mkx/features.py HabitTracker), on made-up frames and, with
--runs, on recorded fights.

Made-up frames (the bot is p1; rows in the recording layout through mkx.dataset.state_from_row):
1. a jump-in on the bot's get-up counts, a get-up without one only counts as a get-up;
2. after his blockstun: an attack, a throw, a jump, nothing for 30 frames -> presses, throws, jumps, waits;
3. his attacks: hit heights from block_req, throws counted apart, strings split at a gap over 10 frames;
4. the bot's whiff then a 2-frame hit on it -> a punished whiff; a blocked attack is no whiff; a lone hit frame
   is a chip blip, not a punish; a late contact within 6 frames (a projectile) is no whiff;
5. a life refill starts a round: the round's counts start again, the match's go on, the round number moves;
6. the Featurizer: habits=True adds N_HABIT numbers at the end (279 with the extra block and 78 moves), they
   are the tracker's, and with a reaction delay the tracker sees each frame that many frames late;
7. a resync (Featurizer.reset: the run's start, the online intro's side probe) leaves the habit counts be, so
   play (which resyncs) and the learner (which never does) count the same frames;
8. layout_of reads (extra, habits) from a net's input width (play picks its features by it);
9. r2d3.grow_inputs widens a 244-input file to 279 with zero weights: the same values whatever the habit
   numbers; the learner's teacher, a 244-input file, sees the first 244 of the learner's 279;
10. a 279-input file loads for play (RecurrentQPolicy, 279 inputs).
With --runs DIR: the counts over recorded fights (how many of each, per fight and per minute), as a sanity read,
and with --teacher H6M.npz also the learner end to end: a plain small run, then --habits started from it with it
as the teacher (its file 279 wide, feature version 4, the habit weights moved off zero).

usage: python tools/test_1216_habits.py [--runs DIR --n 60 [--teacher H6M.npz]]   (no game, no pads)
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mkx.dataset import read_meta, state_from_row  # noqa: E402
from mkx.features import (N_EXTRA, N_HABIT, N_HABIT_SCALE, VERSION_HABITS, Featurizer,  # noqa: E402
                          HabitTracker, layout_of, obs_size)

ROOT = Path(__file__).resolve().parents[1]

FAILS = 0
NAMES = ("char_scorpion_a", "char_jax_a")


def check(ok: bool, what: str, info: str = "") -> None:
    global FAILS
    print(("ok    " if ok else "FAIL  ") + what + (f"  ({info})" if info else ""), flush=True)
    FAILS += not ok


class Fight:
    """Made-up frames: set each fighter's fields, then `frames(n)` records n rows as they are."""

    def __init__(self) -> None:
        self.f = 0
        self.me = dict(life=1.0, z=0.0, action=0, hash=0, req=-1)
        self.him = dict(life=1.0, z=0.0, action=0, hash=0, req=-1)
        self.rows: list[np.ndarray] = []

    def frames(self, n: int, me: dict | None = None, him: dict | None = None) -> "Fight":
        self.me.update(me or {})
        self.him.update(him or {})
        for _ in range(n):
            r = np.full(29, 0.0)
            r[0] = self.f
            r[1], r[5], r[6] = self.me["life"], self.me["z"], self.me["action"]
            r[9], r[13], r[14] = self.him["life"], self.him["z"], self.him["action"]
            r[19], r[20] = self.me["hash"], self.me["req"]
            r[21], r[22] = self.him["hash"], self.him["req"]
            r[27] = r[28] = -1
            self.rows.append(r)
            self.f += 1
        return self

    def track(self) -> HabitTracker:
        t = HabitTracker(0)
        for r in self.rows:
            t.step(state_from_row(r, NAMES))
        return t


IDLE = {"action": 0, "z": 0.0, "hash": 0, "req": -1}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--teacher", default="")
    a = ap.parse_args()

    # 1. get-ups
    f = Fight().frames(10)
    f.frames(30, me={"action": 0x6200}).frames(5, me={"action": 0x2003})
    f.frames(8, him={"action": 0x2004, "z": 60.0}).frames(30, me=IDLE, him=IDLE)       # jumps in after it
    f.frames(30, me={"action": 0x6200}).frames(40, me=IDLE)                             # no jump-in
    t = f.track()
    check((t.match.getups, t.match.jumpins) == (2, 1), "get-ups: one with a jump-in, one without",
          f"get-ups {t.match.getups}, jump-ins {t.match.jumpins}")
    f2 = Fight().frames(30, me={"action": 0x6200}).frames(25, me=IDLE).frames(10, him={"action": 0x2004, "z": 60.0})
    t2 = f2.track()
    check((t2.match.getups, t2.match.jumpins) == (1, 0), "a jump 25 frames after the get-up is not on it")

    # 2. after blocking
    f = Fight().frames(5)
    for then in ({"action": 0x5200, "hash": 11}, {"action": 0x1200}, {"action": 0x2004, "z": 60.0}, None):
        f.frames(10, him={"action": 0x4A00, "z": 0.0, "hash": 0}).frames(4, him=IDLE)
        if then:
            f.frames(6, him=then).frames(5, him=IDLE)
        else:
            f.frames(40, him=IDLE)
    t = f.track()
    check(t.match.after == [1, 1, 1, 1], "after his blockstun: a press, a throw, a jump, a wait",
          f"{t.match.after}")

    # 3. attacks, heights, throws, strings
    f = Fight().frames(5)
    f.frames(8, him={"action": 0x5200, "hash": 1, "req": 2})          # low
    f.frames(3, him={"action": 0x5300, "hash": 2, "req": 1})          # mid, same string (no gap)
    f.frames(5, him=IDLE).frames(8, him={"action": 0x5200, "hash": 3, "req": 3})     # overhead, gap 5: same string
    f.frames(20, him=IDLE).frames(8, him={"action": 0x5200, "hash": 4, "req": 0})    # high, gap 20: new string
    f.frames(10, him=IDLE).frames(20, him={"action": 0x1200, "hash": 5, "req": 12})  # a throw (gap 10: same string?)
    f.frames(10, him=IDLE)
    t = f.track()
    m = t.match
    check(m.attacks == 4 and m.throws == 1, "his attacks and throws counted apart", f"{m.attacks}, {m.throws}")
    check(m.heights == [1, 1, 1, 1], "hit heights high / mid / low / overhead from block_req", f"{m.heights}")
    check((m.strings, m.string_hits) == (2, 4), "strings split at gaps over 10 frames",
          f"strings {m.strings}, attacks in them {m.string_hits}")

    # 4. whiffs and punishes
    f = Fight().frames(5)
    f.frames(12, me={"action": 0x5200, "hash": 7}).frames(10, me=IDLE)                 # a whiff
    f.frames(3, me={"action": 0x4600}).frames(10, me=IDLE)                            # punished
    f.frames(12, me={"action": 0x5200, "hash": 8}, him={"action": 0x4A00})            # blocked: no whiff
    f.frames(10, me=IDLE, him=IDLE)
    f.frames(12, me={"action": 0x5200, "hash": 9}).frames(10, me=IDLE)                 # a whiff ...
    f.frames(1, me={"action": 0x4600}).frames(40, me=IDLE)                            # ... a chip blip only
    f.frames(12, me={"action": 0x5200, "hash": 10}).frames(3, me=IDLE)                 # a fireball ...
    f.frames(4, him={"action": 0x4600}).frames(40, him=IDLE)                          # ... that hits 3 frames late
    f.frames(12, me={"action": 0x5200, "hash": 12}).frames(3, me={"action": 0x4600}).frames(40, me=IDLE)  # beaten
    t = f.track()
    check((t.match.whiffs, t.match.punished) == (2, 1),
          "whiffs: one punished, one only chipped; blocked, late-hitting and beaten attacks are no whiffs",
          f"whiffs {t.match.whiffs}, punished {t.match.punished}")

    # 5. rounds
    f = Fight().frames(5).frames(30, me={"action": 0x6200}).frames(30, me=IDLE)
    f.frames(5, me={"life": 0.3}, him={"life": 0.5}).frames(5, me={"life": 1.0}, him={"life": 1.0})
    f.frames(30, me={"action": 0x6200}).frames(30, me=IDLE)
    t = f.track()
    check(t.round_no == 1 and t.round.getups == 1 and t.match.getups == 2,
          "a life refill: the round's counts start again, the match's go on",
          f"round {t.round_no}, round get-ups {t.round.getups}, match {t.match.getups}")
    out = np.zeros(N_HABIT, np.float32)
    t.write(out, 0)
    check(out[1] == 0.25 and out[N_HABIT_SCALE + 1] == 0.5 and out[-1] == 0.5,
          "written: round and match scales, then the round number", f"{out[1]}, {out[N_HABIT_SCALE + 1]}, {out[-1]}")

    # 6. the Featurizer
    check(obs_size(78, True, True) == 244 + N_HABIT == 279, "with habits: 279 inputs (244 + 35)")
    fz = Featurizer(0, 78, 0, extra=True, habits=True)
    fz0 = Featurizer(0, 78, 0, extra=True)
    rows = Fight().frames(10).frames(30, me={"action": 0x6200}).frames(5, me={"action": 0x2003}) \
        .frames(8, him={"action": 0x2004, "z": 60.0}).frames(30, me=IDLE, him=IDLE).rows
    for r in rows:
        st = state_from_row(r, NAMES)
        fz.push(st)
        fz0.push(st)
    o, o0 = fz.obs(3), fz0.obs(3)
    check(len(o) == 279 and np.array_equal(o[:244], o0), "the first 244 inputs are the same as without habits")
    check(o[244] == 1.0 and o[245] == 0.25, "the habit numbers are the tracker's (a jump-in on 1 get-up)",
          f"{o[244]}, {o[245]}")
    fd = Featurizer(0, 78, 3, extra=True, habits=True)
    for r in rows[:-2]:
        fd.push(state_from_row(r, NAMES))
    seen = fd.habits._life is not None
    fe = Fight().frames(3)
    fe3 = Featurizer(0, 78, 3, extra=True, habits=True)
    for r in fe.rows:
        fe3.push(state_from_row(r, NAMES))
    check(seen and fe3.habits._life is None, "with a reaction delay of 3 the tracker sees nothing in the first 3 frames")

    # 7. a resync leaves the counts be
    big = Fight().frames(5)
    for _ in range(3):
        big.frames(30, me={"action": 0x6200}).frames(5, me={"action": 0x2003})
        big.frames(8, him={"action": 0x2004, "z": 60.0}).frames(30, me=IDLE, him=IDLE)
        big.frames(10, him={"action": 0x4A00}).frames(4, him=IDLE).frames(6, him={"action": 0x5200, "hash": 3, "req": 1})
        big.frames(20, him=IDLE)
    fa, fb = Featurizer(0, 78, 2, extra=True, habits=True), Featurizer(0, 78, 2, extra=True, habits=True)
    for k, r in enumerate(big.rows):
        st = state_from_row(r, NAMES)
        fa.push(st)
        if k in (60, 150, 151):
            fb.reset()                     # the bot's resyncs: forget the frames, not the habits
        fb.push(st)
    ha, hb = fa.obs(3)[244:], fb.obs(3)[244:]
    check(np.array_equal(ha, hb) and fa.habits.match.getups == 3 and fa.habits.match.after[0] == 3,
          "Featurizer.reset leaves the habit counts be (play resyncs, the learner never does)",
          f"get-ups {fb.habits.match.getups}, after-block presses {fb.habits.match.after[0]}")

    # 8. layouts
    got = [layout_of(obs_size(78, e, h), 78) for e, h in ((True, False), (True, True), (False, False), (False, True))]
    bad = False
    try:
        layout_of(250, 78)
    except ValueError:
        bad = True
    check(got == [(True, False), (True, True), (False, False), (False, True)] and bad,
          "layout_of: 244 -> extra, 279 -> extra + habits, 185 / 220 without the extra block; 250 refused")

    # 9. widening and the narrow teacher
    import torch
    from mkx.r2d3 import R2Ensemble, Teacher, grow_inputs
    torch.manual_seed(0)
    small = R2Ensemble(2, 244, 78, 64, 2, 32).eval()
    w244 = small.export(0.02)
    w279 = grow_inputs(w244, 279)
    wide = R2Ensemble(2, 279, 78, 64, 2, 32).eval()
    for i, n in enumerate(wide.nets):
        n.load_arrays(w279, f"n{i}_")
    x = torch.rand(3, 25, 279)
    with torch.no_grad():
        qa, qb = small(x[..., :244]), wide(x)
    zero = all(np.all(w279[f"n{i}_w0"][:, 244:] == 0) for i in range(2))
    check(zero and float((qa - qb).abs().max()) < 1e-5 and grow_inputs(w279, 279) is w279,
          "grow_inputs: 279 inputs, zero weights on the habit block, the same values whatever its numbers",
          f"gap {float((qa - qb).abs().max()):.1e}")
    tmp = Path(tempfile.mkdtemp())
    np.savez(tmp / "t244.npz", **w244)
    np.savez(tmp / "t279.npz", **w279)
    t_narrow = Teacher(str(tmp / "t244.npz"), 279, 78, torch.device("cpu"))
    t_same = Teacher(str(tmp / "t244.npz"), 244, 78, torch.device("cpu"))
    q1, q2 = t_narrow.q_seq(x), t_same.q_seq(x[..., :244])
    check(t_narrow.n_in == 244 and torch.allclose(q1, q2, atol=0, rtol=0),
          "a 244-input teacher of a 279-input learner sees the first 244 inputs")

    # 10. play loads a 279-input file
    from mkx.policy import QPolicy
    pol = QPolicy.load(tmp / "t279.npz")
    check(getattr(pol, "recurrent", False) and pol.obs_size == 279, "play loads a 279-input file",
          f"{type(pol).__name__}, {pol.obs_size} inputs")

    # the recorded fights
    if a.runs:
        from mkx.dataset import RunLoader
        from mkx.actions import action_set
        picks = []
        for pat, k in (("*_online_*", a.n // 2), ("*_ham[1-3]_s1", a.n // 2)):
            rs = sorted(glob.glob(str(Path(a.runs) / ("1216_" + pat))))
            picks += [Path(r) for r in rs[-k:]]
        tot: dict[str, list] = {}
        for r in picks:
            meta = read_meta(r) or {}
            if not str(meta.get("me", "")).startswith("char_scorpion") or not (r / "chunk_0000.npz").exists():
                continue
            macros = [m.name for m in action_set(meta["me"], meta.get("variation"))]
            ld = RunLoader(r, macros, extra=True, habits=True)
            t = ld.poll()
            if t is None:
                continue
            h = ld.feat.habits
            mins = float(np.sum(t["frames"])) / 3600.0
            kind = "online" if "_online_" in r.name else "copies"
            m = h.match
            tot.setdefault(kind, []).append((mins, h.round_no, m.getups, m.jumpins, *m.after, m.attacks, m.throws,
                                             *m.heights, m.strings, m.string_hits, m.whiffs, m.punished))
            assert t["obs"].shape[1] == 279, t["obs"].shape
        cols = ("minutes", "refills", "get-ups", "jump-ins", "after: press", "throw", "jump", "wait", "attacks",
                "throws", "high", "mid", "low", "overhead", "strings", "in strings", "whiffs", "punished")
        for kind, rows_ in tot.items():
            v = np.array(rows_, dtype=float)
            per_min = v[:, 2:].sum(0) / max(v[:, 0].sum(), 1e-9)
            print(f"   {kind}: {len(v)} fights, {v[:, 0].sum():.1f} game minutes; per game minute: "
                  + ", ".join(f"{c} {x:.2f}" for c, x in zip(cols[2:], per_min)))
            print(f"      per fight: refills {v[:, 1].mean():.1f}; jump-ins on get-ups "
                  f"{v[:, 3].sum() / max(v[:, 2].sum(), 1):.0%}; after blocking "
                  + "/".join(f"{x / max(v[:, 4:8].sum(), 1):.0%}" for x in v[:, 4:8].sum(0))
                  + f"; throws among his moves {v[:, 9].sum() / max(v[:, 8].sum() + v[:, 9].sum(), 1):.0%}; "
                  f"attacks a string {v[:, 15].sum() / max(v[:, 14].sum(), 1):.2f}; whiffs punished "
                  f"{v[:, 17].sum() / max(v[:, 16].sum(), 1):.0%}")
        check(bool(tot), "recorded fights run through the habit block (279 inputs)",
              ", ".join(f"{k} {len(v)}" for k, v in tot.items()))

    # the learner end to end
    if a.runs and a.teacher:
        recent = [Path(a.runs) / s for s in sorted(os.listdir(a.runs))[-300:]]
        runs = sorted(p for p in recent if (p / "chunk_0000.npz").exists()
                      and (read_meta(p) or {}).get("me") == "char_scorpion_a"
                      and (read_meta(p) or {}).get("variation") == "Hellfire" and "_online_" not in p.name)[-6:]
        work = Path(tempfile.mkdtemp())
        (work / "runs").mkdir()
        for r in runs:
            shutil.copytree(r, work / "runs" / r.name)
        print(f"   {len(runs)} runs ({runs[0].name} .. {runs[-1].name}) in {work}", flush=True)

        def learner(tag: str, more: list[str], teacher: str):
            out = work / tag / "latest.npz"
            cmd = [sys.executable, "-m", "mkx.r2d3", "--runs", str(work / "runs"), "--out", str(out),
                   "--character", "char_scorpion_a", "--variation", "Hellfire", "--extra-features",
                   "--masked-targets", "--since", "1205_0902", "--online-since", "1205_0902", "--online-frac", "0",
                   "--demo-frac", "0", "--distill", teacher, "--distill-only", "50", "--distill-fade", "50",
                   "--distill-floor", "0.2", "--batch", "16", "--burn", "10", "--learn", "20", "--reuse", "1e9",
                   "--capacity", "100000", "--workers", "2", "--device", "cpu", "--settled", "0",
                   "--export-every", "1e9", "--hidden", "128", "--core", "64", "--lr", "1e-3", "--seed", "1"] + more
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3000)
            if r.returncode:
                print("\n".join((r.stdout + r.stderr).strip().splitlines()[-8:]))
            return r, out
        r0, out0 = learner("plain", ["--max-updates", "20"], a.teacher)
        r1, out1 = learner("habits", ["--habits", "--init", str(out0), "--max-updates", "60"], str(out0))
        ok = r0.returncode == 0 and r1.returncode == 0 and out1.exists()
        info = ""
        if ok:
            with np.load(out0) as w0, np.load(out1) as w1:
                ok = (w0["n0_w0"].shape[1] == 244 and w1["n0_w0"].shape[1] == 279
                      and int(w1["features"]) == VERSION_HABITS)
                moved = float(np.abs(w1["n0_w0"][:, 244:]).max())
                info = f"{w0['n0_w0'].shape[1]} -> {w1['n0_w0'].shape[1]} inputs, features {int(w1['features'])}, " \
                       f"habit weights up to {moved:.2e}"
                ok = ok and moved > 0
            logs = (r1.stdout + r1.stderr)
            ok = ok and "widened from 244 to 279" in logs
        check(ok, "the learner: --habits from a 244-input file (its teacher too) runs and writes a 279-input file "
                  "whose habit weights moved", info)
    print("FAILS", FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
