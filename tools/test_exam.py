"""Checks for the per-matchup exam (12-07: tools/train_copies.py --exam-every,
tools/analysis/exam_report.py). No game needed: train_copies is only run on
its refusals, which stop before any copy is touched (and its --copies name a
process id that does not exist).

- the exam file: the real one loads (28 matchups); an empty list, no list, a
  clone entry and a missing file are refused
- an exam block's train.py command: the copy's own options, then the exam's
  (its run name, the frozen net, no exploration in one phase, the minutes),
  as train.py's own parser reads them
- train_copies refuses: no --exam-slots, a slot not in --copies, under one
  game minute per opponent, a bad exam file
- the exam timer: due 12 h after the newest frozen exam net of the run and
  slot (other runs, slots and files ignored), now when overdue or with
  --exam-now, 12 h from now with none, a December stamp read in January
- the report on recorded runs dressed as four exams of one net: one row per
  matchup with each exam's share, the total, no flag before the fourth exam,
  and a matchup whose last two exams average 20+ points under its first two
  flagged
- the report's --flags line and exit codes (2 flagged, 0 none, 1 no such net),
  which hamilton/exam_check.sh reads

    python tools/test_exam.py [--runs DIR]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, default=ROOT / "data" / "runs")
a = ap.parse_args()
PY = sys.executable
tmp = Path(tempfile.mkdtemp(prefix="exam_"))

import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("train_copies_tool", ROOT / "tools" / "train_copies.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)

try:
    # ---- the exam file
    opps = tc.load_exam(tc.EXAM_FILE)
    check("the real exam file: 28 matchups, all distinct", (len(opps), len(set(opps))), (28, 28))
    for what, d in {"empty list": {"opponents": []}, "no list": {"opponents": "char_kitana_a:2"},
                    "a clone": {"opponents": ["char_kitana_a:2@clone"]}}.items():
        (tmp / "bad.json").write_text(json.dumps(d))
        try:
            tc.load_exam(tmp / "bad.json")
            check(f"exam file refused: {what}", "loaded", "ValueError")
        except ValueError:
            check(f"exam file refused: {what}", "ValueError", "ValueError")
    try:
        tc.load_exam(tmp / "none.json")
        check("exam file refused: missing", "loaded", "OSError")
    except OSError:
        check("exam file refused: missing", "OSError", "OSError")

    # ---- the variation a jump loaded (12-07: the first exams' Cyber Sub-Zero, jumped to from
    # Triborg Sektor, kept Sektor and played Sektor twice)
    out_jump = ("{'fight_after': 0.94, 'dummy_ok': True, 'fighters': [['char_scorpion_a', 'trait_scorpion2', 0], "
                "['char_triborg_a', 'trait_triborg1', 0]], 'type': 1}")
    check("loaded_p2: P2 as a jump read it back; nothing when there is no result",
          (tc.loaded_p2(out_jump), tc.loaded_p2("timed out")), (("char_triborg_a", "trait_triborg1"), None))
    check("exam_trait: numbered specs (Tanya's DLC name kept); a named variation is not checked",
          (tc.exam_trait("char_triborg_a:4"), tc.exam_trait("char_tanyadlc_a:2"), tc.exam_trait("char_scorpion_a:Hellfire")),
          ("trait_triborg4", "trait_tanyadlc2", None))
    check("recorded_trait: Cyber Sub-Zero loads under another fighter's trait",
          (tc.recorded_trait("char_triborg_a", "trait_scorpion2"), tc.recorded_trait("char_triborg_a", "trait_triborg1"),
           tc.recorded_trait("char_kitana_a", "trait_kitana2")), ("trait_triborg4", "trait_triborg1", "trait_kitana2"))
    k4 = opps.index("char_triborg_a:4")
    check("the exam file: Cyber Sub-Zero comes after another fighter", (k4 > 0 and
          not opps[k4 - 1].startswith("char_triborg_a")), True)

    # run_exam on a stand-in game that keeps Sektor when Cyber Sub-Zero follows Triborg
    import threading
    import types
    names = ("ROOT", "SNAPS", "jump_opponent", "rebind", "say", "watch", "game_alive", "launcher_alive", "put")
    saved = {k: getattr(tc, k) for k in names}
    saved_popen, saved_sleep = tc.subprocess.Popen, tc.time.sleep
    try:
        root = tmp / "root"
        (root / "w").mkdir(parents=True)
        (root / "w" / "latest.npz").write_bytes(b"net")
        game, said, jumps = {"p2": ("char_scorpion_a", "trait_scorpion2"), "csz": True}, [], []

        def fake_jump(c, spec, diff, log):
            ch, _, n = spec.partition(":")
            jumps.append(spec)
            if ch == "char_triborg_a" and n == "4":
                trait = game["p2"][1] if game["csz"] else "trait_triborg1"   # as the game: P2 keeps its trait
            else:
                trait = tc.exam_trait(spec)
            game["p2"] = (ch, trait)
            c.last_jump = f"{{'fighters': [['char_scorpion_a', 'trait_scorpion2', 0], ['{ch}', '{trait}', 0]]}}"
            return True, True

        def fake_watch(c, p, stop, a):
            c.beat = {"played": a.exam_minutes * 3600}
            return "ok"

        tc.ROOT, tc.SNAPS = root, root / "snaps"
        tc.jump_opponent, tc.rebind, tc.watch = fake_jump, (lambda c, log, p2=False: True), fake_watch
        tc.say, tc.put = said.append, (lambda *x, **k: None)
        tc.game_alive = tc.launcher_alive = (lambda *x: True)
        tc.subprocess.Popen, tc.time.sleep = (lambda *x, **k: None), (lambda s: None)
        ns2 = argparse.Namespace(name="t", exam_minutes=3.0, difficulty=4, max_relaunches=40, slot_args=[], draw=20,
                                  speed=8.0)
        ex = ["char_kitana_a:2", "char_triborg_a:1", "char_triborg_a:4", "char_jason_a:1"]
        tc.run_exam(tc.Copy(4242, 2, True), ns2, ["--weights", "w/latest.npz"], threading.Event(), open(os.devnull, "w"), ex)
        check("run_exam: a wrong variation is a failed jump; the retry goes through another fighter and plays",
              (jumps, any("loaded char_triborg_a trait_triborg1 (try 1)" in x for x in said), said[-1].split(": ")[-1]),
              (["char_kitana_a:2", "char_triborg_a:1", "char_triborg_a:4", "char_kitana_a:2", "char_triborg_a:4",
                "char_jason_a:1"], True, "exam done in 0 min, 4 of 4 matchups"))
        game.update(p2=("char_scorpion_a", "trait_scorpion2"), csz=False)
        said.clear()
        tc.run_exam(tc.Copy(4242, 2, True), ns2, ["--weights", "w/latest.npz"], threading.Event(), open(os.devnull, "w"), ex)
        check("run_exam: a variation that never loads is left out, not played as another",
              said[-1].split(": ")[-1], "exam done in 0 min, 3 of 4 matchups; left out char_triborg_a:4")
    finally:
        for k, v in saved.items():
            setattr(tc, k, v)
        tc.subprocess.Popen, tc.time.sleep = saved_popen, saved_sleep

    # ---- the exam timer survives a restart (12-07: it counted from the controller's own start, and the
    # chained 8-hour runs restart it, so a 12-hour exam never came): due 12 h after the newest frozen exam net
    import inspect
    from datetime import datetime
    snaps = tmp / "net_snaps"
    snaps.mkdir()
    at = lambda *x: datetime(*x).timestamp()  # noqa: E731
    tn = argparse.Namespace(name="t", exam_every=12.0, exam_now=False, exam_slots="2")
    now = at(2026, 12, 7, 6, 44)
    check("exam timer: no exam yet -> 12 h from now", (tc.last_exam("t", 2, snaps, now),
          tc.exam_due(tn, 2, now, snaps) - now), (None, 12 * 3600.0))
    for f in ("exam_t_s2_1206_1800.npz", "exam_t_s2_1207_0559.npz",            # this run and slot: the newest counts
              "exam_t_o_s2_1207_0700.npz", "exam_tt_s2_1207_0700.npz",         # other runs
              "exam_t_s3_1207_0700.npz", "exam_t_s2_1207_0700.npz.part",       # another slot; not a frozen net
              "h6m_1207_0700.npz", "exam_t_s2_1207_07.npz"):                   # the trend snapshots; a bad stamp
        (snaps / f).write_bytes(b"net")
    check("exam timer: the newest exam of this run and slot only, 12 h after it",
          (tc.last_exam("t", 2, snaps, now) == at(2026, 12, 7, 5, 59), tc.exam_due(tn, 2, now, snaps) == at(2026, 12, 7, 17, 59)),
          (True, True))
    check("exam timer: the startup line", tc.exam_plan(tn, now, snaps), "slot 2 at 12-07 17:59 (12 h after its last, 12-07 05:59)")
    check("exam timer: overdue after a long stop -> now",
          tc.exam_plan(tn, at(2026, 12, 8, 7, 0), snaps), "slot 2 now (12 h after its last, 12-07 05:59)")
    check("exam timer: --exam-now -> now", (tc.exam_due(argparse.Namespace(**{**vars(tn), "exam_now": True}), 2, now, snaps)
                                             == now), True)
    (snaps / "exam_t_s2_1231_2300.npz").write_bytes(b"net")
    check("exam timer: a stamp from last year's December read in January",
          (tc.last_exam("t", 2, snaps, at(2027, 1, 1, 0, 30)) == at(2026, 12, 31, 23, 0),
           tc.last_exam("t", 2, snaps, now) == at(2026, 12, 7, 5, 59)), (True, True))
    check("exam timer: the copy loop starts from it", "next_exam = exam_due(a, c.slot)" in inspect.getsource(tc.run_copy), True)

    # ---- an exam block's command
    c = tc.Copy(4242, 2, True)
    ns = argparse.Namespace(name="winpp", slot_args=["2=--meter-match 6"])
    rest = ["--weights", "weights/hellfire_h6m/latest.npz", "--variation", "Hellfire", "--interrupt",
            "--eps", "0.15", "--sim-delay", "3"]
    cmd = tc.exam_cmd(c, ns, rest, "data/net_snaps/exam_winpp_s2_1207_0600.npz", 3.0, "VeryHard AI char_kitana_a:2")
    sys.argv = ["x"]
    import train  # noqa: E402
    g = train.parse_args(cmd[3:])
    check("exam block: its run name, the frozen net, no exploration, one phase of 3, 3 minutes",
          (g.name, g.weights, g.eps, g.explore_minutes, g.minutes),
          ("winpp_exam", "data/net_snaps/exam_winpp_s2_1207_0600.npz", 0.0, 3.0, 3.0))
    check("exam block: the copy's own options kept (variation, interrupt, delay, the slot's args)",
          (g.variation, g.interrupt, g.sim_delay, g.meter_match), ("Hellfire", True, 3, 6))
    check("exam block: the pid, slot, opponent note and heartbeat",
          (g.pid, g.slot, g.opponent, Path(g.beat).name), (4242, 2, "VeryHard AI char_kitana_a:2", "4242.beat"))

    # ---- train_copies refusals
    def run_tc(*args):
        r = subprocess.run([PY, str(ROOT / "tools" / "train_copies.py"), "--copies", "999999:2:cmd",
                            "999998:3:cmd", *args, "--", "--weights", "weights/hellfire_h6m/latest.npz"],
                           capture_output=True, text=True, timeout=120, cwd=ROOT)
        return r.returncode, r.stdout + r.stderr

    rc, out = run_tc("--exam-every", "12")
    check("refused: no --exam-slots", (rc != 0, "--exam-slots" in out), (True, True))
    rc, out = run_tc("--exam-every", "12", "--exam-slots", "2,5")
    check("refused: a slot not in --copies", (rc != 0, "name copies of this run" in out), (True, True))
    rc, out = run_tc("--exam-every", "12", "--exam-slots", "2", "--exam-minutes", "0.5")
    check("refused: under one game minute", (rc != 0, "1 or more" in out), (True, True))
    (tmp / "bad.json").write_text(json.dumps({"opponents": []}))
    rc, out = run_tc("--exam-every", "12", "--exam-slots", "2", "--exam-file", str(tmp / "bad.json"))
    check("refused: a bad exam file", (rc != 0, "--exam-file" in out), (True, True))

    # ---- the report on recorded runs dressed as four exams
    src = sorted(p.parent for p in a.runs.glob("1207_0[45]*_win*_s*/curve.jsonl"))
    by_opp = {}
    for p in src:
        m = json.loads((p / "meta.json").read_text())
        by_opp.setdefault(m.get("opp_char"), []).append(p)
    pairs = [(o, ps) for o, ps in by_opp.items() if len(ps) >= 4][:2]
    if len(pairs) < 2:
        print(f"skip the report checks: need two opponents with 4+ runs from 12-07 04:00-05:59 under {a.runs}")
    else:
        runs = tmp / "runs"
        stamps = ["1207_0600", "1207_1800", "1208_0600", "1208_1800"]
        for oi, (o, ps) in enumerate(pairs):
            for e, (stamp, p) in enumerate(zip(stamps, ps)):
                q = runs / f"{stamp[:4]}_{stamp[5:]}{oi:02d}_t_exam_s2"
                shutil.copytree(p, q)
                m = json.loads((q / "meta.json").read_text())
                m["weights"] = f"data/net_snaps/exam_t_s2_{stamp}.npz"
                (q / "meta.json").write_text(json.dumps(m))
                rows = [json.loads(x) for x in (q / "curve.jsonl").read_text().splitlines() if x.strip()]
                for r in rows:
                    r.update(eps=0, step=1000 * (e + 1), minutes=1.0, dealt_per_min=1.0, taken_per_min=1.0)
                    if oi == 0 and e > 1:      # the first opponent falls from 50% to 20% share in exams 3 and 4
                        r.update(dealt_per_min=0.25)
                (q / "curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        reader = str(ROOT / "tools" / "analysis" / "exam_report.py")

        def report(*args):
            r = subprocess.run([PY, reader, "--runs", str(runs), *args], capture_output=True, text=True, timeout=300)
            return r.returncode, r.stdout, r.stderr

        rc, out, err = report()
        lines = out.splitlines()
        head = [x for x in lines if x.startswith("exams of t_s2")]
        check("report: one net, its exams' steps", (rc, len(head), "1207_0600 1000" in (head or [""])[0]),
              (0, 1, True))
        cols = [x for x in lines if x.startswith("matchup")]
        check("report: four exam columns and the change", cols[0].split()[1:] if cols else err[-300:],
              stamps + ["change"])
        body = lines[lines.index(cols[0]) + 1:] if cols else []
        rows = [x for x in body if x and not x.startswith(("all matchups", "flagged"))]
        check("report: one row per matchup", len(rows), 2)
        flag = [x for x in lines if x.startswith("flagged")]
        check("report: the fallen matchup flagged, the other not", (len(flag), flag[0].count(",") if flag else -1,
                                                                    "none" in flag[0] if flag else True),
              (1, 0, False))
        check("report: the total line", any(x.startswith("all matchups") for x in lines), True)
        rc, out3, _ = report("--flags", "t_s2")
        check("report --flags: one line naming the flagged matchup, exit 2 (hamilton/exam_check.sh)",
              (rc, len(out3.splitlines()), out3.startswith("t_s2: 4 exam(s); flagged: "), "none" in out3, "," in out3),
              (2, 1, True, False, False))
        rc, _, err3 = report("--flags", "nope")
        check("report --flags: a net with no exams is an error (exit 1)", (rc, "no exams of nope" in err3), (1, True))
        for q in runs.glob("1208_18*"):              # back to three exams: nothing flagged yet
            shutil.rmtree(q)
        rc, out2, _ = report()
        check("report: no flag before the fourth exam", any("none yet (3 exam(s))" in x for x in out2.splitlines()),
              True)
        rc, out4, _ = report("--flags", "t_s2")
        check("report --flags: nothing flagged, exit 0", (rc, out4.strip()), (0, "t_s2: 3 exam(s); flagged: none"))

        # a matchup missing the first exam (12-07: Cyber Sub-Zero was not in it) is judged on the first two it
        # has: the first opponent loses its first exam and gets two more, at 50%, 50%, then 20%, 20%
        def restamp(q, stamp, dealt):
            m = json.loads((q / "meta.json").read_text())
            m["weights"] = f"data/net_snaps/exam_t_s2_{stamp}.npz"
            (q / "meta.json").write_text(json.dumps(m))
            rows = [json.loads(x) for x in (q / "curve.jsonl").read_text().splitlines() if x.strip()]
            for r in rows:
                r.update(dealt_per_min=dealt)
            (q / "curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

        shutil.rmtree(runs / "1207_060000_t_exam_s2")
        third = runs / "1208_060000_t_exam_s2"
        restamp(third, "1208_0600", 1.0)
        for stamp in ("1208_1800", "1209_0600"):
            q = runs / f"{stamp[:4]}_{stamp[5:]}00_t_exam_s2"
            shutil.copytree(third, q)
            restamp(q, stamp, 0.25)
        rc, out5, _ = report("--flags", "t_s2")
        check("report --flags: a matchup missing the first exam is judged on the first two it has",
              (rc, out5.startswith("t_s2: 5 exam(s); flagged: "), "," in out5), (2, True, False))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not fails else f"{fails} FAILED")
raise SystemExit(1 if fails else 0)
