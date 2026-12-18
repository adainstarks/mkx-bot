"""Checks for the 12-07 online A/B (mkx/ab.py, tools/takeover.py --ab, train.py
--ab / --arm, tools/analysis/online_fights.py --ab). No game needed: the
takeover is only run on its refusals, which stop before it looks for the game
(and it is given a process id that does not exist, in case one did not).

- A/B files: a good one loads in order; malformed ones are refused
- the weights an arm picks (the last --weights, as argparse reads it)
- the block order: every block holds each arm once, the counts are level
  after every finished block, the same seed gives the same order, the first
  arm of a block varies, and a fight that did not count keeps the same arm
- the network check: real files pass, a missing file, a cut-off file, a
  shape this bot cannot play and a different shape are named
- with_weights: every --weights value replaced, one added if none
- snapshot_arms (in a temporary folder): an arm on a latest.npz gets a copy
  taken now and plays it, other files are left alone, a second call with the
  same stamp does not overwrite the copy
- which finished fights count (not exit 3 or 5, not under 20 s)
- the bot's command: without --ab exactly the old one; with an arm, its
  weights, --ab / --arm and its options before the extra ones
- the takeover refuses: a malformed file, a missing network, --weights after --
- 12-09 the crossed factor: the file's "cross" loads or is refused (bad name,
  no options, options it may not set, an arm setting its option), the real
  A/B files load, every arm's fights come in shuffled off / on pairs with its
  own order, the options are recorded and added only when on, after the
  arm's and before the extra ones; the takeover refuses its option and
  --ab-cross after --; train.py parses --ab-cross / --ab-cross-block
- train.py --ab / --arm parse (default empty: nothing new in meta.json)
- the reader on an A/A split of real online runs (every second run "a", the
  rest "b"): only that A/B's runs, one row per arm with the right counts, the
  difference rows, no verdict under --min-runs, the verdict line with low
  minimums; without --ab its output is byte for byte what it was; an arm's
  two runs in one block count as one

    python tools/test_ab.py [--runs DIR]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.ab import (ArmCycle, bootstrap_ci, bootstrap_diff, check_weights, cross_cycles,  # noqa: E402
                    load_arms, load_cross, ratio, snapshot_arms, weights_of, with_weights)
from mkx.policy import QPolicy  # noqa: E402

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
tmp = Path(tempfile.mkdtemp(prefix="ab_"))


def write(name, d):
    p = tmp / name
    p.write_text(json.dumps(d))
    return p


try:
    # ---- A/B files
    W1, W2 = "weights/hellfire_h5/latest.npz", "weights/hellfire_h6m/latest.npz"
    good = write("good.json", {"name": "t1", "arms": [{"arm": "x", "args": ["--weights", W1]},
                                                      {"arm": "y", "args": ["--weights", W2, "--eps", "0"]}]})
    name, arms = load_arms(good)
    check("good file: name and arms in order", (name, [k for k, _ in arms]), ("t1", ["x", "y"]))
    check("good file: an arm's options as given", arms[1][1], ["--weights", W2, "--eps", "0"])
    bad = {"one arm": {"name": "t", "arms": [{"arm": "x"}]},
           "label twice": {"name": "t", "arms": [{"arm": "x"}, {"arm": "x"}]},
           "label with a space": {"name": "t", "arms": [{"arm": "x y"}, {"arm": "z"}]},
           "options not strings": {"name": "t", "arms": [{"arm": "x", "args": [1]}, {"arm": "z"}]},
           "an arm sets --name": {"name": "t", "arms": [{"arm": "x", "args": ["--name", "q"]}, {"arm": "z"}]},
           "an arm sets --arm": {"name": "t", "arms": [{"arm": "x", "args": ["--arm", "q"]}, {"arm": "z"}]},
           "no name": {"arms": [{"arm": "x"}, {"arm": "z"}]}}
    for what, d in bad.items():
        try:
            load_arms(write("bad.json", d))
            check(f"refused: {what}", "loaded", "ValueError")
        except ValueError:
            check(f"refused: {what}", "ValueError", "ValueError")

    # ---- weights_of
    check("weights_of: none given", weights_of(["--eps", "0"], "D"), "D")
    check("weights_of: the last one", weights_of(["--weights", "a", "--weights", "b"], "D"), "b")
    check("weights_of: --weights=", weights_of(["--weights=c"], "D"), "c")

    # ---- block order
    def run(labels, seed, n):
        c, seq, level = ArmCycle(labels, seed), [], True
        for i in range(n):
            seq.append(c.current())
            c.advance()
            if (i + 1) % len(labels) == 0 and len(set(c.counted.values())) != 1:
                level = False
        return seq, level, c

    seq, level, c = run(["a", "b"], 7, 200)
    check("2 arms: counts level after every block", level, True)
    check("2 arms: 100 each after 200", c.counted, {"a": 100, "b": 100})
    check("2 arms: every block holds both", all(sorted(seq[i:i + 2]) == ["a", "b"] for i in range(0, 200, 2)), True)
    check("2 arms: both arms open blocks", sorted({seq[i] for i in range(0, 200, 2)}), ["a", "b"])
    check("same seed, same order", run(["a", "b"], 7, 200)[0] == seq, True)
    check("another seed, another order", run(["a", "b"], 8, 200)[0] != seq, True)
    seq3, level3, c3 = run(["a", "b", "c"], 3, 300)
    check("3 arms: counts level after every block", (level3, c3.counted), (True, {"a": 100, "b": 100, "c": 100}))
    c = ArmCycle(["a", "b"], 11)
    first = c.current()
    check("no advance (a fight that did not count): same arm", [c.current() for _ in range(5)], [first] * 5)
    c.advance()
    check("after advance: the other arm of the block", c.current() != first, True)

    # ---- network check
    check("real networks pass", check_weights([str(ROOT / W1), str(ROOT / W2)]), [])
    miss = check_weights([str(ROOT / W1), str(tmp / "nope.npz")])
    check("a missing network is named", (len(miss), "missing" in miss[0] and "nope.npz" in miss[0]), (1, True))
    with np.load(ROOT / W1) as z:
        d = {k: z[k] for k in z.files}
    d["n0_w0"] = np.concatenate([d["n0_w0"], np.zeros((d["n0_w0"].shape[0], 3), d["n0_w0"].dtype)], axis=1)
    np.savez(tmp / "wide.npz", **d)
    sh = check_weights([str(ROOT / W1), str(tmp / "wide.npz")])
    check("a different shape is named", (len(sh), "differ in shape" in (sh or [""])[0]), (1, True))
    raw = (ROOT / W1).read_bytes()
    (tmp / "cut.npz").write_bytes(raw[:len(raw) // 2])            # a copy cut off half way
    cut = check_weights([str(ROOT / W1), str(tmp / "cut.npz")])
    check("a cut-off file is named", (len(cut), "does not load" in (cut or [""])[0]), (1, True))
    pol = QPolicy.load(ROOT / W1)
    # 12-18: the launcher's shapes (mkx.ab.bot_fits): plain, extra, and the habit layouts (279 with 78 moves)
    from mkx.ab import bot_fits
    bf = bot_fits(78)
    check("the launcher plays the 185 / 244 / 279-input layouts", {(185, 78), (244, 78), (279, 78)} <= bf and len(bf) == 4,
          True)
    tsrc = (ROOT / "tools" / "takeover.py").read_text(encoding="utf-8")
    check("the launcher's net check uses bot_fits", "fits = bot_fits(n_moves)" in tsrc, True)
    fits = {(pol.obs_size, pol.n_actions)}
    check("a network that fits this bot passes", check_weights([str(ROOT / W1)], fits), [])
    nf = check_weights([str(ROOT / W1), str(tmp / "wide.npz")], fits)
    check("a shape this bot cannot play is named",
          (len(nf), "does not fit this bot" in (nf or [""])[0] and "wide.npz" in (nf or [""])[0]), (1, True))

    # ---- with_weights, snapshot_arms
    check("with_weights: replaced", with_weights(["--eps", "0", "--weights", "a"], "z"), ["--eps", "0", "--weights", "z"])
    check("with_weights: --weights= replaced", with_weights(["--weights=a"], "z"), ["--weights=z"])
    check("with_weights: every one replaced", with_weights(["--weights", "a", "--weights", "b"], "z"),
          ["--weights", "z", "--weights", "z"])
    check("with_weights: added if none", with_weights(["--eps", "0"], "z"), ["--eps", "0", "--weights", "z"])
    root = tmp / "root"
    (root / "weights" / "x").mkdir(parents=True)
    (root / "weights" / "y").mkdir(parents=True)
    shutil.copy2(ROOT / W1, root / "weights" / "x" / "latest.npz")
    shutil.copy2(ROOT / W2, root / "weights" / "y" / "fixed.npz")
    sarms = {"a": ["--weights", "weights/x/latest.npz", "--eps", "0"], "b": ["--weights", "weights/y/fixed.npz"],
             "c": ["--eps", "0"]}
    out_arms, snaps = snapshot_arms(sarms, "weights/x/latest.npz", root, "t1")
    check("snapshot: the latest.npz arms play the copy, the others as given",
          (out_arms["a"], out_arms["b"], out_arms["c"]),
          (["--weights", "weights/x/ab_t1.npz", "--eps", "0"], ["--weights", "weights/y/fixed.npz"],
           ["--eps", "0", "--weights", "weights/x/ab_t1.npz"]))
    check("snapshot: copies named", snaps, {"a": "weights/x/ab_t1.npz", "c": "weights/x/ab_t1.npz"})
    copy = root / "weights" / "x" / "ab_t1.npz"
    check("snapshot: the copy is the latest.npz of the moment", copy.read_bytes() == raw, True)
    shutil.copy2(ROOT / W2, root / "weights" / "x" / "latest.npz")      # the learner moves on
    snapshot_arms(sarms, "weights/x/latest.npz", root, "t1")
    check("snapshot: the same stamp again does not overwrite the copy", copy.read_bytes() == raw, True)
    check("snapshot: the source left alone", (root / "weights" / "x" / "latest.npz").read_bytes()
          == (ROOT / W2).read_bytes(), True)

    # ---- which fights count, the bot's command
    import importlib.util
    spec = importlib.util.spec_from_file_location("takeover_tool", ROOT / "tools" / "takeover.py")
    tk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk)
    check("counted: a finished fight", tk.fight_counted(0, 300.0), True)
    check("counted: a crash after 25 s", tk.fight_counted(1, 25.0), True)
    check("not counted: wrong side (exit 3)", tk.fight_counted(3, 300.0), False)
    check("not counted: no network (exit 5)", tk.fight_counted(5, 300.0), False)
    check("not counted: sat out (exit 6)", tk.fight_counted(6, 300.0), False)
    _m = re.search(r"^SAT_OUT = (\d+)", (ROOT / "train.py").read_text(encoding="utf-8"), re.M)
    check("train.py's sit-out exit code is the one takeover skips", int(_m.group(1)) if _m else None, 6)
    check("not counted: under 20 s", tk.fight_counted(0, 10.0), False)
    ns = argparse.Namespace(slot=9, player=1, name="online_ab", weights="weights/hellfire_h4/end_1204.npz")
    old = [str(tk.BOT_PY), "-u", str(ROOT / "train.py"), "--pid", "42",
           "--slot", "9", "--takeover", "--online", "--player", "1",
           "--minutes", "600", "--name", "online_ab", "--weights", "weights/hellfire_h4/end_1204.npz",
           "--variation", "Hellfire", "--eps", "0", "--interrupt", "--press-guard",
           "--no-focus", "--proj-guard-until", "on", "--string-watch", "on",
           "--aa-aura", "on", "--jumpin-rule", "on"]
    check("no A/B: the old command (with the disc guard, the string watch and the jump-in package, 12-09)",
          tk.bot_cmd(42, ns, ns.weights, [], []), old)
    _off = tk.bot_cmd(42, ns, ns.weights, [], ["--proj-guard-until", "off"])
    check("the disc guard: '-- --proj-guard-until off' comes last, so it wins",
          _off[-10:], ["--proj-guard-until", "on", "--string-watch", "on",
                       "--aa-aura", "on", "--jumpin-rule", "on", "--proj-guard-until", "off"])
    _sw = tk.bot_cmd(42, ns, ns.weights, [], ["--string-watch", "off"])
    check("the string watch: '-- --string-watch off' comes last, so it wins",
          _sw[-8:], ["--string-watch", "on", "--aa-aura", "on", "--jumpin-rule", "on",
                     "--string-watch", "off"])
    _pp = tk.bot_cmd(42, ns, ns.weights, [], ["--predict-punish"])
    check("the predictive punish is held back (12-09 lab: its d2 whiffed after Tremor's d+4): "
          "not in the base command, '-- --predict-punish' adds it",
          ("--predict-punish" in tk.bot_cmd(42, ns, ns.weights, [], []), _pp[-1:]), (False, ["--predict-punish"]))
    _pk = tk.bot_cmd(42, ns, ns.weights, [], ["--aa-aura", "off", "--jumpin-rule", "off"])
    check("the jump-in package: '-- --aa-aura off --jumpin-rule off' comes last, so it wins",
          _pk[-8:], ["--aa-aura", "on", "--jumpin-rule", "on", "--aa-aura", "off", "--jumpin-rule", "off"])
    arm = ["--ab", "t1", "--arm", "y", "--weights", W2, "--eps", "0"]
    cmd = tk.bot_cmd(42, ns, weights_of(arm[4:], ns.weights), arm, ["--predict-punish"])
    i = cmd.index("--weights")
    check("arm: its weights in the base", cmd[i + 1], W2)
    check("arm: --ab / --arm and its options, then the extra ones", cmd[-9:], arm + ["--predict-punish"])
    check("arm: the weights argparse reads", weights_of(cmd, "?"), W2)
    check("arm options: the A/B, the arm, its block, then its own options",
          tk.arm_args("t1", "y", "7:3", ["--weights", W2]),
          ["--ab", "t1", "--arm", "y", "--ab-block", "7:3", "--weights", W2])

    # ---- the crossed factor (12-09): file, off / on pairs inside each arm, the options
    PS = ["--post-stun-guard", "on"]
    check("cross: none in the file", load_cross(good), None)
    gx = write("cross.json", {"name": "t1", "arms": [{"arm": "x", "args": ["--weights", W1]},
                                                     {"arm": "y", "args": ["--weights", W2]}],
                              "cross": {"name": "ps", "args": PS}})
    check("cross: its name and options", load_cross(gx), ("ps", PS))
    check("cross: the arms load as before", [k for k, _ in load_arms(gx)[1]], ["x", "y"])
    badx = {"no name": {"args": PS}, "a colon in the name": {"name": "p:s", "args": PS},
            "no options": {"name": "ps", "args": []}, "options not strings": {"name": "ps", "args": [1]},
            "it sets --weights": {"name": "ps", "args": ["--weights", W1]},
            "it sets --ab-cross": {"name": "ps", "args": ["--ab-cross=q"]}, "not an object": PS}
    for what, cx_ in badx.items():
        try:
            load_cross(write("badx.json", {"name": "t1", "arms": [{"arm": "x"}, {"arm": "y"}], "cross": cx_}))
            check(f"cross refused: {what}", "loaded", "ValueError")
        except ValueError:
            check(f"cross refused: {what}", "ValueError", "ValueError")
    try:
        load_cross(write("badx.json", {"name": "t1", "arms": [{"arm": "x", "args": ["--post-stun-guard", "off"]},
                                                              {"arm": "y"}], "cross": {"name": "ps", "args": PS}}))
        check("cross refused: an arm sets the factor's own option", "loaded", "ValueError")
    except ValueError:
        check("cross refused: an arm sets the factor's own option", "ValueError", "ValueError")
    for f in sorted((ROOT / "data" / "ab").glob("*.json")):
        if f.name.startswith("live_args"):          # the live-args file (mkx/ab.py live_args) and its retired copies
            continue
        load_arms(f), load_cross(f)                 # raises if a real A/B file is malformed
    check("the real A/B files load", True, True)

    def crossed(seed, n):
        main, cyc = ArmCycle(["h6m", "h6o", "mix"], seed), cross_cycles(["h6m", "h6o", "mix"], seed)
        seen = {k: [] for k in cyc}
        for _ in range(n):                          # as takeover: the arm's factor, then the arms
            arm_ = main.current()
            seen[arm_].append(cyc[arm_].current())
            cyc[arm_].advance()
            main.advance()
        return seen

    seen = crossed(12345, 600)
    check("cross: every arm's fights come in off / on pairs",
          all(sorted(v[i:i + 2]) == ["off", "on"] for v in seen.values() for i in range(0, len(v), 2)), True)
    check("cross: 100 on of 200 in every arm", {k: v.count("on") for k, v in seen.items()},
          {"h6m": 100, "h6o": 100, "mix": 100})
    check("cross: both states open pairs", {s for v in seen.values() for s in v[::2]}, {"off", "on"})
    check("cross: each arm its own order", len({tuple(v[:40]) for v in seen.values()}), 3)
    check("cross: same seed, same orders; another seed, others",
          (crossed(12345, 600) == seen, crossed(54321, 600) != seen), (True, True))
    check("arm options, cross on: recorded, its options last",
          tk.arm_args("t1", "y", "7:3", ["--weights", W2], ("ps", "on", "99:4", PS)),
          ["--ab", "t1", "--arm", "y", "--ab-block", "7:3", "--weights", W2,
           "--ab-cross", "ps:on", "--ab-cross-block", "99:4", *PS])
    check("arm options, cross off: recorded, no options",
          tk.arm_args("t1", "y", "7:3", ["--weights", W2], ("ps", "off", "99:4", PS)),
          ["--ab", "t1", "--arm", "y", "--ab-block", "7:3", "--weights", W2,
           "--ab-cross", "ps:off", "--ab-cross-block", "99:4"])
    _on = tk.bot_cmd(42, ns, W2, tk.arm_args("t1", "y", "7:3", ["--weights", W2], ("ps", "on", "99:4", PS)),
                     ["--predict-punish"])
    check("the bot's command, cross on: the factor's options after the arm's, before the extra ones",
          _on[-3:], PS + ["--predict-punish"])

    # ---- takeover refusals (stop before the game is looked for; --pid of no process)
    def takeover(*args):
        r = subprocess.run([PY, str(ROOT / "tools" / "takeover.py"), "--pid", "999999", "--slot", "77", *args],
                           capture_output=True, text=True, timeout=120, cwd=ROOT)
        return r.returncode, r.stdout + r.stderr

    copies_before = set((ROOT / "weights").glob("*/ab_*.npz"))
    rc, out = takeover("--ab", str(write("bad.json", {"name": "t", "arms": [{"arm": "x"}]})))
    check("takeover refuses a malformed file", (rc != 0, "at least two arms" in out), (True, True))
    rc, out = takeover("--ab", str(write("miss.json", {"name": "t", "arms": [
        {"arm": "x", "args": ["--weights", W1]}, {"arm": "y", "args": ["--weights", "weights/none/x.npz"]}]})))
    check("takeover refuses a missing network", (rc != 0, "not starting" in out and "x.npz" in out and "missing" in out),
          (True, True))
    rc, out = takeover("--ab", str(good), "--", "--weights", W1)
    check("takeover refuses --weights after --", (rc != 0, "drop --weights" in out), (True, True))
    rc, out = takeover("--ab", str(gx), "--", "--post-stun-guard", "off")
    check("takeover refuses the crossed factor's option after --", (rc != 0, "drop --post-stun-guard" in out),
          (True, True))
    rc, out = takeover("--ab", str(good), "--", "--ab-cross", "ps:on")
    check("takeover refuses --ab-cross after --", (rc != 0, "drop --ab-cross" in out), (True, True))
    stray = set((ROOT / "weights").glob("*/ab_*.npz")) - copies_before
    for p in stray:                                 # (an older takeover took its copies first)
        p.unlink()
    check("a refused start leaves no frozen copies behind", sorted(p.name for p in stray), [])

    # ---- train.py options
    r = subprocess.run([PY, "-c", "import sys; sys.argv=['x']; import train; "
                        "d=train.parse_args([]); g=train.parse_args(['--ab','t1','--arm','y','--ab-block','7:3']); "
                        "print(repr((d.ab, d.arm, d.ab_block, g.ab, g.arm, g.ab_block, train.NO_NETWORK)))"],
                       capture_output=True, text=True, timeout=120, cwd=ROOT)
    check("train.py: --ab / --arm / --ab-block, defaults empty, exit code 5",
          r.stdout.strip() or r.stderr.strip()[-300:], repr(("", "", "", "t1", "y", "7:3", 5)))
    r = subprocess.run([PY, "-c", "import sys; sys.argv=['x']; import train; "
                        "d=train.parse_args([]); g=train.parse_args(['--ab-cross','ps:on','--ab-cross-block','99:4',"
                        "'--post-stun-guard','on']); "
                        "print(repr((d.ab_cross, d.ab_cross_block, d.post_stun_guard, g.ab_cross, g.ab_cross_block, "
                        "g.post_stun_guard)))"],
                       capture_output=True, text=True, timeout=120, cwd=ROOT)
    r2 = subprocess.run([PY, "-c", "import sys; sys.argv=['x']; import train; "
                         "d=train.parse_args([]); g=train.parse_args(['--predict-punish']); "
                         "h=train.parse_args(['--predict-punish','--no-predict-punish']); "
                         "print(repr((d.predict_punish, d.no_predict_punish, g.predict_punish, g.no_predict_punish, "
                         "h.predict_punish and not h.no_predict_punish)))"],
                        capture_output=True, text=True, timeout=120, cwd=ROOT)
    check("train.py: --predict-punish / --no-predict-punish (12-09): the off switch wins",
          r2.stdout.strip() or r2.stderr.strip()[-300:], repr((False, False, True, False, False)))
    check("train.py: --ab-cross / --ab-cross-block (12-09), defaults empty",
          r.stdout.strip() or r.stderr.strip()[-300:], repr(("", "", "off", "ps:on", "99:4", "on")))

    # ---- bootstrap
    cols = {"x": np.array([1.0, 2, 3, 4, 5]), "n": np.ones(5)}
    v, lo, hi = bootstrap_ci(cols, lambda c: ratio(c["x"], c["n"]), n=2000, seed=1)
    check("bootstrap: value and an interval around it", (v, lo <= v <= hi, lo >= 1, hi <= 5), (3.0, True, True, True))
    check("bootstrap: the same seed, the same interval",
          bootstrap_ci(cols, lambda c: ratio(c["x"], c["n"]), n=2000, seed=1), (v, lo, hi))
    dv, dlo, dhi = bootstrap_diff(cols, cols, lambda c: ratio(c["x"], c["n"]), n=2000, seed=1)
    check("bootstrap: an arm against itself, 0 inside", (dv, dlo < 0 < dhi), (0.0, True))
    one = {"x": np.array([1.0]), "n": np.ones(1)}
    check("bootstrap: one run, no interval", np.isnan(bootstrap_ci(one, lambda c: ratio(c["x"], c["n"]))[1]), True)

    # ---- the reader on an A/A split of real online runs
    src = sorted(p.parent for p in a.runs.glob("*online*/meta.json") if p.parent.name[:11] >= "1205_0902")
    src = [p for p in src if any(p.glob("chunk_*.npz"))]
    if len(src) < 12:
        print(f"skip the reader checks: {len(src)} online runs since 1205_0902 under {a.runs}")
    else:
        runs = tmp / "runs"
        n_ab = {"a": 0, "b": 0}
        for k, p in enumerate(src):
            q = runs / p.name
            shutil.copytree(p, q)
            m = json.loads((q / "meta.json").read_text())
            if k % 10 == 9:
                m.update(ab="other", arm="z")         # another A/B's runs: left out
            else:
                arm_k = "a" if k % 2 == 0 else "b"
                m.update(ab="aa", arm=arm_k, ab_block=f"t:{k // 2}")
                n_ab[arm_k] += 1
            (q / "meta.json").write_text(json.dumps(m, indent=1))
        reader = str(ROOT / "tools" / "analysis" / "online_fights.py")

        def read(*args):
            r = subprocess.run([PY, reader, "--runs", str(runs), *args], capture_output=True, text=True,
                               timeout=600)
            return r.returncode, r.stdout, r.stderr

        def arm_rows(lines, head):
            """The arm table: arm -> its runs column, from the column line to the
            first blank. Only rows whose runs column is a number: a near-tie mixup
            line ('a          near-tie mixup 2.0: changed ...', printed under the
            table when a run has a mixup margin, as real 12-07 runs do) is not an
            arm row (12-08: on the live runs it had replaced both arms' counts)."""
            rows = {}
            for x in (lines[lines.index(head[0]) + 2:] if head else []):
                if not x.strip():
                    break
                f = x.split()
                if len(f) > 1 and f[1].isdigit():
                    rows[f[0]] = f[1]
            return rows

        rc, out, err = read("--ab", "aa", "--min-runs", "100000")   # 12-18: the online data passed the defaults (40 matches, 3 days)
        lines = out.splitlines()
        pl = [x for x in lines if x.startswith("b ") and "p = " in x]      # the randomization line
        head = [x for x in lines if x.startswith("A/B aa:")]
        check("reader --ab: runs", (rc, head[0].split(":")[1].split()[0] if head else err[-300:]),
              (0, str(n_ab["a"] + n_ab["b"])))
        rows = arm_rows(lines, head)
        check("reader --ab: one row per arm, runs counted", rows, {"a": str(n_ab["a"]), "b": str(n_ab["b"])})
        check("reader --ab: the other A/B left out", any(" z " in x for x in lines), False)
        check("reader --ab: difference rows", any(x.startswith("difference from a") for x in lines), True)
        check("reader --ab: by day and by opponent",
              (any("by day" in x for x in lines), any("by opponent" in x for x in lines)), (True, True))
        check("reader --ab: no verdict under --min-runs", any(x.startswith("no verdict yet") for x in lines), True)
        diff = [x for x in lines if x.startswith("b ") and "[" in x and "p = " not in x]
        print("     alternating split (b minus a):", diff[-1] if diff else "-")
        print("     its randomization line:", pl[0] if pl else "-")
        ps = [float(v) for v in re.findall(r"p = ([0-9.]+)", pl[0] if pl else "")]
        check("reader --ab: a randomization p per statistic, between 0 and 1",
              (len(ps), all(0 < v <= 1 for v in ps)), (2, True))
        rc, out2, _ = read("--ab", "aa", "--min-runs", "5", "--min-days", "1")
        check("reader --ab: verdict line with low minimums", any(x.startswith("enough matches to judge")
                                                                 for x in out2.splitlines()), True)
        rc, out3, _ = read("--aa", "20")
        aa = [x for x in out3.splitlines() if "interval leaves out zero" in x]
        check("reader --aa: both statistics checked", (rc, len(aa)), (0, 2))
        # without --ab: the same output as on the untouched runs
        rc_a, plain, _ = read("--since", "1205_0902")
        r = subprocess.run([PY, reader, "--runs", str(a.runs), "--since", "1205_0902"], capture_output=True,
                           text=True, timeout=600)
        same = plain == r.stdout if len(src) == len(sorted(p.parent for p in a.runs.glob("*online*/meta.json")
                                                         if p.parent.name[:11] >= "1205_0902")) else None
        if same is None:
            print("     (some online runs have no chunks yet: the plain comparison is skipped)")
        else:
            check("reader without --ab: byte for byte the same output", same, True)
        # a retried fight: run 3 (arm b, block t:1) moved into block t:0, which
        # already has run 1 of arm b: the two count as one
        mp = runs / src[3].name / "meta.json"
        m = json.loads(mp.read_text())
        m["ab_block"] = "t:0"
        mp.write_text(json.dumps(m, indent=1))
        rc, out4, _ = read("--ab", "aa")
        l4 = out4.splitlines()
        h4 = [x for x in l4 if x.startswith("A/B aa:")]
        rows4 = arm_rows(l4, h4)
        parts = h4[0].split(":", 1)[1].split(",") if h4 else ["-", "-"]
        n_all = n_ab["a"] + n_ab["b"]
        check("reader --ab: an arm's two runs in one block count once",
              (rc, parts[0].strip(), parts[1].split()[0], rows4),
              (0, f"{n_all} runs", str(n_all - 1), {"a": str(n_ab["a"]), "b": str(n_ab["b"] - 1)}))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not fails else f"{fails} FAILED")
raise SystemExit(1 if fails else 0)
