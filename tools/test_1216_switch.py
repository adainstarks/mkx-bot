"""12-16: the A/B switch file (mkx/ab.py ab_switch): v2r only. Checks that a run plays as dealt unless the file names its A/B and a net that is
there, that the switch clears the run's A/B fields and keeps the crossed factor, and that no problem with
the file ever stops the bot. Run: python tools/test_1216_switch.py"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.ab import SWITCH_FILE, ab_switch  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": got {got!r}, want {want!r}"))


def dealt(**kw):
    a = dict(ab="nets_far_1215", arm="h6m", ab_block="17:3", weights="weights/hellfire_h6m/ab_1216_0001.npz",
             ab_cross="far:on", ab_cross_block="18:2", far_jumpin="on")
    a.update(kw)
    return argparse.Namespace(**a)


tmp = Path(tempfile.mkdtemp())
try:
    (tmp / "weights" / "hellfire_v2r").mkdir(parents=True)
    v2r = "weights/hellfire_v2r/ab_1216_0001.npz"
    (tmp / v2r).write_bytes(b"x")
    sw = tmp / SWITCH_FILE

    a = dealt()
    check("no switch file: plays as dealt", (ab_switch(a, tmp), vars(a)), (None, vars(dealt())))

    sw.parent.mkdir(parents=True)
    sw.write_text(json.dumps({"ab": "other_ab", "weights": v2r}))
    a = dealt()
    check("a switch for another A/B: plays as dealt", (ab_switch(a, tmp), vars(a)), (None, vars(dealt())))

    sw.write_text(json.dumps({"ab": "nets_far_1215", "weights": "weights/hellfire_v2r/missing.npz"}))
    a = dealt()
    check("the switch's net is missing: plays as dealt", (ab_switch(a, tmp), vars(a)), (None, vars(dealt())))

    sw.write_text('{"ab": "nets_far_1215", "weights": ')
    a = dealt()
    check("a broken switch file: plays as dealt", (ab_switch(a, tmp), vars(a)), (None, vars(dealt())))

    sw.write_text(json.dumps({"ab": "nets_far_1215"}))
    a = dealt()
    check("a switch file without weights: plays as dealt", (ab_switch(a, tmp), vars(a)), (None, vars(dealt())))

    sw.write_text(json.dumps({"ab": "nets_far_1215", "weights": v2r, "since": "1216_0130"}))
    a = dealt(ab="", arm="", ab_block="")
    check("a run no A/B dealt: untouched", (ab_switch(a, tmp), vars(a)), (None, vars(dealt(ab="", arm="", ab_block=""))))

    for arm in ("h6m", "v2r"):
        a = dealt(arm=arm, weights=f"weights/hellfire_{arm}/ab_1216_0001.npz")
        got = ab_switch(a, tmp)
        check(f"switch on, dealt {arm}: plays v2r, the A/B fields cleared, the cross kept",
              (got, a.weights, a.ab, a.arm, a.ab_block, a.ab_cross, a.ab_cross_block, a.far_jumpin),
              ({"ab": "nets_far_1215", "arm": arm, "ab_block": "17:3",
                "weights_dealt": f"weights/hellfire_{arm}/ab_1216_0001.npz", "weights": v2r, "since": "1216_0130"},
               v2r, "", "", "", "far:on", "18:2", "on"))
        check(f"switch on, dealt {arm}: the net's name from the path is v2r",
              Path(a.weights).parent.name.removeprefix("hellfire_"), "v2r")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# 12-16 the live-args file (mkx/ab.py live_args)
from mkx.ab import LIVE_FILE, live_args  # noqa: E402
tmp = Path(tempfile.mkdtemp())
try:
    lf = tmp / LIVE_FILE
    on = argparse.Namespace(online=True, name="online_nf")
    check("live args: no file, none", live_args(on, tmp), [])
    lf.parent.mkdir(parents=True)
    lf.write_text(json.dumps({"name": "online_nf", "args": ["--fbc-b3", "0.36"], "since": "1216_0110"}))
    check("live args: the takeover's run name with --online gets them", live_args(on, tmp), ["--fbc-b3", "0.36"])
    check("live args: without --online (a copy), none",
          live_args(argparse.Namespace(online=False, name="online_nf"), tmp), [])
    check("live args: another run name, none", live_args(argparse.Namespace(online=True, name="b1"), tmp), [])
    lf.write_text('{"name": "online_nf", "args": ')
    check("live args: a broken file, none", live_args(on, tmp), [])
    lf.write_text(json.dumps({"name": "online_nf", "args": "--fbc-b3 0.36"}))
    check("live args: args not a list, none", live_args(on, tmp), [])
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not fails else f"{fails} FAILED")
raise SystemExit(1 if fails else 0)
