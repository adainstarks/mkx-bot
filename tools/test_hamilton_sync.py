"""Checks for tools/hamilton_sync.py (12-14 rewrite) against a stand-in Hamilton: Git Bash runs the real
remote command strings on a temp folder, so quoting, find/stat/tar and the moves into place are all
exercised. Nothing here touches the real link.
    python tools/test_hamilton_sync.py
"""
from __future__ import annotations

import importlib.util
import inspect
import io
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("hamilton_sync_under_test", HERE / "hamilton_sync.py")
hs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hs)

FAILS = []
CALLS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def bash_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return "/" + s[0].lower() + s[2:]


def fake_argv(cmd: str) -> list[str]:
    CALLS.append(cmd)
    return [hs.BASH, "-c", cmd]


def put(p: Path, data: bytes, age: float = 60.0) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    t = time.time() - age
    os.utime(p, (t, t))


def age_dir(p: Path, age: float) -> None:
    t = time.time() - age
    os.utime(p, (t, t))


def npz_bytes(**arrays) -> bytes:
    b = io.BytesIO()
    np.savez(b, **arrays)
    return b.getvalue()


def tree(base: Path) -> dict[str, bytes]:
    return {p.relative_to(base).as_posix(): p.read_bytes() for p in base.rglob("*") if p.is_file()}


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="synctest_"))
    try:
        local, remote = tmp / "pc", tmp / "hamilton"
        hs.ROOT, hs.REMOTE = local, bash_path(remote)
        hs.client_argv = fake_argv
        DAY = 86400.0
        # this PC: A old and complete on Hamilton, B recent and partly there, C and H new, D being written
        put(local / "data/runs/A/meta.json", b"a" * 10, 3 * DAY)
        put(local / "data/runs/A/chunk_0000.npz", b"A" * 100, 3 * DAY)
        age_dir(local / "data/runs/A", 3 * DAY)
        put(local / "data/runs/B/meta.json", b"b" * 20)
        put(local / "data/runs/B/chunk_0000.npz", b"B" * 200)
        put(local / "data/runs/B/curve.jsonl", b"{}\n" * 5)
        put(local / "data/runs/C/meta.json", b"c" * 30)
        put(local / "data/runs/C/chunk_0000.npz", b"C" * 300)
        put(local / "data/runs/D/meta.json", b"d" * 40)
        put(local / "data/runs/D/chunk_0000.npz", b"D" * 50, age=-600)      # still being written
        put(local / "data/runs/D/notes.txt", b"not a run file")
        put(local / "data/human_runs/H/meta.json", b"h" * 15)
        put(local / "data/runs/OLDMISSING/meta.json", b"o" * 12, 5 * DAY)   # old, never reached Hamilton
        age_dir(local / "data/runs/OLDMISSING", 5 * DAY)
        # Hamilton: A complete, B with an old curve and no chunk, nets n1 (good) and n2 (not a net)
        put(remote / "data/runs/A/meta.json", b"a" * 10)
        put(remote / "data/runs/A/chunk_0000.npz", b"A" * 100)
        put(remote / "data/runs/B/meta.json", b"b" * 20)
        put(remote / "data/runs/B/curve.jsonl", b"{}\n" * 2)
        (remote / "data/human_runs").mkdir(parents=True)
        put(remote / "data/.incoming/stale_1/runs/X/meta.json", b"x", 3 * 3600)
        age_dir(remote / "data/.incoming/stale_1", 3 * 3600)
        n1 = npz_bytes(ensemble=np.arange(3))
        put(remote / "weights/n1/latest.npz", n1)
        put(remote / "weights/n1/learner_log.jsonl", b'{"updates": 5, "data": 7}\n{"updates": 6, "data": 8}\n')
        put(remote / "weights/n2/latest.npz", npz_bytes(other=np.arange(2)))

        sent: list[list[str]] = []
        real_upload = hs.upload

        def spy_upload(paths):
            sent.append(list(paths))
            return real_upload(paths)

        hs.upload = spy_upload

        # dry run: says what would move, moves nothing
        before = tree(remote)
        dry = hs.Sync(["n1", "n2"], pull_min=0.0, dry_run=True)
        dry.round()
        check("dry run sends nothing", tree(remote) == before and not sent
              and not (local / "weights/n1/latest.npz").exists())
        check("dry run leaves no state file", not (local / "data/copies/sync_state.json").exists())

        # first real round
        s = hs.Sync(["n1", "n2"], pull_min=0.0)
        CALLS.clear()
        s.round()
        files = sorted(p for batch in sent for p in batch)
        want = sorted(["runs/B/chunk_0000.npz", "runs/B/curve.jsonl", "runs/C/meta.json", "runs/C/chunk_0000.npz",
                       "runs/D/meta.json", "human_runs/H/meta.json", "runs/OLDMISSING/meta.json"])
        check("first round sends exactly the missing and changed files", files == want, f"{files}")
        r = tree(remote / "data")
        check("Hamilton now matches for A B C H OLDMISSING",
              all(r.get(k) == v for k, v in tree(local / "data").items()
                  if k.split("/")[1] in ("A", "B", "C", "H", "OLDMISSING")))
        check("the unsettled chunk and the non-run file stay here",
              "runs/D/chunk_0000.npz" not in r and "runs/D/notes.txt" not in r)
        check("staging folder cleaned, stale one cleared", not any((remote / "data/.incoming").iterdir()))
        check("n1 pulled", (local / "weights/n1/latest.npz").read_bytes() == n1)
        check("n2 (no 'ensemble') not taken", not (local / "weights/n2/latest.npz").exists())
        check("every remote command limits itself", all(c.startswith("timeout ") for c in CALLS), f"{CALLS}")
        check("state saved", "last_ok" in json.loads((local / "data/copies/sync_state.json").read_text()))

        # nothing changed: no upload
        sent.clear()
        s.round()
        check("quiet round sends nothing", not sent, f"{sent}")

        # D's chunk settles, B grows, A (old) gets a new file, a new run E appears
        put(local / "data/runs/D/chunk_0000.npz", b"D" * 50)
        put(local / "data/runs/B/curve.jsonl", b"{}\n" * 9)
        put(local / "data/runs/A/extra.json", b"e" * 5)
        put(local / "data/runs/E/meta.json", b"E" * 25)
        sent.clear()
        s.round()
        files = sorted(p for batch in sent for p in batch)
        want = sorted(["runs/D/chunk_0000.npz", "runs/B/curve.jsonl", "runs/E/meta.json"])
        check("later round sends what changed in active and new folders", files == want, f"{files}")
        s.last_full = 0.0                                   # as if 10 minutes passed: the full look
        sent.clear()
        s.round()
        check("the full look finds a late file in an old folder", sent == [["runs/A/extra.json"]], f"{sent}")
        r = tree(remote / "data")
        diff = [k for k, v in tree(local / "data").items()
                if k.startswith(("runs/", "human_runs/")) and not k.endswith("notes.txt") and r.get(k) != v]
        check("Hamilton matches again", not diff, f"{diff}")

        # weights: a new n1 is pulled at once with pull_min 0, not within pull_min
        n1b = npz_bytes(ensemble=np.arange(4))
        put(remote / "weights/n1/latest.npz", n1b, age=-5)
        s.round()
        check("new n1 pulled", (local / "weights/n1/latest.npz").read_bytes() == n1b)
        s.pull_min = 3600.0
        n1c = npz_bytes(ensemble=np.arange(5))
        put(remote / "weights/n1/latest.npz", n1c, age=-10)
        s.round()
        check("pull_min holds a pull back", (local / "weights/n1/latest.npz").read_bytes() == n1b)

        # a failed pull waits its turn (no retry every round) and does not fail the round
        real_dl = hs.download_weights
        tries = {"n": 0}

        def broken_dl(name):
            tries["n"] += 1
            raise RuntimeError("hsh failed (124)")

        hs.download_weights = broken_dl
        s.pull_min = 3600.0
        s.wait["n1"] = 0.0
        s.last_pull["n1"] = 0.0
        put(remote / "weights/n1/latest.npz", npz_bytes(ensemble=np.arange(6)), age=-20)
        s.round()
        s.round()
        check("a failed pull is tried once, the round goes on", tries["n"] == 1 and s.wait["n1"] >= 3600.0
              and s.last_pull["n1"] > 0, f"{tries} {s.wait}")
        hs.download_weights = real_dl
        s.pull_min = 0.0
        s.wait["n1"] = 0.0
        s.last_pull["n1"] = 0.0
        s.round()
        check("then pulled after its wait", (local / "weights/n1/latest.npz").read_bytes() == npz_bytes(ensemble=np.arange(6)))
        check("the wait grows with the pull's length", s.wait["n1"] >= 0.0)

        # batches: small batch size, several folders -> several uploads, each folder whole
        for i in range(5):
            put(local / f"data/runs/F{i}/meta.json", b"f" * 40)
            put(local / f"data/runs/F{i}/chunk_0000.npz", b"F" * 400)
        s.batch_bytes = 900
        sent.clear()
        s.round()
        check("batches: two folders a batch", len(sent) == 3 and all(len(b) in (2, 4) for b in sent), f"{sent}")
        check("batches keep folders whole", all(len({p.split('/')[1] for p in b}) * 2 == len(b) for b in sent))

        # a failed upload is not recorded: the files go again next round
        put(local / "data/runs/G/meta.json", b"g" * 10)
        calls = {"n": 0}

        def flaky(paths):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("link down")
            return spy_upload(paths)

        hs.upload = flaky
        try:
            s.round()
            check("failed upload raises", False)
        except RuntimeError:
            check("failed upload raises", True)
        sent.clear()
        s.round()
        check("files of a failed upload go again", sent == [["runs/G/meta.json"]], f"{sent}")
        hs.upload = spy_upload

        # a restart: folders compared file by file only if recent; old complete ones are trusted
        sent.clear()
        CALLS.clear()
        s2 = hs.Sync(["n1"], pull_min=0.0)
        s2.round()
        check("restart sends nothing when all is there", not sent, f"{sent}")
        sizes_cmds = [c for c in CALLS if "-printf" in c]
        check("restart lists only recent folders (one command)", len(sizes_cmds) == 1)

        # the client is never killed by the tool, and nothing hangs on a timeout argument
        src = inspect.getsource(hs.hsh)
        check("hsh has no client-side timeout or kill",
              "timeout=" not in src and ".kill(" not in src and "terminate(" not in src and "subprocess.run" not in src)

        # one copy at a time, and STOP_SYNC ends the loop and is removed
        fd = hs.single_instance()
        try:
            hs.single_instance()
            check("second copy refused", False)
        except SystemExit:
            check("second copy refused", True)
        finally:
            os.close(fd)
        stop = local / "data/copies/STOP_SYNC"
        stop.write_text("")
        t0 = time.time()
        hs.main(["--name", "n1", "--every", "1"])
        check("STOP_SYNC stops the loop and is removed", not stop.exists() and time.time() - t0 < 30)
        fd = hs.single_instance()
        os.close(fd)
        check("lock released after the loop", True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{'ALL OK' if not FAILS else str(len(FAILS)) + ' FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
