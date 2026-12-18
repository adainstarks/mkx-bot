"""12-16 (docs/BOLT_ONS.md part 3): the learner's side head (--aux-weight), which learns to predict the next
decision's state for training only.

Checks:
1. aux_index takes the scalars, both fighters' blocks, his move and the bot's own move (127 inputs of 244 with the
   extra block and 78 moves), not the last-move one-hot or the opponent's name and variation.
2. The side head changes nothing in play: a net with it and one without, given the same weights, give the same Q
   (forward and forward_z), and their exported files have the same keys and arrays (the head is not exported).
3. The learner end to end on recorded runs (CPU, a small net): with --aux-weight it runs, logs the side head's
   losses, its file has the same keys as a run without it, and the head learns (its next-state error after 400
   updates is below its error over the first 40).

usage: python tools/test_1216_aux.py --runs DIR --teacher H6M.npz [--n 6]   (no game, no pads)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.dataset import read_meta  # noqa: E402
from mkx.features import N_EXTRA, N_MINE, N_MOVE, N_SCALAR, PER_FIGHTER, obs_size  # noqa: E402
from mkx.r2d3 import R2Ensemble, aux_index  # noqa: E402

FAILS = 0


def check(ok: bool, what: str, info: str = "") -> None:
    global FAILS
    print(("ok    " if ok else "FAIL  ") + what + (f"  ({info})" if info else ""), flush=True)
    FAILS += not ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()

    # 1. the layout
    A = 78
    idx = aux_index(A, True)
    base = N_SCALAR + 2 * PER_FIGHTER
    want = list(range(base)) + list(range(base + A, base + A + N_MOVE + N_MINE))
    check(idx == want and len(idx) == 127, "aux_index: scalars, both fighters, his move, the bot's move",
          f"{len(idx)} of {obs_size(A, True)} inputs")
    check(max(idx) < obs_size(A, True) - (N_EXTRA - N_MOVE - N_MINE), "it leaves out the opponent's name and variation")
    check(aux_index(A, False) == list(range(base)), "without the extra block: the scalars and both fighters")

    # 2. the play net is the same with the side head
    torch.manual_seed(0)
    obs = obs_size(A, True)
    plain = R2Ensemble(2, obs, A, 64, 2, 32).eval()
    side = R2Ensemble(2, obs, A, 64, 2, 32, aux_out=len(idx) + 2).eval()
    w = plain.export(0.02)
    for i, n in enumerate(side.nets):
        n.load_arrays(w, f"n{i}_")
    x = torch.rand(3, 25, obs)
    with torch.no_grad():
        q1 = plain(x)
        q2 = side(x)
        q3, z3 = side.forward_z(x)
    check(torch.equal(q1, q2) and torch.equal(q1, q3), "same weights: the same Q with and without the side head")
    check(tuple(z3.shape) == (2, 3, 25, 64), "forward_z gives the value head's input [nets, stretches, time, hidden]")
    w2 = side.export(0.02)
    same = set(w) == set(w2) and all(np.array_equal(w[k], w2[k]) for k in w)
    check(same, "its exported file has the same keys and arrays (the side head is not exported)",
          f"{len(w)} keys")

    # 3. the learner end to end
    recent = [Path(a.runs) / s for s in sorted(os.listdir(a.runs))[-300:]]       # the newest 300 by name
    runs = sorted(p for p in recent if (p / "chunk_0000.npz").exists()
                  and (read_meta(p) or {}).get("me") == "char_scorpion_a"
                  and (read_meta(p) or {}).get("variation") == "Hellfire" and "_online_" not in p.name)[-a.n:]
    work = Path(tempfile.mkdtemp())
    (work / "runs").mkdir()
    for r in runs:
        shutil.copytree(r, work / "runs" / r.name)
    print(f"   {len(runs)} runs ({runs[0].name} .. {runs[-1].name}) in {work}", flush=True)

    def learner(tag: str, extra: list[str]):
        out = work / tag / "latest.npz"
        cmd = [sys.executable, "-m", "mkx.r2d3", "--runs", str(work / "runs"), "--out", str(out),
               "--character", "char_scorpion_a", "--variation", "Hellfire", "--extra-features", "--masked-targets",
               "--since", "1205_0902", "--online-since", "1205_0902", "--online-frac", "0", "--demo-frac", "0",
               "--distill", a.teacher, "--distill-only", "50", "--distill-fade", "50", "--distill-floor", "0.2",
               "--batch", "16", "--burn", "10", "--learn", "20", "--reuse", "1e9", "--capacity", "100000",
               "--workers", "2", "--device", "cpu", "--settled", "0", "--export-every", "1e9",
               "--hidden", "128", "--core", "64", "--lr", "1e-3", "--seed", "1"] + extra
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3000)
        rows = [json.loads(l) for l in (work / tag / "learner_log.jsonl").read_text().splitlines()] \
            if (work / tag / "learner_log.jsonl").exists() else []
        if r.returncode:
            print("\n".join((r.stdout + r.stderr).strip().splitlines()[-8:]))
        return r, out, rows

    r0, out0, _ = learner("plain", ["--max-updates", "60"])
    check(r0.returncode == 0 and out0.exists(), "without the side head: the learner runs and writes a file")
    r1, out1, rows1 = learner("side40", ["--aux-weight", "1", "--aux-ramp", "1", "--max-updates", "40"])
    r2, out2, rows2 = learner("side400", ["--aux-weight", "1", "--aux-ramp", "1", "--max-updates", "400"])
    check(r1.returncode == 0 and r2.returncode == 0 and out2.exists(), "with --aux-weight 1: the learner runs")
    last1 = rows1[-1] if rows1 else {}
    last2 = rows2[-1] if rows2 else {}
    check("aux_obs" in last2 and "aux_lat" in last2 and "lambda_aux" in last2,
          "its log has the side head's losses and weight",
          ", ".join(f"{k} {last2.get(k)}" for k in ("aux_lat", "aux_obs", "lambda_aux")))
    if out0.exists() and out2.exists():
        with np.load(out0) as f0, np.load(out2) as f2:
            check(set(f0.files) == set(f2.files) and all(f0[k].shape == f2[k].shape for k in f0.files),
                  "its file has the same keys and shapes as the plain learner's", f"{len(f2.files)} keys")
    if "aux_obs" in last1 and "aux_obs" in last2:
        check(last2["aux_obs"] < last1["aux_obs"] and last2["aux_lat"] < last1["aux_lat"],
              "the side head learns: lower errors after 400 updates than over the first 40",
              f"next inputs {last1['aux_obs']:.4f} -> {last2['aux_obs']:.4f}, "
              f"encoding {last1['aux_lat']:.4f} -> {last2['aux_lat']:.4f}")
    shutil.rmtree(work, ignore_errors=True)
    print("FAILS", FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
