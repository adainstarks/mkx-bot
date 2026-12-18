"""12-17 (docs/BOLT_ONS.md part 7): residual blocks on the value head's input (mkx/r2d3.py --res-blocks) and AdamW
weight decay (--weight-decay).

Checks:
1. A net grown with blocks from a file without them gives that file's values exactly (the new blocks are no-ops).
2. File format: a net without blocks exports as before (n0_tw, no block keys); with blocks the join is n0_rtw, so
   play code from before the blocks cannot load the file (its n0_tw is missing) rather than play it without them.
3. Play side (mkx/policy.py, plain and fused) equals the learner's nets on a fight's worth of decisions, with
   trained-looking blocks, for one value a move and for value histograms; the blocks change the values.
4. Loading: a file with more blocks than the net is refused; a net with more blocks than the file gives the file's
   values (its extra blocks start as no-ops); the teacher (the pull) builds a file's blocks.
5. make_optimizer: Adam without weight decay; with it AdamW, the decay on the weight matrices but not the memory
   core's, the biases or the LayerNorms.
6. With --runs: the learner end to end on recorded runs (CPU, a small net). Grown from a plain file with
   --res-blocks 2 at learning rate 0, its file plays exactly as the plain file; with --res-blocks 2 --weight-decay
   0.01 it runs, says so, its blocks learn (no longer zero) and its file plays the same in torch and numpy.

usage: python tools/test_1217_res.py [--runs DIR --teacher H6M.npz [--n 6]]   (no game, no pads)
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
from mkx.policy import FusedRecurrentQPolicy, RecurrentQPolicy  # noqa: E402
from mkx.r2d3 import R2Ensemble, Teacher, make_optimizer, res_count  # noqa: E402

FAILS = 0
OBS, A, HID, CORE = 60, 12, 48, 24


def check(ok: bool, what: str, info: str = "") -> None:
    global FAILS
    print(("ok    " if ok else "FAIL  ") + what + (f"  ({info})" if info else ""), flush=True)
    FAILS += not ok


def shake(ens: R2Ensemble, seed: int) -> None:
    """Blocks that look trained: every block's weights moved off their start."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n in ens.nets:
            for blk in n.res:
                blk.fc2.weight.copy_(torch.randn(blk.fc2.weight.shape, generator=g) * 0.08)
                blk.fc2.bias.copy_(torch.randn(blk.fc2.bias.shape, generator=g) * 0.05)
                blk.norm.weight.add_(torch.randn(blk.norm.weight.shape, generator=g) * 0.1)
                blk.norm.bias.add_(torch.randn(blk.norm.bias.shape, generator=g) * 0.1)


def play_q(w: dict, x: np.ndarray, fused: bool) -> np.ndarray:
    """The play side's values over one stretch of decisions [T, obs] -> [T, A]."""
    pol = (FusedRecurrentQPolicy if fused else RecurrentQPolicy)(w)
    pol.reset()
    return np.stack([pol.advance(o) for o in x])


def torch_q(ens: R2Ensemble, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return ens(torch.from_numpy(x)[None]).mean(dim=0)[0].numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="")
    ap.add_argument("--teacher", default="")
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    x = rng.random((30, OBS), dtype=np.float32)
    xt = torch.from_numpy(rng.random((3, 25, OBS), dtype=np.float32))

    # 1. grown from a file without blocks: the same values
    plain = R2Ensemble(2, OBS, A, HID, 2, CORE).eval()
    w = plain.export(0.02)
    grown = R2Ensemble(2, OBS, A, HID, 2, CORE, res_blocks=2).eval()
    for i, n in enumerate(grown.nets):
        n.load_arrays(w, f"n{i}_")
    with torch.no_grad():
        q0, z0 = plain.forward_z(xt)
        q1, z1 = grown.forward_z(xt)
    check(torch.equal(q0, q1) and torch.equal(z0, z1), "grown with 2 blocks from a file without them: the same Q and "
          "value-head input, exactly")

    # 2. the file format
    wg = grown.export(0.02)
    blocks = sorted(k for k in wg if k.startswith("n0_r") and k != "n0_rtw")
    check("n0_tw" in w and res_count(w, "n0_") == 0 and not any(k.startswith("n0_r") for k in w),
          "without blocks the file is as before (n0_tw, no block keys)")
    check("n0_rtw" in wg and "n0_tw" not in wg and res_count(wg, "n0_") == 2 and res_count(wg, "n1_") == 2,
          "with blocks the join is n0_rtw: play code from before them finds no n0_tw and cannot load it",
          f"block keys {blocks}")
    check(all(wg[f"n{i}_r{j}w1"].shape == (HID, HID) and wg[f"n{i}_r{j}g"].shape == (HID,)
              and not wg[f"n{i}_r{j}w2"].any() and not wg[f"n{i}_r{j}b2"].any() for i in range(2) for j in range(2)),
          "each block: LayerNorm, two layers of the hidden width; a new block's output layer is zero")
    check(np.array_equal(wg["n0_rtw"], w["n0_tw"]), "the join's weights are the same arrays under the new key")
    newer = dict(wg, n1_f0=np.zeros(3, np.float32))
    try:
        RecurrentQPolicy(newer)
        stopped = ""
    except ValueError as e:
        stopped = str(e)
    check(stopped.startswith("n1_f0"), "a key the play code does not know (a newer part's) stops the load",
          stopped[:90])

    # 3. the play side with trained-looking blocks, scalar and histogram heads
    for bins in (0, 11):
        ens = R2Ensemble(2, OBS, A, HID, 2, CORE, hl_bins=bins, q_max=15.0, hl_sigma=1.0, res_blocks=2).eval()
        shake(ens, 7 + bins)
        we = ens.export(0.02)
        tq = torch_q(ens, x)
        kind = f"{bins}-bin histograms" if bins else "one value a move"
        for fused in (False, True):
            pq = play_q(we, x, fused)
            err = float(np.abs(pq - tq).max())
            check(err < 2e-4, f"play side ({'fused' if fused else 'plain'}, {kind}) = the learner's nets over 30 "
                  f"decisions", f"largest gap {err:.2e}")
        bare = {k: v for k, v in we.items() if not (k[0] == "n" and "_r" in k and k.split("_", 1)[1][:2] != "rt")}
        for i in range(2):
            bare[f"n{i}_tw"] = bare.pop(f"n{i}_rtw")
        gap = float(np.abs(play_q(bare, x, False) - tq).max())
        check(gap > 1e-3, f"the blocks change the values ({kind})", f"without them off by up to {gap:.3f}")

    # 4. loading rules and the teacher
    two = R2Ensemble(2, OBS, A, HID, 2, CORE, res_blocks=2).eval()
    shake(two, 3)
    w2 = two.export(0.02)
    one = R2Ensemble(2, OBS, A, HID, 2, CORE, res_blocks=1)
    try:
        one.nets[0].load_arrays(w2, "n0_")
        refused = False
    except SystemExit as e:
        refused, why = True, str(e)
    check(refused, "a file with 2 blocks into a net with 1: refused", why if refused else "loaded")
    three = R2Ensemble(2, OBS, A, HID, 2, CORE, res_blocks=3).eval()
    for i, n in enumerate(three.nets):
        n.load_arrays(w2, f"n{i}_")
    with torch.no_grad():
        check(torch.equal(two(xt), three(xt)), "a file with 2 blocks into a net with 3: the file's values (the third "
              "starts as a no-op)")
    tmp = Path(tempfile.mkdtemp())
    np.savez(tmp / "two.npz", **w2)
    t = Teacher(str(tmp / "two.npz"), OBS, A, torch.device("cpu"))
    with torch.no_grad():
        gap = float((t.q_seq(xt) - two(xt).mean(dim=0)).abs().max())
    check(t.recurrent and len(t.ens.nets[0].res) == 2 and gap < 1e-6, "the teacher builds the file's 2 blocks and "
          "gives its values", f"gap {gap:.1e}")
    shutil.rmtree(tmp, ignore_errors=True)

    # 5. the optimizer
    side = R2Ensemble(2, OBS, A, HID, 2, CORE, res_blocks=2, aux_out=5)
    o0 = make_optimizer(side, 1e-4, 0.0)
    check(type(o0) is torch.optim.Adam and len(o0.param_groups) == 1, "no weight decay: Adam, one group (as before)")
    o1 = make_optimizer(side, 1e-4, 0.01)
    names = {id(p): nm for nm, p in side.named_parameters()}
    dims = {nm: p.dim() for nm, p in side.named_parameters()}
    dec = [names[id(p)] for p in o1.param_groups[0]["params"]]
    rest = [names[id(p)] for p in o1.param_groups[1]["params"]]
    want = sorted(nm for nm, p in side.named_parameters() if p.dim() >= 2 and ".gru." not in nm)
    check(type(o1) is torch.optim.AdamW and o1.param_groups[0]["weight_decay"] == 0.01
          and o1.param_groups[1]["weight_decay"] == 0.0, "weight decay 0.01: AdamW, decay 0.01 / 0")
    check(sorted(dec) == want and len(dec) + len(rest) == len(names)
          and all(".gru." in nm or dims[nm] < 2 for nm in rest)
          and any(".gru.weight" in nm for nm in rest) and any(".res.0.fc1.weight" in nm for nm in dec),
          "decayed: every weight matrix but the memory core's; not decayed: the core, biases, LayerNorms",
          f"{len(dec)} decayed, {len(rest)} not")

    # 6. the learner end to end
    if not a.runs:
        print("FAILS", FAILS)
        sys.exit(1 if FAILS else 0)
    recent = [Path(a.runs) / s for s in sorted(os.listdir(a.runs))[-300:]]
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
               "--hidden", "128", "--core", "64", "--seed", "1"] + extra
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3000)
        if r.returncode:
            print("\n".join((r.stdout + r.stderr).strip().splitlines()[-8:]))
        return r, out

    r0, out0 = learner("plain", ["--lr", "1e-3", "--max-updates", "60"])
    check(r0.returncode == 0 and out0.exists(), "without blocks: the learner runs and writes a file")
    if not out0.exists():
        print("FAILS", FAILS)
        sys.exit(1)
    with np.load(out0) as f:
        wp = {k: f[k] for k in f.files}
    check("n0_tw" in wp and res_count(wp, "n0_") == 0, "its file is as before (n0_tw, no blocks)")
    rg, outg = learner("grow", ["--init", str(out0), "--res-blocks", "2", "--lr", "0", "--max-updates", "1"])
    check(rg.returncode == 0 and outg.exists() and "2 residual blocks" in rg.stdout,
          "grown from it with --res-blocks 2 (learning rate 0): runs, says '2 residual blocks'")
    if outg.exists():
        with np.load(outg) as f:
            wgr = {k: f[k] for k in f.files}
        obs = int(wp["n0_w0"].shape[1])
        xs = np.random.default_rng(5).random((40, obs), dtype=np.float32)
        gap = float(np.abs(play_q(wgr, xs, False) - play_q(wp, xs, False)).max())
        check(res_count(wgr, "n0_") == 2 and "n0_rtw" in wgr and gap == 0.0,
              "its file has the 2 blocks and plays exactly as the plain file", f"largest gap {gap:.1e}")
    rr, outr = learner("res", ["--lr", "1e-3", "--res-blocks", "2", "--weight-decay", "0.01", "--max-updates", "200"])
    check(rr.returncode == 0 and outr.exists() and "2 residual blocks, weight decay 0.01" in rr.stdout,
          "with --res-blocks 2 --weight-decay 0.01: runs and says so")
    if outr.exists():
        with np.load(outr) as f:
            wr = {k: f[k] for k in f.files}
        moved = max(float(np.abs(wr[f"n{i}_r{j}w2"]).max()) for i in range(2) for j in range(2))
        check(moved > 0, "its blocks learn (their output layers are no longer zero)", f"largest weight {moved:.2e}")
        obs = int(wr["n0_w0"].shape[1])
        ens = R2Ensemble(int(wr["ensemble"]), obs, int(wr["n0_wa"].shape[0]), int(wr["hidden"]), 2, int(wr["core"]),
                         res_blocks=2).eval()
        for i, n in enumerate(ens.nets):
            n.load_arrays(wr, f"n{i}_")
        xs = np.random.default_rng(6).random((40, obs), dtype=np.float32)
        tq = torch_q(ens, xs)
        for fused in (False, True):
            err = float(np.abs(play_q(wr, xs, fused) - tq).max())
            check(err < 2e-4, f"its file plays the same in numpy ({'fused' if fused else 'plain'}) as in torch",
                  f"largest gap {err:.2e}")
    for tag, rres in (("plain", r0), ("grow", rg), ("res", rr)):
        line = next((ln for ln in rres.stdout.splitlines() if ln.startswith("r2d3: on ")), "")
        print(f"   {tag}: {line[:200]}")
    shutil.rmtree(work, ignore_errors=True)
    print("FAILS", FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
