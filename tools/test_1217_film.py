"""12-17 (docs/BOLT_ONS.md part 8): matchup vectors (mkx/r2d3.py --matchup-film): a learned vector for each opponent
(character x variation, read from the extra block's one-hots) that scales and shifts every layer's LayerNorm output.

Checks:
1. A net grown with matchup vectors from a file without them gives that file's values exactly (the maps start at
   zero).
2. File format: the join is n0_mtw, so play code from before part 8 cannot load the file (no n0_tw or n0_rtw, and
   part 7's key check refuses me / fe / fz); film_at says where his one-hots are; the vectors' and maps' shapes;
   the play side gives such a file the plain file's values exactly.
3. Play side (mkx/policy.py, plain and fused) equals the learner's nets with trained-looking vectors and maps, for
   one value a move, histograms, and with residual blocks; the vectors change the values; a stretch whose opponent
   changes halfway matches torch (the play side's per-opponent cache follows him) and the opponent changes the values.
4. Loading: a file with vectors into a net without them, or of another width or place, is refused; the teacher
   builds them and gives the file's values; with weight decay the vectors and maps are decayed.
5. With --runs: on recorded decisions of several opponents his slot is one-hot, the same over a run and equal to his
   character x variation from the run's meta (film_offset agrees with the feature layout).
6. With --runs --teacher: the learner end to end (CPU, small nets). Grown from a plain file with --matchup-film 16 at
   learning rate 0, its file plays exactly as the plain file; trained with --matchup-film 16 its maps learn, its
   file says where his one-hots are and plays the same in numpy as in torch.

usage: python tools/test_1217_film.py [--runs DIR --teacher H6M.npz [--n 6]]   (no game, no pads)
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.actions import action_set  # noqa: E402
from mkx.dataset import RunLoader, read_meta  # noqa: E402
from mkx.features import N_ROSTER, N_VAR, _roster_index, obs_size, trait_number  # noqa: E402
from mkx.policy import FusedRecurrentQPolicy, RecurrentQPolicy  # noqa: E402
from mkx.r2d3 import R2Ensemble, Teacher, film_of, film_offset, make_optimizer  # noqa: E402
from mkx.r2d3_data import block_rows  # noqa: E402

FAILS = 0
OBS, A, HID, CORE = 60, 12, 48, 24
FILM = (40, 6, 3, 8)                      # his one-hots at 40: 6 characters, 3 variations; vectors 8 wide
PART7_KEYS = re.compile(r"[wbgc]\d+|gih|ghh|bih|bhh|r?tw|tb|tg|tc|wv|bv|wa|ba|hv|hbv|ha|hba|r\d+(?:g|c|w1|b1|w2|b2)")


def check(ok: bool, what: str, info: str = "") -> None:
    global FAILS
    print(("ok    " if ok else "FAIL  ") + what + (f"  ({info})" if info else ""), flush=True)
    FAILS += not ok


def make_x(rng, t: int, opp=None) -> np.ndarray:
    """t decisions of random inputs with one opponent's one-hots (random if not given)."""
    x = rng.random((t, OBS), dtype=np.float32)
    at, nr, nv, _ = FILM
    r, v = opp if opp is not None else (int(rng.integers(nr)), int(rng.integers(nv)))
    x[:, at:at + nr + nv] = 0.0
    x[:, at + r] = 1.0
    x[:, at + nr + v] = 1.0
    return x


def shake(ens: R2Ensemble, seed: int) -> None:
    """Vectors, maps and blocks that look trained."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n in ens.nets:
            if n.film is not None:
                for m in n.film.maps:
                    m.weight.copy_(torch.randn(m.weight.shape, generator=g) * 0.1)
            for blk in n.res:
                blk.fc2.weight.copy_(torch.randn(blk.fc2.weight.shape, generator=g) * 0.08)
                blk.fc2.bias.copy_(torch.randn(blk.fc2.bias.shape, generator=g) * 0.05)


def play_q(w: dict, x: np.ndarray, fused: bool) -> np.ndarray:
    pol = (FusedRecurrentQPolicy if fused else RecurrentQPolicy)(w)
    pol.reset()
    return np.stack([pol.advance(o) for o in x])


def torch_q(ens: R2Ensemble, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return ens(torch.from_numpy(x)[None]).mean(dim=0)[0].numpy()


def zero_maps(w: dict) -> dict:
    out = dict(w)
    for k in w:
        if re.fullmatch(r"n\d+_(fe\d+|fz)", k):
            out[k] = np.zeros_like(w[k])
    return out


def refused(fn) -> str:
    try:
        fn()
    except SystemExit as e:
        return str(e) or "refused"
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="")
    ap.add_argument("--teacher", default="")
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    x = make_x(rng, 30)
    xt = torch.from_numpy(np.stack([make_x(rng, 25) for _ in range(3)]))

    # 1. grown from a file without vectors: the same values
    plain = R2Ensemble(2, OBS, A, HID, 2, CORE).eval()
    w = plain.export(0.02)
    grown = R2Ensemble(2, OBS, A, HID, 2, CORE, film=FILM).eval()
    for i, n in enumerate(grown.nets):
        n.load_arrays(w, f"n{i}_")
    with torch.no_grad():
        q0, z0 = plain.forward_z(xt)
        q1, z1 = grown.forward_z(xt)
        e0, e1 = plain.encode(xt), grown.encode(xt)
    check(torch.equal(q0, q1) and torch.equal(z0, z1) and torch.equal(e0, e1),
          "grown with matchup vectors from a file without them: the same Q, encoding and value-head input, exactly")

    # 2. the file format
    wg = grown.export(0.02)
    at, nr, nv, dim = FILM
    check("n0_mtw" in wg and "n0_tw" not in wg and "n0_rtw" not in wg and np.array_equal(wg["n0_mtw"], w["n0_tw"]),
          "with vectors the join is n0_mtw (the same weights): play code from before part 8 finds no n0_tw / n0_rtw")
    new = sorted({k.split("_", 1)[1] for k in wg if k.startswith("n0_")}
                 - {k.split("_", 1)[1] for k in w if k.startswith("n0_")})
    check(new == ["fe0", "fe1", "fz", "me", "mtw"] and not any(PART7_KEYS.fullmatch(k) for k in new),
          "part 7's play code refuses every new key (me, fe0, fe1, fz, mtw)", f"new keys {new}")
    check(list(wg["film_at"]) == [at, nr, nv] and film_of(wg) == FILM,
          "film_at says where his one-hots are (where, characters, variations)", f"{list(wg['film_at'])}")
    check(all(wg[f"n{i}_me"].shape == (nr * nv, dim) and wg[f"n{i}_fe0"].shape == (2 * HID, dim)
              and wg[f"n{i}_fz"].shape == (2 * HID, dim) and not wg[f"n{i}_fe0"].any() and not wg[f"n{i}_fz"].any()
              and wg[f"n{i}_me"].std() > 0.5 for i in range(2)),
          "a vector per character x variation, a map per layer (scale and shift); new maps are zero, vectors random")
    gap = float(np.abs(play_q(wg, x, False) - play_q(w, x, False)).max())
    gapf = float(np.abs(play_q(wg, x, True) - play_q(w, x, True)).max())
    check(gap == 0.0 and gapf == 0.0, "the play side gives the grown file the plain file's values exactly",
          f"plain {gap:.1e}, fused {gapf:.1e}")

    # 3. the play side with trained-looking vectors: scalar heads, histograms, with blocks
    for bins, blocks in ((0, 0), (11, 0), (0, 2)):
        ens = R2Ensemble(2, OBS, A, HID, 2, CORE, hl_bins=bins, q_max=15.0, hl_sigma=1.0, res_blocks=blocks,
                         film=FILM).eval()
        shake(ens, 7 + bins + blocks)
        we = ens.export(0.02)
        tq = torch_q(ens, x)
        kind = f"{bins}-bin histograms" if bins else "one value a move" + (f", {blocks} blocks" if blocks else "")
        for fused in (False, True):
            err = float(np.abs(play_q(we, x, fused) - tq).max())
            check(err < 2e-4, f"play side ({'fused' if fused else 'plain'}, {kind}) = the learner's nets over 30 "
                  f"decisions", f"largest gap {err:.2e}")
        off = float(np.abs(play_q(zero_maps(we), x, False) - tq).max())
        check(off > 1e-3, f"the vectors change the values ({kind})", f"without them off by up to {off:.3f}")
        if bins or blocks:
            continue
        x2 = np.concatenate([make_x(rng, 15, (1, 2)), make_x(rng, 15, (4, 0))])
        tq2 = torch_q(ens, x2)
        errs = [float(np.abs(play_q(we, x2, f) - tq2).max()) for f in (False, True)]
        check(max(errs) < 2e-4, "a stretch whose opponent changes halfway: play side (plain, fused) = torch",
              f"largest gaps {errs[0]:.2e}, {errs[1]:.2e}")
        x3 = x2.copy()
        x3[15:, at:at + nr + nv] = x2[:15][0, at:at + nr + nv]
        d = float(np.abs(torch_q(ens, x3)[15:] - tq2[15:]).max())
        check(d > 1e-3, "the same inputs with another opponent's one-hots give other values", f"up to {d:.3f}")

    # 4. loading rules, the teacher, weight decay
    ens = R2Ensemble(2, OBS, A, HID, 2, CORE, film=FILM).eval()
    shake(ens, 3)
    wf = ens.export(0.02)
    why = refused(lambda: R2Ensemble(2, OBS, A, HID, 2, CORE).nets[0].load_arrays(wf, "n0_"))
    check(bool(why), "a file with vectors into a net without them: refused", why[:110])
    why = refused(lambda: R2Ensemble(2, OBS, A, HID, 2, CORE, film=(at, nr, nv, 4)).nets[0].load_arrays(wf, "n0_"))
    check(bool(why), "... into a net with vectors of another width: refused")
    why = refused(lambda: R2Ensemble(2, OBS, A, HID, 2, CORE, film=(at - 1, nr, nv, dim)).nets[0].load_arrays(wf, "n0_"))
    check(bool(why), "... into a net reading his one-hots elsewhere: refused")
    tmp = Path(tempfile.mkdtemp())
    np.savez(tmp / "film.npz", **wf)
    t = Teacher(str(tmp / "film.npz"), OBS, A, torch.device("cpu"))
    with torch.no_grad():
        gap = float((t.q_seq(xt) - ens(xt).mean(dim=0)).abs().max())
    check(t.recurrent and t.ens.film == FILM and gap < 1e-6, "the teacher builds the file's vectors and gives its "
          "values", f"gap {gap:.1e}")
    shutil.rmtree(tmp, ignore_errors=True)
    o1 = make_optimizer(ens, 1e-4, 0.01)
    names = {id(p): nm for nm, p in ens.named_parameters()}
    dec = {names[id(p)] for p in o1.param_groups[0]["params"]}
    fp = [nm for nm in names.values() if ".film." in nm]
    check(len(fp) == 2 * 4 and all(nm in dec for nm in fp), "with weight decay the vectors and maps are decayed",
          f"{len(fp)} of them")

    if not a.runs:
        print("FAILS", FAILS)
        sys.exit(1 if FAILS else 0)

    # 5. his slot on recorded decisions
    recent = [Path(a.runs) / s for s in sorted(os.listdir(a.runs))[-900:]]
    by_opp: dict[tuple, Path] = {}
    for p in reversed(recent):
        m = read_meta(p) or {}
        if (p / "chunk_0000.npz").exists() and m.get("me") == "char_scorpion_a" and m.get("variation") == "Hellfire" \
                and "_online_" not in p.name and m.get("extra_features") and m.get("opp_char"):
            by_opp.setdefault((m["opp_char"], m.get("opp_trait")), p)
        if len(by_opp) >= 8:
            break
    slots = {}
    for (opp, trait), p in sorted(by_opp.items()):
        meta = read_meta(p) or {}
        macros = [mm.name for mm in action_set(meta["me"], meta.get("variation"))]
        tt = RunLoader(p, macros, extra=True, mask_for=(meta["me"], meta.get("variation"))).poll()
        b = block_rows(tt, 5, 0.996, 10.0, len(macros))
        obs = b["obs"][b["act"] >= 0].astype(np.float32)
        o = film_offset(len(macros))
        ro, vo = obs[:, o:o + N_ROSTER], obs[:, o + N_ROSTER:o + N_ROSTER + N_VAR]
        onehot = bool(len(obs)) and obs.shape[1] == obs_size(len(macros), True) and \
            bool((ro.sum(1) == 1).all() and (vo.sum(1) == 1).all() and (ro.max(1) == 1).all() and (vo.max(1) == 1).all())
        slot = ro.argmax(1) * N_VAR + vo.argmax(1)
        tn = trait_number(trait)
        want = _roster_index(opp) * N_VAR + (tn - 1 if 1 <= tn <= 4 else N_VAR - 1)
        same = bool(len(slot)) and bool((slot == slot[0]).all())
        check(onehot and same and int(slot[0]) == want, f"his slot on {len(obs)} decisions vs {opp} {trait}: one-hot, "
              f"the same over the run, = his character x variation", f"slot {int(slot[0]) if len(slot) else None}, "
              f"meta {want}, run {p.name}")
        slots[(opp, trait)] = int(slot[0]) if len(slot) else -1
    check(len(slots) >= 3 and len(set(slots.values())) == len(slots), "each opponent has his own slot",
          f"{len(slots)} opponents")

    if not a.teacher:
        print("FAILS", FAILS)
        sys.exit(1 if FAILS else 0)

    # 6. the learner end to end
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

    def load(p: Path) -> dict:
        with np.load(p) as f:
            return {k: f[k] for k in f.files}

    r0, out0 = learner("plain", ["--lr", "1e-3", "--max-updates", "60"])
    check(r0.returncode == 0 and out0.exists(), "without vectors: the learner runs and writes a file")
    if not out0.exists():
        print("FAILS", FAILS)
        sys.exit(1)
    wp = load(out0)
    n_act = int(wp["n0_wa"].shape[0])
    check("n0_tw" in wp and film_of(wp) is None and "film_at" not in wp, "its file is as before (n0_tw, no vectors)")
    rg, outg = learner("grow", ["--init", str(out0), "--matchup-film", "16", "--lr", "0", "--max-updates", "1"])
    check(rg.returncode == 0 and outg.exists() and "matchup vectors 16 wide" in rg.stdout,
          "grown from it with --matchup-film 16 (learning rate 0): runs, says 'matchup vectors 16 wide'")
    obs_w = int(wp["n0_w0"].shape[1])
    meta = read_meta(runs[-1]) or {}
    macros = [mm.name for mm in action_set(meta["me"], meta.get("variation"))]
    tt = RunLoader(work / "runs" / runs[-1].name, macros, extra=True, mask_for=(meta["me"], meta.get("variation"))).poll()
    b = block_rows(tt, 5, 0.996, 10.0, len(macros))
    xs = b["obs"][b["act"] >= 0].astype(np.float32)[:200]
    if outg.exists():
        wgr = load(outg)
        gap = float(np.abs(play_q(wgr, xs, False) - play_q(wp, xs, False)).max())
        check(film_of(wgr) == (film_offset(n_act), N_ROSTER, N_VAR, 16) and "n0_mtw" in wgr and gap == 0.0,
              f"its file has the vectors (his one-hots at {film_offset(n_act)}) and plays exactly as the plain file on "
              f"{len(xs)} recorded decisions", f"largest gap {gap:.1e}")
    rf, outf = learner("film", ["--lr", "1e-3", "--matchup-film", "16", "--max-updates", "200"])
    check(rf.returncode == 0 and outf.exists() and "matchup vectors 16 wide" in rf.stdout,
          "with --matchup-film 16: runs and says so")
    if outf.exists():
        wr = load(outf)
        moved = max(float(np.abs(wr[f"n{i}_{k}"]).max()) for i in range(2) for k in ("fe0", "fe1", "fz"))
        check(moved > 0, "its maps learn (no longer zero)", f"largest weight {moved:.2e}")
        ens = R2Ensemble(int(wr["ensemble"]), obs_w, n_act, int(wr["hidden"]), 2, int(wr["core"]),
                         film=film_of(wr)).eval()
        for i, n in enumerate(ens.nets):
            n.load_arrays(wr, f"n{i}_")
        tq = torch_q(ens, xs)
        for fused in (False, True):
            err = float(np.abs(play_q(wr, xs, fused) - tq).max())
            check(err < 2e-4, f"its file plays the same in numpy ({'fused' if fused else 'plain'}) as in torch on "
                  f"recorded decisions", f"largest gap {err:.2e}")
    for tag, rr in (("plain", r0), ("grow", rg), ("film", rf)):
        line = next((ln for ln in rr.stdout.splitlines() if ln.startswith("r2d3: on ")), "")
        print(f"   {tag}: {line[:220]}")
    shutil.rmtree(work, ignore_errors=True)
    print("FAILS", FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
