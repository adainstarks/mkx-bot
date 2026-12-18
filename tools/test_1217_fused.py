"""12-17 (docs/BOLT_ONS.md part 5): the fused brain-v2 play net and the one-thread default.

1. FusedRecurrentQPolicy gives RecurrentQPolicy's values (to float32 rounding), the same picks and the same memory,
   decision after decision, on a random ensemble file (2 nets, 3 encoder layers deep);
2. q() asks without moving the memory, reset() forgets the fight, carry_from() keeps the memory across a reload
   in both directions (plain -> fused, fused -> plain);
3. QPolicy.load gives the fused class only when mkx.policy.FUSED is set (train.py --fused-net on);
4. train.py sets the math library's thread counts before anything imports numpy;
5. with WEIGHTS and RUNS: the real net on recorded decisions (tools/bench_play_net.py --check does the same).

usage: python tools/test_1217_fused.py [--weights V2R.npz --runs DIR]   (no game, no pads)
"""
import argparse
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mkx.policy as P  # noqa: E402

FAILS = 0


def check(ok: bool, what: str, info: str = "") -> None:
    global FAILS
    print(("ok    " if ok else "FAIL  ") + what + (f"  ({info})" if info else ""), flush=True)
    FAILS += not ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="")
    ap.add_argument("--runs", default="")
    a = ap.parse_args()

    import torch
    from mkx.r2d3 import R2Ensemble
    torch.manual_seed(3)
    ens = R2Ensemble(2, 60, 12, 48, 3, 24).eval()
    with torch.no_grad():                     # move the norms off 1 / 0 so they count
        for p in ens.parameters():
            p.add_(0.05 * torch.randn_like(p))
    w = ens.export(0.02)
    w["step"] = np.array(7)
    plain, fused = P.RecurrentQPolicy(w), P.FusedRecurrentQPolicy(w)
    rng = np.random.default_rng(1)
    gap, same, hgap = 0.0, 0, 0.0
    for _ in range(500):
        o = rng.random(60, dtype=np.float32) * 2 - 0.5
        q1, q2 = plain.advance(o), fused.advance(o)
        gap = max(gap, float(np.abs(q1 - q2).max()))
        same += int(np.argmax(q1) == np.argmax(q2))
        hgap = max(hgap, max(float(np.abs(x - y).max()) for x, y in zip(plain.h, fused.h)))
    check(gap < 1e-5 and same == 500 and hgap < 1e-5,
          "fused = plain over 500 decisions (2 nets, 3 encoder layers): values, picks, memory",
          f"value gap {gap:.1e}, same pick {same}/500, memory gap {hgap:.1e}")
    with torch.no_grad():                     # and both = torch's own forward, step by step
        x = torch.from_numpy(rng.random((1, 30, 60), dtype=np.float32))
        qt = ens(x).mean(dim=0)[0].numpy()
    fused.reset()
    qf = np.stack([fused.advance(o) for o in x[0].numpy()])
    check(float(np.abs(qf - qt).max()) < 1e-4, "fused = the learner's torch net over a 30-decision stretch",
          f"gap {float(np.abs(qf - qt).max()):.1e}")

    # 2. q, reset, carry_from
    o = rng.random(60, dtype=np.float32)
    h0 = fused.h.copy()
    qa = fused.q(o)
    check(np.array_equal(fused.h, h0), "q() leaves the memory where it is")
    qb = fused.advance(o)
    check(np.array_equal(fused.q(o), qb) and not np.array_equal(fused.h, h0),
          "advance() moves it; q() on the same decision's input gives the advanced answer")
    fused.reset()
    check(not fused.h.any() and fused.decisions == 0 and isinstance(fused.h, np.ndarray),
          "reset() forgets the fight", f"memory shape {fused.h.shape}")
    plain.reset()
    for _ in range(20):
        o = rng.random(60, dtype=np.float32)
        plain.advance(o)
    f2 = P.FusedRecurrentQPolicy(w)
    f2.carry_from(plain)
    p2 = P.RecurrentQPolicy(w)
    p2.carry_from(f2)
    counts = (f2.decisions, p2.decisions)
    o = rng.random(60, dtype=np.float32)
    qs = [plain.advance(o), f2.advance(o), p2.advance(o)]
    check(counts == (20, 20) and float(np.abs(qs[0] - qs[1]).max()) < 1e-5
          and float(np.abs(qs[0] - qs[2]).max()) < 1e-5,
          "carry_from keeps the fight's memory: plain -> fused -> plain give the same next values",
          f"decisions carried {counts}, gaps {float(np.abs(qs[0] - qs[1]).max()):.1e} / "
          f"{float(np.abs(qs[0] - qs[2]).max()):.1e}")

    # 3. the loader's switch
    tmp = Path(tempfile.mkdtemp())
    np.savez(tmp / "v2.npz", **w)
    P.FUSED = False
    k0 = type(P.QPolicy.load(tmp / "v2.npz")).__name__
    P.FUSED = True
    k1 = type(P.QPolicy.load(tmp / "v2.npz")).__name__
    P.FUSED = False
    check((k0, k1) == ("RecurrentQPolicy", "FusedRecurrentQPolicy"), "QPolicy.load: fused only when FUSED is set",
          f"{k0}, {k1}")

    # 4. train.py's thread default comes before numpy
    src = (ROOT / "train.py").read_text(encoding="utf-8")
    i_env = src.find('_os.environ.setdefault(_v, "1")')
    imports = [m.start() for m in re.finditer(r"^(import numpy|from mkx|import mkx|from numpy)", src, re.M)]
    check(i_env > 0 and imports and i_env < min(imports) and "OPENBLAS_NUM_THREADS" in src[:i_env],
          "train.py sets the math library's threads before anything imports numpy")

    # 5. the real net on recorded decisions
    if a.weights and a.runs:
        from mkx.actions import action_set
        from mkx.dataset import RunLoader, read_meta
        with np.load(a.weights) as d:
            wr = {k: d[k] for k in d.files}
        pl, fu = P.RecurrentQPolicy(wr), P.FusedRecurrentQPolicy(wr)
        gap, same, n, runs = 0.0, 0, 0, 0
        for r in sorted(Path(a.runs).iterdir())[-500:]:
            meta = read_meta(r) or {}
            if meta.get("me") != "char_scorpion_a" or meta.get("variation") != "Hellfire" \
                    or not (r / "chunk_0000.npz").exists():
                continue
            macros = [m.name for m in action_set(meta["me"], meta.get("variation"))]
            t = RunLoader(r, macros, extra=True).poll()
            if t is None or t["obs"].shape[1] != pl.obs_size:
                continue
            pl.reset()
            fu.reset()
            for o in t["obs"]:
                q1, q2 = pl.advance(o), fu.advance(o)
                gap = max(gap, float(np.abs(q1 - q2).max()))
                same += int(np.argmax(q1) == np.argmax(q2))
                n += 1
            runs += 1
            if runs >= 12:
                break
        check(n > 1000 and same == n and gap < 1e-4, "the real net on recorded decisions: same picks",
              f"{runs} runs, {n} decisions, same pick {same}/{n}, value gap {gap:.1e}")
    print("FAILS", FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
