"""12-16 (docs/BOLT_ONS.md part 2's first step): the learner's pull can point at a frozen snapshot of its own kind.

Checks on real weight files:
1. h6m's file still loads as the one-state teacher (q); a memory-net file loads as the stretch teacher (q_seq).
2. The stretch teacher's values equal what the bot computes in play from the same file (mkx.policy's
   RecurrentQPolicy, its memory carried from an empty start over the same stretch).
3. A learner started from that same file sees the teacher's values as the average of its own nets, on the rows it
   learns on (after the warm-up rows), so the pull starts at the nets' own spread and not at a jump.

usage: python tools/test_1216_teacher.py H6M_TEACHER.npz V2R_SNAPSHOT.npz   (CPU only; no game, no pads)
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mkx.policy import RecurrentQPolicy  # noqa: E402
from mkx.r2d3 import R2Ensemble, Teacher  # noqa: E402

FAILS = 0


def check(ok: bool, what: str) -> None:
    global FAILS
    print(("ok    " if ok else "FAIL  ") + what)
    FAILS += not ok


def main() -> None:
    h6m, v2r = sys.argv[1], sys.argv[2]
    dev = torch.device("cpu")
    w = dict(np.load(v2r))
    obs_size, n_act = w["n0_w0"].shape[1], w["n0_wa"].shape[0]

    t1 = Teacher(h6m, obs_size, n_act, dev)
    check(not t1.recurrent, "h6m's file loads as the one-state teacher")
    check(tuple(t1.q(torch.rand(5, obs_size)).shape) == (5, n_act), "its q gives [rows, moves]")

    t2 = Teacher(v2r, obs_size, n_act, dev)
    check(t2.recurrent, "a memory-net file loads as the stretch teacher")
    check(not any(p.requires_grad for p in t2.ens.parameters()), "the stretch teacher's weights are frozen")
    rng = np.random.default_rng(1)
    seq = rng.random((3, 40, obs_size)).astype(np.float32)
    q_t = t2.q_seq(torch.from_numpy(seq)).numpy()
    check(q_t.shape == (3, 40, n_act), "its q_seq gives [stretches, time, moves]")

    pol = RecurrentQPolicy.load(v2r)
    worst = 0.0
    for b in range(seq.shape[0]):
        hs = [np.zeros(pol.core, np.float32) for _ in pol.nets]
        for t in range(seq.shape[1]):
            out = [n.q(seq[b, t], h) for n, h in zip(pol.nets, hs)]
            q = sum(o[0] for o in out) / len(out)
            hs = [o[1] for o in out]
            worst = max(worst, float(np.abs(q - q_t[b, t]).max()))
    check(worst < 1e-3, f"the stretch teacher's values equal the bot's play values from the same file "
                        f"(largest gap {worst:.1e})")

    k, hidden, core = int(w["ensemble"]), int(w["hidden"]), int(w["core"])
    depth = 0
    while f"n0_w{depth}" in w:
        depth += 1
    net = R2Ensemble(k, obs_size, n_act, hidden, depth, core)
    for i, n in enumerate(net.nets):
        n.load_arrays(w, f"n{i}_")
    net.eval()
    with torch.no_grad():
        qs = net(torch.from_numpy(seq))                      # [k, stretches, time, moves]
    lm = torch.ones(seq.shape[:2], dtype=torch.bool)
    lm[:, :10] = False                                       # warm-up rows are not learned on
    tq = t2.q_seq(torch.from_numpy(seq))[lm]
    gap = float((qs.mean(dim=0)[lm] - tq).abs().max())
    check(gap < 1e-4, f"a learner started from the same file: the teacher's values are its nets' average "
                      f"(largest gap {gap:.1e})")
    pull = float(((qs[:, lm] - tq.unsqueeze(0)) ** 2).mean())
    spread = float(((qs[:, lm] - qs[:, lm].mean(dim=0, keepdim=True)) ** 2).mean())
    check(abs(pull - spread) <= 1e-4 * max(1.0, spread), f"its first pull is the nets' own spread "
                                                         f"({pull:.4f} vs {spread:.4f})")
    print("FAILS", FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
