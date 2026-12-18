"""12-17 (docs/BOLT_ONS.md part 6): value histograms (mkx/r2d3.py --hl-bins, HL-Gauss) and their play side.

Checks:
1. The support: bins + 1 edges on [-q_max, q_max], the centres in the middle of each bin.
2. HL-Gauss targets: each sums to 1, its mean is y inside the support, pulled inward at the edge.
3. A scalar head turned into a histogram head (hl_from_scalar) gives the same values and picks: a small random net
   with values spread over about +-10, and the real file on recorded decisions with the memory carried.
4. The play side: RecurrentQPolicy on a histogram file gives the learner's values (torch, the same stretch);
   FusedRecurrentQPolicy gives RecurrentQPolicy's.
5. The Teacher loads a histogram file; its q_seq equals the play side's values.
6. --init checks: a histogram file into a learner without --hl-bins, or with other bins, stops; with the same bins it
   is taken as it is.
7. The cross-entropy falls on a fixed batch (Adam steps) and its gradient reaches the trunk.
8. The learner with --hl-bins 51 from the real (scalar) file publishes a histogram file (step, shapes, support,
   hl_ce in its log) that plays and picks as the start file did on most decisions after 30 updates; without
   --hl-bins it publishes the scalar head as before.

usage: python tools/test_1217_hl.py --weights V2R.npz --runs DIR [--work DIR]   (CPU only; no game, no pads)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.actions import action_set  # noqa: E402
from mkx.dataset import RunLoader, read_meta  # noqa: E402
from mkx.policy import FusedRecurrentQPolicy, RecurrentQPolicy  # noqa: E402
from mkx.r2d3 import R2Ensemble, Teacher, hl_from_scalar, hl_init, hl_support, hl_target  # noqa: E402,F401
from mkx.r2d3_data import block_rows  # noqa: E402

FAILS = 0
BINS, QMAX = 51, 15.0
SIG = 0.75 * 2 * QMAX / BINS


def check(ok: bool, what: str) -> None:
    global FAILS
    print(("ok    " if ok else "FAIL  ") + what, flush=True)
    FAILS += not ok


def with_support(w: dict) -> dict:
    out = dict(w)
    out.update(hl_centers=hl_support(BINS, QMAX)[1], hl_qmax=np.array(QMAX), hl_sigma=np.array(SIG))
    return out


def recorded(run: Path, n: int) -> np.ndarray:
    meta = read_meta(run) or {}
    macros = [m.name for m in action_set(meta["me"], meta.get("variation"))]
    t = RunLoader(run, macros, extra=True, mask_for=(meta["me"], meta.get("variation"))).poll()
    b = block_rows(t, 5, 0.996, 10.0, len(macros))
    return b["obs"][b["act"] >= 0].astype(np.float32)[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--work", default="/tmp/test_1217_hl")
    args = ap.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    # 1. support
    e, c = hl_support(BINS, QMAX)
    check(len(e) == BINS + 1 and len(c) == BINS and abs(e[0] + QMAX) < 1e-6 and abs(e[-1] - QMAX) < 1e-6,
          f"support: {BINS + 1} edges on +-{QMAX:g}, {BINS} centres")
    check(np.allclose(c, (e[:-1] + e[1:]) / 2, atol=1e-6) and np.allclose(c, -c[::-1], atol=1e-6),
          f"centres mid-bin and symmetric (width {e[1] - e[0]:.4f}, target width {SIG:.4f} = 0.75 bin)")

    # 2. HL-Gauss targets
    et = torch.from_numpy(e)
    ys = torch.linspace(-12, 12, 241)
    p = hl_target(ys, et, SIG)
    mean = (p * torch.from_numpy(c)).sum(-1)
    check(float((p.sum(-1) - 1).abs().max()) < 1e-5, "targets sum to 1")
    check(float((mean - ys).abs().max()) < 1e-3, f"target means = y on [-12, 12] (worst {float((mean - ys).abs().max()):.2e})")
    pe = hl_target(torch.tensor([QMAX, -QMAX]), et, SIG)
    me = (pe * torch.from_numpy(c)).sum(-1)
    check(bool(QMAX - 0.5 < me[0] < QMAX) and bool(-QMAX < me[1] < -QMAX + 0.5),
          f"at the edges the mean is pulled inward ({float(me[0]):.3f}, {float(me[1]):.3f})")

    # 3a. a small random net, values spread out
    k, OBS, A, HID, CORE = 2, 30, 12, 32, 16
    ens = R2Ensemble(k, OBS, A, HID, 2, CORE)
    with torch.no_grad():
        for n in ens.nets:
            n.v.weight.mul_(12.0)
            n.v.bias.fill_(1.0)
            n.a.weight.mul_(12.0)
            n.a.bias.normal_(0.0, 1.5)
    w_small = ens.export(0.02)
    wh_small = with_support(hl_init(dict(w_small), BINS, QMAX, SIG))
    hens = R2Ensemble(k, OBS, A, HID, 2, CORE, hl_bins=BINS, q_max=QMAX, hl_sigma=SIG)
    for i, n in enumerate(hens.nets):
        n.load_arrays(wh_small, f"n{i}_")
    x = torch.rand(4, 50, OBS)
    with torch.no_grad():
        q_k = ens(x)                                                    # [k, 4, 50, A]: each net's values
        q_s, q_h = q_k.mean(0), hens(x).mean(0)
    inside = (q_k.abs() < 13).all(0)                                    # every net's value inside the support
    d = (q_h - q_s).abs()[inside]
    srt = q_s.sort(-1, descending=True).values
    clear = (srt[..., 0] - srt[..., 1]) > 1e-3
    same = (q_h.argmax(-1) == q_s.argmax(-1))[clear & inside.all(-1)].float().mean()
    print(f"      small net: each net's values {float(q_k.min()):+.2f} .. {float(q_k.max()):+.2f}, "
          f"{float(inside.float().mean()):.3f} of them inside +-13 in every net")
    check(float(d.max()) < 2e-3, f"small net: histogram means = scalar values inside the support (worst {float(d.max()):.2e})")
    check(float(same) == 1.0, f"small net: the same best move ({float(same):.4f})")

    # 3b. the real file on recorded decisions
    w = {k_: v for k_, v in np.load(args.weights).items()}
    runs = sorted(r for r in Path(args.runs).iterdir() if r.is_dir())
    obs = np.concatenate([recorded(r, 150) for r in runs[:2]])
    wh = with_support(hl_init(dict(w), BINS, QMAX, SIG))
    hl_path = work / "hl_from_file.npz"
    np.savez(hl_path, **wh)
    ps, ph = RecurrentQPolicy(w), RecurrentQPolicy(wh)
    qs_np, qh_np = [], []
    for o in obs:
        qs_np.append(ps.advance(o))
        qh_np.append(ph.advance(o))
    qs_np, qh_np = np.stack(qs_np), np.stack(qh_np)
    # each net's own values with the memory carried (the policy keeps them averaged): rerun net by net
    hs = [np.zeros(ps.core, np.float32) for _ in ps.nets]
    each = []
    for o in obs:
        out = [n.q(o, h) for n, h in zip(ps.nets, hs)]
        each.append(np.stack([q for q, _ in out]))
        hs = [h for _, h in out]
    each = np.stack(each)                                               # [decisions, k, A]
    inside = (np.abs(each) < 13).all(1)                                 # [decisions, A]
    dd = np.abs(qh_np - qs_np)
    print(f"      real file: {len(obs)} recorded decisions, values {qs_np.min():+.2f} .. {qs_np.max():+.2f}; "
          f"{1 - inside.mean():.4f} of the values outside +-13 in some net (largest gap there {dd[~inside].max() if (~inside).any() else 0:.2f})")
    check(dd[inside].max() < 2e-3, f"real file: histogram means = scalar values inside the support, memory carried "
                                   f"(worst {dd[inside].max():.2e})")
    check(bool((qh_np.argmax(1) == qs_np.argmax(1)).all()), "real file: the same best move on every decision")
    tau = float(w.get("tau", 0.02))
    pi_s = np.exp((qs_np - qs_np.max(1, keepdims=True)) / tau)
    pi_s /= pi_s.sum(1, keepdims=True)
    pi_h = np.exp((qh_np - qh_np.max(1, keepdims=True)) / tau)
    pi_h /= pi_h.sum(1, keepdims=True)
    tv = 0.5 * np.abs(pi_s - pi_h).sum(1).max()
    check(tv < 0.02, f"real file: the pick probabilities at tau {tau:g} differ by at most {tv:.4f} (total variation)")

    # 4. play side = learner side; fused = plain
    kk, hidden = int(w["ensemble"]), int(w["n0_w0"].shape[0])
    depth = sum(1 for key in w if key.startswith("n0_w") and key[4:].isdigit())
    n_act = int(w["n0_wa"].shape[0])
    hreal = R2Ensemble(kk, obs.shape[1], n_act, hidden, depth, int(w["core"]), hl_bins=BINS, q_max=QMAX, hl_sigma=SIG)
    for i, n in enumerate(hreal.nets):
        n.load_arrays(wh, f"n{i}_")
    with torch.no_grad():
        q_t = hreal(torch.from_numpy(obs[:120][None])).mean(0)[0].numpy()
    p1 = RecurrentQPolicy(wh)
    q_p = np.stack([p1.advance(o) for o in obs[:120]])
    check(np.abs(q_t - q_p).max() < 1e-4, f"play side = learner side on a stretch (worst {np.abs(q_t - q_p).max():.2e})")
    pf = FusedRecurrentQPolicy(wh)
    q_f = np.stack([pf.advance(o) for o in obs[:120]])
    check(np.abs(q_f - q_p).max() < 1e-4, f"fused = plain (worst {np.abs(q_f - q_p).max():.2e})")
    check(p1.n_actions == n_act and pf.n_actions == n_act, f"the policies count {n_act} moves")

    # 5. teacher
    t = Teacher(str(hl_path), obs.shape[1], n_act, torch.device("cpu"))
    q_tt = t.q_seq(torch.from_numpy(obs[:120][None]))[0].numpy()
    check(t.recurrent and np.abs(q_tt - q_p).max() < 1e-4,
          f"the teacher loads a histogram file, q_seq = play values (worst {np.abs(q_tt - q_p).max():.2e})")

    # 6. --init checks
    def stops(f) -> bool:
        try:
            f()
        except SystemExit:
            return True
        return False
    check(stops(lambda: hl_init(dict(wh), 0, QMAX, SIG)), "a histogram --init into a learner without --hl-bins stops")
    check(stops(lambda: hl_init(dict(wh), 41, QMAX, SIG)), "a histogram --init with other bins stops")
    same_w = hl_init(dict(wh), BINS, QMAX, SIG)
    check(all(np.array_equal(same_w[key], wh[key]) for key in wh), "a histogram --init with the same bins is kept")

    # 7. the cross-entropy falls
    toy = R2Ensemble(2, OBS, A, HID, 2, CORE, hl_bins=BINS, q_max=QMAX, hl_sigma=SIG)
    opt = torch.optim.Adam(toy.parameters(), lr=1e-3)
    xb = torch.rand(8, 20, OBS)
    act = torch.randint(0, A, (8, 20))
    y = torch.rand(8, 20) * 10 - 5
    ces = []
    for step in range(40):
        _, _, lg = toy.forward_all(xb)                                  # [k, 8, 20, A, bins]
        ia = act.view(1, 8, 20, 1, 1).expand(lg.shape[0], -1, -1, 1, BINS)
        lt = F.log_softmax(lg.gather(3, ia).squeeze(3), dim=-1)
        ce = -(hl_target(y.reshape(-1), et, SIG).view(1, 8, 20, BINS) * lt).sum(-1).mean()
        opt.zero_grad()
        ce.backward()
        if step == 0:
            g = toy.nets[0].trunk.weight.grad
            check(g is not None and float(g.abs().sum()) > 0, "the cross-entropy's gradient reaches the trunk")
        opt.step()
        ces.append(ce.item())
    check(ces[-1] < 0.8 * ces[0], f"the cross-entropy falls on a fixed batch ({ces[0]:.3f} -> {ces[-1]:.3f})")

    # 8. the learner
    rd = work / "runs"
    rd.mkdir(exist_ok=True)
    old = [r for r in runs if time.time() - max(p.stat().st_mtime for p in r.iterdir()) > 1200][:4]
    for r in old:
        link = rd / r.name
        if not link.exists():
            os.symlink(r, link)
    base = [sys.executable, "-m", "mkx.r2d3", "--runs", str(rd), "--character", "char_scorpion_a",
            "--variation", "Hellfire", "--extra-features", "--masked-targets", "--init", args.weights,
            "--max-updates", "30", "--once", "--device", "cpu", "--threads", "2", "--workers", "1", "--batch", "8",
            "--export-every", "1e9"]
    agree_scalar = None
    for name, extra in (("scalar", []), ("hl", ["--hl-bins", str(BINS)])):
        out = work / name / "latest.npz"
        out.parent.mkdir(exist_ok=True)
        (out.parent / "learner_log.jsonl").unlink(missing_ok=True)
        r = subprocess.run(base + ["--out", str(out)] + extra, cwd=ROOT, capture_output=True, text=True, timeout=1200)
        tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
        check(r.returncode == 0 and out.exists(), f"learner {name}: ran and published (rc {r.returncode})")
        if r.returncode != 0 or not out.exists():
            print("\n".join("      " + s for s in (r.stdout + r.stderr).strip().splitlines()[-25:]))
            continue
        z = dict(np.load(out))
        if name == "hl":
            check("value histograms of 51 bins" in r.stdout and "turned into 51-bin histograms" in r.stdout,
                  "learner hl: says it turned the start file's heads into histograms")
            check(int(z["step"]) == 30 and z["n0_ha"].shape == (n_act, BINS, hidden) and "n0_wa" not in z
                  and z["hl_centers"].shape == (BINS,) and abs(float(z["hl_qmax"]) - QMAX) < 1e-6,
                  f"learner hl: step {int(z['step'])}, head {tuple(z['n0_ha'].shape)}, support {z['hl_centers'].shape}")
            rec = json.loads((out.parent / "learner_log.jsonl").read_text().strip().splitlines()[-1])
            check("hl_ce" in rec and "td" in rec, f"learner hl: logs hl_ce {rec.get('hl_ce')} and td {rec.get('td')}")
            pl = RecurrentQPolicy(z)
            q_l = np.stack([pl.advance(o) for o in obs])
            agree = float((q_l.argmax(1) == qs_np.argmax(1)).mean())
            check(agree_scalar is not None and agree >= agree_scalar - 0.15,
                  f"learner hl: after 30 updates it picks as the start file did on {agree:.3f} of {len(obs)} "
                  f"decisions (the scalar learner: {agree_scalar})")
        else:
            check("n0_wa" in z and "n0_ha" not in z and "hl_centers" not in z and int(z["step"]) == 30,
                  "learner scalar: publishes the scalar head as before")
            pl = RecurrentQPolicy(z)
            q_l = np.stack([pl.advance(o) for o in obs])
            agree_scalar = round(float((q_l.argmax(1) == qs_np.argmax(1)).mean()), 3)
            rec = json.loads((out.parent / "learner_log.jsonl").read_text().strip().splitlines()[-1])
            print(f"      learner scalar: after 30 updates it picks as the start file did on {agree_scalar} of "
                  f"{len(obs)} decisions; td {rec.get('td')}")
        print("      " + " | ".join(s[:150] for s in tail))
    print(f"\n{'ALL OK' if FAILS == 0 else f'FAILS {FAILS}'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
