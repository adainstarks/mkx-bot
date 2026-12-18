"""The takedown predictor's samples and fit (12-11, mkx/slide.py).

Two versions of every recorded online fight, row by row the same: what this PC showed (data/persons_seen: starts as late
as the connection made them) and what he really did (data/persons: starts put back, tools/online_lag.py). For every frame
on which the bot could have begun a takedown: what it saw LEAD frames before (mkx/slide.py features), and where he was when
the takedown would have touched him. Moments where the bot's own recorded attack got there first are left out.

    python tools/build_person_db.py --no-lag --out data/persons_seen
    python tools/build_slide.py samples                         (system python)
    <venv python> tools/build_slide.py fit [--folds 5] [--nets 4]   (torch; --folds: checked on matches left out first)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SAMPLES = ROOT / "data" / "slide_samples.npz"
OUT = ROOT / "weights" / "slide" / "latest.npz"
NAMES = ("neutral", "out of blockstun", "getting up", "out of a hit", "own move over", "landed")


def samples(a):
    from mkx.person import B, H, J, K, N, T
    from mkx.slide import I, KIND_OF, LEAD, NEUTRAL, REACH, SlideRead, touch_at
    X, Y, KIND, RUN, TCH, V, HM, WHO, GAP = [], [], [], [], [], [], [], [], []
    chars, nrun, t0 = [], 0, time.time()
    for f in sorted((ROOT / "data" / "persons").glob("*.npz")):
        g = ROOT / "data" / "persons_seen" / f.name
        if not g.exists():
            print("no seen file for", f.name)
            continue
        with np.load(f) as z, np.load(g) as o:
            x, v, run, ok, char = z["x"].astype(np.float32), o["x"].astype(np.float32), z["run"], z["ok"].astype(bool), str(z["char"])
            vh, bh = o["hh"].astype(np.int64), o["bh"].astype(np.int64)
        if len(x) != len(v):
            print("rows differ:", f.name)
            continue
        c = lambda n: x[:, I[n]]
        hc, hw, bc = c("hc").astype(int), c("hw").astype(int), c("bc").astype(int)
        hz, bz, gap, hl, bl = c("hz"), c("bz"), c("gap"), c("hl"), c("bl")
        busy = np.isin(hc, (H, K, B, T))
        who = len(chars)
        chars.append(f.stem)
        sr = SlideRead(None)
        sr.char = char
        n, last, held = len(x), -1, {}
        for d in range(n):
            if run[d] != last:
                last = run[d]
                nrun += 1
                sr.reset()
            sr.feed(v[d], int(vh[d]), int(bh[d]))
            t = d + LEAD
            if t + 130 >= n or run[t + 125] != run[d] or len(sr.rows) < 5 or bc[t] != N or bz[t] >= 2 or gap[t] > REACH \
                    or hc[t] in (H, K, T) or not ok[t]:
                continue
            kind = KIND_OF.get(int(bc[t - 1]), NEUTRAL)
            if kind == NEUTRAL and t % 4:
                continue
            u = t + touch_at(float(gap[t]))
            if busy[t:u + 1].any() and not (hc[t] == B and hc[u] == N):
                continue
            w = 2 if gap[u] > REACH + 20 or hc[u] == J or hz[u] > 40 else 1 if hc[u] == N and hw[u] == 5 else 0
            b = np.isin(bc[t + 1:t + 11], (B, H))
            X.append(sr.x(kind))
            Y.append(w), KIND.append(kind), RUN.append(nrun), HM.append(sr.his_move), WHO.append(who), GAP.append(gap[t])
            TCH.append(int(np.argmax(b)) + 1 if b.any() else 99)
            V.append(100 * (np.clip(hl[t:t + 120] - hl[t + 1:t + 121], 0, .5).sum() - np.clip(bl[t:t + 120] - bl[t + 1:t + 121], 0, .5).sum()))
    y = np.array(Y, np.int8)
    np.savez_compressed(a.samples, x=np.stack(X).astype(np.float32), y=y, kind=np.array(KIND, np.int8), run=np.array(RUN), tch=np.array(TCH, np.int8),
                        v=np.array(V, np.float32), move=np.array(HM, np.int64), who=np.array(WHO), gap=np.array(GAP, np.float32), chars=np.array(chars))
    print(f"{len(y)} samples from {nrun} runs in {time.time() - t0:.0f} s; hit / blocked low / over him", (np.bincount(y) / len(y)).round(3), "by kind", np.bincount(KIND))


def fit(a):
    import torch
    import torch.nn as nn
    torch.set_num_threads(a.threads)
    z = np.load(a.samples)
    X, y, kind, run, tch, v, who, chars = z["x"], z["y"].astype(int), z["kind"], z["run"], z["tch"], z["v"], z["who"], z["chars"]
    ids, inv = np.unique(np.stack([who, z["move"]], 1), axis=0, return_inverse=True)
    inv = inv.ravel()

    class Net(nn.Module):
        def __init__(self, nf, ni, nc):
            super().__init__()
            self.e, self.c = nn.Embedding(ni + 1, 8), nn.Embedding(nc + 1, 6)
            nn.init.normal_(self.e.weight, 0, .1), nn.init.normal_(self.c.weight, 0, .1)
            self.b = nn.Sequential(nn.Linear(nf + 14, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(.25),
                                   nn.Linear(128, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(.2))
            self.o, self.t, self.v = nn.Linear(64, 3), nn.Linear(64, 2), nn.Linear(64, 1)

        def forward(self, x, i, c):
            h = self.b(torch.cat([x, self.e(i), self.c(c)], 1))
            return self.o(h), self.t(h), self.v(h)[:, 0]

    def train(tr, seed):
        torch.manual_seed(seed)
        cnt = np.bincount(inv[tr], minlength=len(ids))
        keep = np.flatnonzero((cnt >= 30) & (ids[:, 1] != 0))
        m = np.zeros(len(ids), int)
        m[keep] = np.arange(1, len(keep) + 1)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-3
        xt = torch.tensor(np.clip((X[tr] - mu) / sd, -5, 5))
        it, ct, yt = torch.tensor(m[inv[tr]]), torch.tensor(who[tr] + 1), torch.tensor(y[tr])
        tt = torch.tensor(np.stack([tch[tr] <= 6, tch[tr] <= 10], 1).astype(np.float32))
        vt = torch.tensor(np.clip(v[tr], -45, 45) / 10)
        w = torch.tensor(np.where(kind[tr] > 0, 2.0, 1.0).astype(np.float32))
        net = Net(X.shape[1], len(keep), len(chars))
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=2e-3)
        n, size = len(tr), 512
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.epochs * (n // size))
        net.train()
        for _ in range(a.epochs):
            p = torch.randperm(n)
            for i in range(0, n - size + 1, size):
                q = p[i:i + size]
                ii, cc = it[q].clone(), ct[q].clone()            # now and then an unknown move or person
                ii[torch.rand(len(q)) < .15] = 0
                cc[torch.rand(len(q)) < .15] = 0
                o, t, b = net(xt[q], ii, cc)
                loss = ((w[q] * nn.functional.cross_entropy(o, yt[q], reduction="none")).mean()
                        + .5 * nn.functional.binary_cross_entropy_with_logits(t, tt[q]) + .15 * nn.functional.huber_loss(b, vt[q]))
                opt.zero_grad(), loss.backward(), opt.step(), sch.step()
        net.eval()
        return net, mu, sd, m, keep

    def told(pack, te):
        net, mu, sd, m, _ = pack
        with torch.no_grad():
            o, t, b = net(torch.tensor(np.clip((X[te] - mu) / sd, -5, 5)), torch.tensor(m[inv[te]]), torch.tensor(who[te] + 1))
        return torch.softmax(o, 1).numpy(), torch.sigmoid(t).numpy()

    if a.folds:
        runs, t0 = np.unique(run), time.time()
        np.random.default_rng(0).shuffle(runs)
        P, Q = np.zeros((len(y), 3)), np.zeros((len(y), 2))
        for k in range(a.folds):
            te = np.flatnonzero(np.isin(run, runs[k::a.folds]))
            tr = np.flatnonzero(~np.isin(run, runs[k::a.folds]))
            P[te], Q[te] = told(train(tr, k), te)
        base = np.bincount(y, minlength=3) / len(y)
        print(f"left-out matches: log loss {-np.log(P[np.arange(len(y)), y] + 1e-9).mean():.4f} (no model {-np.log(base[y]).mean():.4f}), {time.time() - t0:.0f} s")
        np.savez(a.samples.with_name("slide_cv.npz"), p=P, t=Q)
        for kd, nm in enumerate(NAMES):
            q = np.flatnonzero(kind == kd)
            o = q[np.argsort(-P[q, 0])]
            cut = lambda lo, hi: o[int(lo * len(o)):int(hi * len(o))]
            print(f"{nm:17s} {len(q):6d} all hit {100 * np.mean(y[q] == 0):.0f}% | " + " | ".join(
                f"{100 * lo:.0f}-{100 * hi:.0f}%: told {100 * P[cut(lo, hi), 0].mean():.0f} hit {100 * np.mean(y[cut(lo, hi)] == 0):.1f}"
                for lo, hi in ((0, .1), (.1, .25), (.25, .5), (.5, .75), (.75, 1))))
    if a.nets:
        allr, w = np.arange(len(y)), {}
        for s in range(a.nets):
            net, mu, sd, m, keep = train(allr, 100 + s)
            w.update({f"{s}.{k}": t.numpy() for k, t in net.state_dict().items() if not k.startswith("v.")})
        a.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, mu=mu, sd=sd, chars=chars, ids=ids[keep], **w)
        print("saved", a.out, f"{a.out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("samples", "fit"))
    ap.add_argument("--samples", type=Path, default=SAMPLES)
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--nets", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    samples(a) if a.what == "samples" else fit(a)
