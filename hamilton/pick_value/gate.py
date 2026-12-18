"""What each kind of pick is worth against people, state by state: learned on the copies' fights first (1.5 million
picks against the CPU), then on the online fights; judged on online sessions it never saw (doubly robust).
python gate.py ONLINE.npz COPIES.npz OUT.npz [HZ]"""
import sys, time, math, json, datetime as dt
import numpy as np, torch, torch.nn as nn
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); np.random.seed(0)
HZ = int(sys.argv[4]) if len(sys.argv) > 4 else 120
MEM = int(sys.argv[5]) if len(sys.argv) > 5 else 0
ADJ = sys.argv[6] if len(sys.argv) > 6 else ""
G = [("guard", ["block", "block_low", "guard"]), ("wait", ["wait"]), ("crouch", ["crouch"]), ("walk_b", ["walk_b"]), ("walk_f", ["walk_f"]),
     ("dash_f", ["dash_f", "run"]), ("dash_b", ["dash_b"]), ("jump_f", ["jump_f"]), ("jump_bu", ["jump", "jump_b"]),
     ("low_poke", ["d1", "d3", "d4"]), ("d2", ["d2"]), ("jab", ["1", "2", "1,1", "1,1,4", "1,2", "1,2,3", "1,2,3~tele", "R_123"]),
     ("two", ["2,1", "2,1,4", "2,1~fbc", "2,1~aura", "2,1,4~tele", "2,1~spear", "R_aura_21", "R_aura_21_open", "R_aura_21_tight"]),
     ("b1", ["b1", "b+1,2", "b+1,2,1", "b+1,2~aura", "R_aura_b12", "R_aura_b12_tight"]),
     ("f4", ["f4", "f+4~aura", "f+4~spear", "R_aura_f4", "R_aura_f4_tight", "R_aura_f4_ex", "R_aura_f4_ex2"]),
     ("b3", ["b3", "b+3,2", "b+3,2,f+2", "b+3~spear", "R_b3"]), ("slow", ["3", "4", "f1", "f2", "f3", "b2", "b4"]),
     ("throw", ["throw", "throw_f"]), ("spear", ["spear", "ex_spear", "R_spear", "after_spear"]), ("tele", ["teleport", "ex_teleport", "R_tele", "takedown"]),
     ("fire", ["fireball", "ex_fireball", "fbc"]), ("hellfire", ["hellfire", "ex_hellfire", "oki_hf"]), ("aura", ["flame_aura", "ex_flame_aura"]), ("xray", ["xray"])]
GN = [g for g, _ in G]; NG = len(G); g_of = {n: i for i, (_, l) in enumerate(G) for n in l}

def load(p, every=1):
    z = np.load(p, allow_pickle=True); names = [str(x) for x in z["names"]]; act = z["act"].astype(int)
    gi = np.array([g_of.get(names[a], -1) if a >= 0 else -1 for a in act]); k = np.flatnonzero(gi >= 0)
    h = list(z["H"]).index(HZ)
    X = z["obs"][k].astype(np.float32)
    if MEM: X = np.concatenate([X, z["mem"][k].astype(np.float32)], 1)
    d = dict(X=X, g=gi[k], D=z["dealt"][k, h], T=z["taken"][k, h], first=z["first"][k].astype(int) + 1,
             run=z["run"][k], runs=[str(r[0]) for r in z["runs"]], keep=k)
    d["X"] = np.nan_to_num(d["X"], nan=0, posinf=0, neginf=0)
    if ADJ and every == 0:                       # the outcomes as they would be with the exact punishes (adj.py)
        j = np.load(ADJ); key = {(r, int(q)): i for i, (r, q) in enumerate(zip(j["run"].tolist(), j["k"].tolist()))}; kk = z["k"][k]; c = 0
        for i in range(len(k)):
            q = key.get((d["runs"][d["run"][i]], int(kk[i])))
            if q is not None: d["D"][i], d["T"][i] = j["D"][q], j["T"][q]; c += 1
        print("outcomes replaced", c, "of", len(key), flush=True)
    return d

t0 = time.time()
on = load(sys.argv[1], 0); cp = load(sys.argv[2]); print("loaded", len(on["g"]), len(cp["g"]), f"{time.time()-t0:.0f}s", flush=True)
t = [dt.datetime.strptime("2026" + r[:11], "%Y%m%d_%H%M%S") for r in on["runs"]]
ses = [0]
for a, b in zip(t, t[1:]): ses.append(ses[-1] + ((b - a).total_seconds() > 2 * 3600))
ses = np.array(ses)[on["run"]]; S = np.unique(ses); cnt = {int(s): int((ses == s).sum()) for s in S}
last = max(S); folds = [[last]]; rest = sorted([s for s in S if s != last], key=lambda s: -cnt[int(s)])
F = [[] for _ in range(5)]; w = [0] * 5
for s in rest:
    j = int(np.argmin(w)); F[j].append(s); w[j] += cnt[int(s)]
folds += F; fold = np.zeros(len(ses), int)
for i, f in enumerate(folds): fold[np.isin(ses, f)] = i
print("folds", [int((fold == i).sum()) for i in range(len(folds))], flush=True)
allX = cp["X"]; mu, sd = allX.mean(0), allX.std(0) + 1e-3
mo, so = on["X"].mean(0), on["X"].std(0) + 1e-3
mu, sd = (mu + mo) / 2, np.maximum(sd, so)
nz = lambda x: np.clip((x - mu) / sd, -6, 6).astype(np.float32)
def T_(d):
    return dict(X=torch.from_numpy(nz(d["X"])).to(dev), g=torch.from_numpy(d["g"]).long().to(dev), D=torch.from_numpy(10 * d["D"]).float().to(dev), T=torch.from_numpy(10 * d["T"]).float().to(dev), f=torch.from_numpy(d["first"]).long().to(dev))
O, C = T_(on), T_(cp); ND = on["X"].shape[1]; print('inputs', ND)

class Net(nn.Module):
    """shared body; per kind of pick: dealt, taken (tenths of a bar) and who lands the first clean hit"""
    def __init__(s, hid=(384, 192, 96), p=0.1):
        super().__init__(); l = []; d = ND
        for q in hid: l += [nn.Linear(d, q), nn.LayerNorm(q), nn.ReLU(), nn.Dropout(p)]; d = q
        s.b = nn.Sequential(*l); s.v = nn.Linear(d, 2); s.a = nn.Linear(d, 2 * NG); s.fv = nn.Linear(d, 3); s.fa = nn.Linear(d, 3 * NG); s.pi = nn.Linear(d, NG)
        for m in (s.a, s.fa, s.pi): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    def forward(s, x):
        h = s.b(x); a = s.a(h).view(-1, NG, 2); fa = s.fa(h).view(-1, NG, 3)
        return s.v(h)[:, None] + a, s.fv(h)[:, None] + fa, s.pi(h)

def loss(net, d, j, wf=0.5, wp=0.1, det=True):
    y, f, p = net(d["X"][j]); g = d["g"][j]; i = torch.arange(len(j), device=dev)
    l = ((y[i, g, 0] - d["D"][j]) ** 2).mean() + ((y[i, g, 1] - d["T"][j]) ** 2).mean()
    return l + wf * nn.functional.cross_entropy(f[i, g], d["f"][j]) + wp * nn.functional.cross_entropy(p, g)

def ev(net, d, idx):
    net.eval(); tot = 0
    with torch.no_grad():
        for k in range(0, len(idx), 65536): j = idx[k:k + 65536]; tot += float(loss(net, d, j)) * len(j)
    return tot / len(idx)

def fit(net, d, tr, va, epochs, bs, lr, wd, pat):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd); best, st, bad = 1e9, None, 0
    steps = epochs * math.ceil(len(tr) / bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=.1)
    for ep in range(epochs):
        net.train(); p = tr[torch.randperm(len(tr), device=dev)]
        for k in range(0, len(p), bs):
            opt.zero_grad(); l = loss(net, d, p[k:k + bs]); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
        v = ev(net, d, va)
        if v < best - 1e-4: best, st, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= pat: break
    net.load_state_dict(st); net.eval(); return best, ep + 1

def split(idx, run, share=8):
    r = np.unique(run[idx]); v = np.isin(run[idx], np.random.choice(r, max(1, len(r) // share), replace=False))
    return torch.from_numpy(idx[~v]).to(dev), torch.from_numpy(idx[v]).to(dev)

import copy
PRE = []
for q in range(4):
    n = Net().to(dev); a, v = split(np.arange(len(cp["g"])), cp["run"], 20); b, e = fit(n, C, a, v, 14, 4096, 2e-3, 1e-2, 3); PRE.append(n)
    print(f"pre-trained {q}: val {b:.4f} in {e} epochs ({time.time()-t0:.0f}s)", flush=True)

def preds(net, X):
    net.eval(); ys, fs, ps = [], [], []
    with torch.no_grad():
        for k in range(0, len(X), 65536):
            y, f, p = net(X[k:k + 65536]); ys.append(y); fs.append(torch.softmax(f, 2)); ps.append(torch.softmax(p, 1))
    return torch.cat(ys).cpu().numpy(), torch.cat(fs).cpu().numpy(), torch.cat(ps).cpu().numpy()

n = len(on["g"]); res = {}
Yp = {k: np.zeros((4, n, NG, 2), np.float32) for k in ("zero", "tuned", "scratch")}; Fp = np.zeros((4, n, NG, 3), np.float32); Pp = np.zeros((4, n, NG), np.float32)
for f in range(len(folds)):
    tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f); X = O["X"][torch.from_numpy(te).to(dev)]
    for q in range(4):
        Yp["zero"][q, te] = preds(PRE[q], X)[0]
        a, v = split(tr, on["run"]); m = copy.deepcopy(PRE[q])
        for l in m.b:
            if isinstance(l, nn.Dropout): l.p = 0.3
        b, e = fit(m, O, a, v, 20, 1024, 3e-4, 5e-2, 4); y, ff, pp = preds(m, X); Yp["tuned"][q, te] = y; Fp[q, te] = ff; Pp[q, te] = pp
        s = Net(p=0.3).to(dev); b2, e2 = fit(s, O, a, v, 25, 1024, 1e-3, 5e-2, 4); Yp["scratch"][q, te] = preds(s, X)[0]
    print(f"fold {f}: tuned val {b:.4f} ({e} ep), scratch {b2:.4f} ({e2} ep) {time.time()-t0:.0f}s", flush=True)
out = dict(g=on["g"], run=on["run"], fold=fold, D=on["D"], T=on["T"], keep=on["keep"], GN=np.array(GN), P=Pp.mean(0), F=Fp.mean(0), mu=mu, sd=sd)
for k in Yp: out["Y_" + k] = Yp[k].astype(np.float16)
np.savez_compressed(sys.argv[3], **out)
# final nets: every online session
W = {}
for q in range(4):
    a, v = split(np.arange(n), on["run"], 10); m = copy.deepcopy(PRE[q])
    for l in m.b:
        if isinstance(l, nn.Dropout): l.p = 0.3
    b, e = fit(m, O, a, v, 20, 1024, 3e-4, 5e-2, 4); print("final", q, round(b, 4), e, flush=True)
    for k, x in m.state_dict().items(): W[f"{q}.{k}"] = x.cpu().numpy()
np.savez_compressed(sys.argv[3].replace(".npz", "_net.npz"), mu=mu, sd=sd, GN=np.array(GN), **W); print("done", f"{time.time()-t0:.0f}s")
