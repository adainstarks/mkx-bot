import numpy as np, sys
d = np.load(sys.argv[1]); g, run, fold = d["g"], d["run"], d["fold"]; Y = 100 * (d["D"] - d["T"]).astype(np.float64); n = len(g); i = np.arange(n); GN = [str(x) for x in d["GN"]]; P = d["P"].astype(np.float64); P /= P.sum(1, keepdims=True)
runs = np.unique(run); rid = np.searchsorted(runs, run); R = len(runs); cnt = np.bincount(rid, minlength=R); rng = np.random.default_rng(0); B = rng.integers(0, R, (400, R))
def boot(x):
    s = np.bincount(rid, x, minlength=R); b = s[B].sum(1) / cnt[B].sum(1); return x.mean(), np.quantile(b, .025), np.quantile(b, .975)
for nm in ("zero", "scratch", "tuned"):
    Q = 10 * d["Y_" + nm].astype(np.float32); net = Q[..., 0] - Q[..., 1]; mu, sd = net.mean(0).astype(np.float64), net.std(0).astype(np.float64)
    V = (P * mu).sum(1); r2 = 1 - ((Y - mu[i, g]) ** 2).mean() / Y.var(); r2v = 1 - ((Y - V) ** 2).mean() / Y.var()
    A = mu - V[:, None]; adv = A[i, g]; res = Y - V
    print(f"\n{nm}: R2 of the pick's own value {r2:.4f}, of the state alone {r2v:.4f}")
    q = np.quantile(adv, [0, .05, .1, .2, .4, .6, .8, .9, .95, 1])
    print("   predicted -> real advantage (% of a bar):", "  ".join(f"{adv[(adv>=lo)&(adv<=hi)].mean():+.2f}->{res[(adv>=lo)&(adv<=hi)].mean():+.2f}" for lo, hi in zip(q, q[1:])))
    for minp in (0.03, 0.06, 0.1):
        for lam in (0.0, 1.0):
            for margin in (0.0, 1.0, 2.0, 4.0):
                sc = np.where(P >= minp, A - lam * sd, -99); pi = sc.argmax(1); keep = (A[i, pi] - lam * sd[i, pi]) - A[i, g] < margin; pol = np.where(keep, g, pi)
                # the policy depends on the pick only through "keep": value = E over the behaviour pick; DR on the changed ones
                # V_pi = E[ 1(keep) Y + 1(change) Q_dr(pi) ]
                w = (g == pi) / np.clip(P[i, pi], minp, 1); drq = mu[i, pi] + w * (Y - mu[i, g])
                # share of behaviour mass that would be changed in this state
                ch = ((A[i, pi] - lam * sd[i, pi])[:, None] - A >= margin); ch[i, pi] = False
                pc = (P * ch).sum(1); keepval = np.where(ch[i, g], 0.0, Y)
                val = keepval + pc * drq
                m, lo, hi = boot(val - Y)
                if margin in (0.0, 2.0) or lam == 1.0: print(f"   p>={minp} pess {lam} margin {margin}: changes {100*pc.mean():.0f}% of picks, worth {m:+.2f} a pick ({lo:+.2f}..{hi:+.2f}); 12-11 alone {(val-Y)[fold==0].mean():+.2f}")
    if nm == "tuned":
        sc = np.where(P >= 0.06, A - sd, -99); pi = sc.argmax(1); ch = ((A[i, pi] - sd[i, pi])[:, None] - A >= 1.0); ch[i, pi] = False; c = ch[i, g]
        M = np.zeros((len(GN), len(GN)), int); np.add.at(M, (g[c], pi[c]), 1)
        print("\nwhat is changed into what (tuned, p>=.06, pess 1, margin 1):")
        for a in np.argsort(-M.sum(1))[:16]: print(f"   {GN[a]:9s} n {int((g==a).sum()):5d} changed {M[a].sum()/max(1,(g==a).sum()):4.0%}  to", ", ".join(f"{GN[b]} {M[a,b]/max(1,M[a].sum()):.0%}" for b in np.argsort(-M[a])[:5] if M[a, b]), f"| its own value there {res[c&(g==a)].mean():+.2f}")
