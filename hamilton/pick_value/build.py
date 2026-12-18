"""Every decision of many runs (copies or online), with the net of the frames after it. Needs only numpy.
python build2.py RUNSDIR NAMES.json OUT.npz SINCE UNTIL MODE(copies|online) MAXRUNS PROCS"""
import glob, json, os, sys
sys.path.insert(0, '/projects/was4g/mkx/hv/pkg')
from mkx import memory
import numpy as np
from multiprocessing import Pool
H = (45, 90, 120, 180, 240)

def steady(a, w=8):
    n = len(a); p = np.concatenate([a, np.full(w, a[-1])])
    return np.max(np.stack([p[i:n + i] for i in range(w + 1)]), axis=0)

def one(arg):
    d, idx, online = arg
    name = os.path.basename(d)
    try:
        meta = json.load(open(d + "/meta.json"))
        if not str(meta.get("me", "")).startswith("char_scorpion") or meta.get("variation") != "Hellfire": return None
        if str(meta.get("opp") or "").startswith("clone "): return None
        if bool(meta.get("online")) != online and online: return None
        ch = []
        for f in sorted(glob.glob(d + "/chunk_*.npz")):
            try:
                c = np.load(f); ch.append({k: c[k] for k in ("obs", "action", "frames", "raw")})
            except Exception: break
        if not ch or ch[0]["obs"].shape[1] != 244: return None
        obs = np.concatenate([c["obs"] for c in ch]); act = np.concatenate([c["action"] for c in ch]).astype(int)
        fr = np.concatenate([c["frames"] for c in ch]).astype(int)
        raw = np.concatenate([c["raw"][:, :23] for c in ch])
        pos, r0 = [], 0
        for c in ch:
            f = c["frames"].astype(int); pos.append(r0 + np.concatenate([[0], np.cumsum(f)])[:-1]); r0 += len(c["raw"])
        pos = np.concatenate(pos)
        p = int(meta.get("player", 0)); b, o = (1, 9) if p == 0 else (9, 1)
        ml, ol = (steady(raw[:, b]), steady(raw[:, o])) if online else (raw[:, b], raw[:, o])
        n = len(raw); dm, do = np.zeros(n), np.zeros(n)
        dm[1:] = np.maximum(0, ml[:-1] - ml[1:]); do[1:] = np.maximum(0, ol[:-1] - ol[1:])
        # practice refills: a life that comes back is no round end there unless both do; the frame counter going back is
        reset = np.zeros(n, bool)
        if online: reset[1:] = (ml[1:] - ml[:-1] > 0.25) | (ol[1:] - ol[:-1] > 0.25) | (raw[1:, 0] < raw[:-1, 0] - 60)
        else: reset[1:] = raw[1:, 0] < raw[:-1, 0] - 60
        ix = np.flatnonzero(reset); nx = np.searchsorted(ix, np.arange(n)); nxt = np.where(nx < len(ix), ix[np.minimum(nx, max(len(ix) - 1, 0))] if len(ix) else n, n)
        cm, co = np.concatenate([[0], np.cumsum(dm)]), np.concatenate([[0], np.cumsum(do)])
        mw, ow = raw[:, b + 5].astype(int), raw[:, o + 5].astype(int); mk, ok = (mw >> 8) & 0xFF, (ow >> 8) & 0xFF
        def clean(k, u):
            w = k[u:u + 4]; return not (np.isin(w, (0x4A, 0x4B)).any() and (w == 0x46).sum() <= 1)
        hm = np.array([u for u in np.flatnonzero(dm > 0.004) if clean(mk, u)], int); ho = np.array([u for u in np.flatnonzero(do > 0.004) if clean(ok, u)], int)
        # end of the hitstun run each frame is in, for combos running at the horizon
        mp = [idx.get(x, -1) for x in meta["macros"]]
        A = np.array([mp[a] if a < len(mp) else -1 for a in act])
        s = pos; good = (s >= 1) & (s < n) & (fr <= 400) & (A >= 0)
        s, A, obs, kk = s[good], A[good], obs[good], np.flatnonzero(good)
        if len(s) < 10: return None
        end = nxt[s]; D, T = np.zeros((len(s), len(H)), np.float32), np.zeros((len(s), len(H)), np.float32)
        for j, h in enumerate(H):
            e = np.minimum(s + h, end)
            for i in range(len(s)):
                x = e[i]
                while x < end[i] and x - e[i] < 300 and ((mk[min(x, n - 1)] == 0x46 and cm[x] - cm[max(s[i], x - 45)] > 0) or (ok[min(x, n - 1)] == 0x46 and co[x] - co[max(s[i], x - 45)] > 0)): x += 1
                D[i, j] = co[x] - co[s[i]]; T[i, j] = cm[x] - cm[s[i]]
        iu, iv = np.searchsorted(hm, s), np.searchsorted(ho, s)
        u1 = np.where(iu < len(hm), hm[np.minimum(iu, max(len(hm) - 1, 0))] if len(hm) else 10**9, 10**9); u2 = np.where(iv < len(ho), ho[np.minimum(iv, max(len(ho) - 1, 0))] if len(ho) else 10**9, 10**9)
        mem = memory.replay(np.concatenate([c['raw'][:, :23] for c in ch]), p, str(meta.get('opp_char') or ''), meta.get('opp_trait'), s.tolist())
        lim = np.minimum(end, s + 60); first = np.where(np.minimum(u1, u2) >= lim, 0, np.where(u2 < u1, 1, -1))
        return dict(name=name, opp=str(meta.get("opp_char")), trait=str(meta.get("opp_trait")), level=float(meta.get("difficulty", meta.get("opp_level", -1)) or -1) if not isinstance(meta.get("difficulty"), str) else -1,
                    obs=obs.astype(np.float16), mem=mem.astype(np.float16), act=A.astype(np.int16), k=kk.astype(np.int32), dealt=D, taken=T, gap=np.abs(raw[s - 1, b + 3] - raw[s - 1, o + 3]).astype(np.float32),
                    mw=mw[s - 1].astype(np.int32), ow=ow[s - 1].astype(np.int32), ml=ml[s - 1].astype(np.float32), ol=ol[s - 1].astype(np.float32), mm=raw[s - 1, b + 1].astype(np.float32),
                    first=first.astype(np.int8), ft=np.where(first != 0, np.minimum(u1, u2) - s, -1).astype(np.int16), nf=fr[good].astype(np.int16))
    except Exception as ex:
        return f"{name}: {type(ex).__name__} {ex}"

if __name__ == "__main__":
    root, nm, out, since, until, mode, mx, pr = sys.argv[1:9]
    names = json.load(open(nm)); idx = {n: i for i, n in enumerate(names)}
    R = sorted(d for d in glob.glob(root + "/*") if since <= os.path.basename(d)[:11] < until and (("online" in os.path.basename(d)) == (mode == "online")))
    if len(R) > int(mx): R = [R[i] for i in np.linspace(0, len(R) - 1, int(mx)).astype(int)]
    with Pool(int(pr)) as p: got = p.map(one, [(d, idx, mode == "online") for d in R], chunksize=8)
    err = [g for g in got if isinstance(g, str)]; got = [g for g in got if isinstance(g, dict)]
    print("runs", len(R), "used", len(got), "errors", len(err), err[:3], "decisions", sum(len(g["act"]) for g in got))
    f = {k: np.concatenate([g[k] for g in got]) for k in ("obs", "mem", "act", "k", "dealt", "taken", "gap", "mw", "ow", "ml", "ol", "mm", "first", "ft", "nf")}
    f["run"] = np.concatenate([np.full(len(g["act"]), i, np.int32) for i, g in enumerate(got)])
    f["runs"] = np.array([(g["name"], g["opp"], g["trait"], str(g["level"])) for g in got]); f["names"] = np.array(names); f["H"] = np.array(H)
    np.savez(out, **f)
