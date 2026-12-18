"""String guard table (12-16): what his string does next while the bot blocks it.

    python tools/build_string_guard.py RUNS_DIR[,RUNS_DIR...] [OUT] [--minutes M] [--copies N] [--workers W]

For every move of his (A) that the bot is blocking (in blockstun from it), the next move B that follows
with no idle frame in between (a string's next hit or a cancel) is counted with:
  * B's height as the game labels it on the frame before B's contact (block_req: overhead / low / mid / high);
  * the lead: frames from the first frame B shows to B's contact. Inside strings this is often 2-4 frames
    (Ninjutsu b+3,2,f+2: the f+2 shows overhead 2-4 frames before it lands), too short to stand up on
    sight, so the bot has to stand during A's blockstun (Env.string_guard).
Also counted: how often A ended with no next move at all while the bot was blocking it (P(continue)).

Online runs first, then the newest copies, within the time budget. Three sources are counted apart: online,
copies (CPU and exploiter fights) and the tormentor (scripted P2 of tools/ham_gtest.sh, runs named *_ht<N>_*,
which plays every string of every fighter evenly). Each (fighter, trait, A) node comes from the first source
with SG_MIN_N blocked A's in this order: online, copies, tormentor (12-16: the tormentor's even mix must not
override what people do after A; it fills the strings nobody else showed). Output:
  {"_meta": {...}, "<base char>": {"<trait or *>": {"<A hex>": {"key": A's name, "n": blocked A's,
                                                       "cont": {"<B hex>": [n, label, median lead, n_fast]}}}}}
n_fast = continuations whose lead was at most FAST_LEAD frames. Env.string_guard reads it.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.state import block_name  # noqa: E402

FAST_LEAD = 8          # frames: shorter than this from first sight to contact cannot be stood up for on sight
BLOCKSTUN = (0x4A, 0x4B)
CONTACT = 0x46


def load(run: str):
    try:
        m = json.load(open(os.path.join(run, "meta.json")))
    except Exception:
        return None, None
    raws = []
    for c in sorted(glob.glob(os.path.join(run, "chunk_*.npz"))):
        try:
            with np.load(c) as z:
                if z["raw"].shape[1] >= 23:
                    raws.append(z["raw"])
        except Exception:
            pass
    return m, (np.concatenate(raws) if raws else None)


def scan(run: str):
    """[(base, trait, A, B, label, lead)] for every continuation while the bot blocked A, and [(base, trait, A)] for
    every A that ended there."""
    recs: list = []
    ends: list = []
    m, raw = load(run)
    if raw is None:
        return recs, ends
    oc = str(m.get("opp_char") or "")
    if not oc.startswith("char_"):
        return recs, ends
    base = oc[:-1] + "a"
    trait = str(m.get("opp_trait") or "*")
    me = int(m.get("player", 0) or 0)
    b, o = (1, 9) if me == 0 else (9, 1)
    oh = raw[:, 21 if me == 0 else 19].astype(np.int64) & 0xFFFFFFFF
    obr = raw[:, 22 if me == 0 else 20].astype(np.int64)
    mcls = (raw[:, b + 5].astype(np.int64) >> 8) & 0xFF
    ocls = (raw[:, o + 5].astype(np.int64) >> 8) & 0xFF
    fr = raw[:, 0].astype(np.int64)
    # every change of his move hash
    ch = np.flatnonzero(oh[1:] != oh[:-1]) + 1
    for s in ch:
        if s < 2 or s + 45 >= len(raw):
            continue
        A = int(oh[s - 1])
        if A == 0 or not np.isin(mcls[s - 1], BLOCKSTUN):
            continue
        key = (base, trait, A)
        B = int(oh[s])
        if B == 0 or not np.isin(ocls[s], (0x52, 0x53)):
            # A ended (idle or a non-attack) while the bot blocked it
            ends.append(key)
            continue
        if fr[min(len(fr) - 1, s + 40)] - fr[s] > 44:
            continue                       # skipped frames: no lead to trust
        c = None
        for k in range(s + 1, s + 40):
            if mcls[k] == CONTACT and mcls[k - 1] != CONTACT:
                c = k
                break
            if oh[k] != B:
                break
        v = int(obr[c - 1] if c is not None else obr[s])
        lab = block_name(v) if v >= 0 else "?"
        lead = (c - s) if c is not None else -1
        recs.append((base, trait, A, B, lab, lead))
    return recs, ends


def source(run: str) -> str:
    b = os.path.basename(run)
    if "_online" in b:
        return "online"
    if "_ht" in b:
        return "torment"
    return "copies"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for i, a in enumerate(sys.argv):            # values of --options are not positional
        if a in ("--minutes", "--copies", "--workers") and i + 1 < len(sys.argv) and sys.argv[i + 1] in args:
            args.remove(sys.argv[i + 1])
    dirs = (args[0] if args else str(ROOT / "data" / "runs")).split(",")
    out = Path(args[1]) if len(args) > 1 else ROOT / "data" / "moves" / "string_guard.json"
    minutes, copies, workers = 30.0, 3000, 1
    for i, a in enumerate(sys.argv):
        if a == "--minutes":
            minutes = float(sys.argv[i + 1])
        if a == "--copies":
            copies = int(sys.argv[i + 1])
        if a == "--workers":
            workers = int(sys.argv[i + 1])
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass
    online, cps = [], []
    for d in dirs:
        online += glob.glob(os.path.join(d, "*_online*"))
        cps += [r for r in glob.glob(os.path.join(d, "1*_s[0-9]"))
                if "_online" not in r and "_x_" not in os.path.basename(r)]
    online.sort(key=os.path.basename)
    cps = sorted(cps, key=os.path.basename)[-copies:]
    order = online + list(reversed(cps))
    # source -> (base, trait, A) -> B -> [n, labels, leads, n_fast]
    stats: dict = collections.defaultdict(lambda: collections.defaultdict(
        lambda: collections.defaultdict(lambda: [0, collections.Counter(), [], 0])))
    ends: dict = collections.defaultdict(collections.Counter)
    t0 = time.time()
    done = collections.Counter()
    trans = 0

    def add(run, recs, end):
        nonlocal trans
        src = source(run)
        done[src] += 1
        for base, trait, A, B, lab, lead in recs:
            st = stats[src][(base, trait, A)][B]
            st[0] += 1
            st[1][lab] += 1
            if lead >= 0:
                st[2].append(lead)
                if lead <= FAST_LEAD:
                    st[3] += 1
        trans += len(recs)
        for key in end:
            ends[src][key] += 1

    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            for run, (recs, end) in zip(order, pool.imap(scan, order, chunksize=4)):
                add(run, recs, end)
                if time.time() - t0 > minutes * 60:
                    pool.terminate()
                    break
    else:
        for run in order:
            if time.time() - t0 > minutes * 60:
                break
            add(run, *scan(run))
    from mkx.analysis.tables import move_name
    min_n = 6                                   # = Env.SG_MIN_N (env.py not imported here: it loads the game layer)
    res: dict = {"_meta": {"built": time.strftime("%Y-%m-%d %H:%M"), "runs": dict(done), "transitions": trans,
                           "fast_lead": FAST_LEAD, "source": ",".join(dirs),
                           "rule": f"each node from the first source with {min_n}+ blocked A's: online, copies, torment"}}
    keys = set()
    for src in stats:
        keys |= set(stats[src]) | set(ends[src])
    picked = collections.Counter()
    for key in keys:
        base, trait, A = key
        tot = {}
        for src in ("online", "copies", "torment"):
            tot[src] = sum(v[0] for v in stats[src].get(key, {}).values()) + ends[src].get(key, 0)
        src = next((x for x in ("online", "copies", "torment") if tot[x] >= min_n), None)
        if src is None:
            src = max(tot, key=tot.get)
        picked[src] += 1
        conts = stats[src].get(key, {})
        node = {"key": move_name(base, A), "n": tot[src], "src": src, "cont": {}}
        for B, (nb, labs, leads, fast) in sorted(conts.items(), key=lambda kv: -kv[1][0]):
            lab = labs.most_common(1)[0][0]
            node["cont"][f"{B:08x}"] = [nb, lab, float(np.median(leads)) if leads else -1.0, fast, move_name(base, B)]
        res.setdefault(base, {}).setdefault(trait, {})[f"{A:08x}"] = node
    res["_meta"]["nodes_by_source"] = dict(picked)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=0))
    print(f"{out}: {trans} transitions from {dict(done)} runs in {time.time() - t0:.0f} s; nodes by source {dict(picked)}")


if __name__ == "__main__":
    main()
