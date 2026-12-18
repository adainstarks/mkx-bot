"""Online A/B tests (12-07): which settings play each online fight, and the
numbers to judge them by.

An A/B file (data/ab/<name>.json) names the arms, each a label and the
train.py options it adds:

    {"name": "nets_1207",
     "arms": [{"arm": "h6m", "args": ["--weights", "weights/hellfire_h6m/latest.npz"]},
              {"arm": "h6o", "args": ["--weights", "weights/hellfire_h6o/latest.npz"]}]}

tools/takeover.py --ab FILE gives each fight the next arm of a shuffled block
(every block holds each arm once, in a random order from a seed it logs), so
the arms stay level in number whenever a block is finished and no arm is
always the first fight of a session. A fight that never got going (the bot on
the wrong side, no network, under 20 s) is played again with the same arm.
train.py records the A/B name and the arm in the run's meta.json ("ab",
"arm") next to the settings themselves ("weights", "mixup_margin").

12-09: an A/B file may also cross one factor over all the arms:

    "cross": {"name": "ps", "args": ["--post-stun-guard", "on"]}

Inside each arm the fights then come in shuffled off / on pairs (cross_cycles,
one ArmCycle per arm), the args added on the "on" fights, so the factor is
level inside every arm and the arms stay compared as before; train.py records
it ("ab_cross": "ps:on" / "ps:off", "ab_cross_block"). Judge the factor with
its own reader (tools/analysis/post_stun_ab.py for ps).

The judging numbers (tools/analysis/online_fights.py --ab NAME) come from
bootstrap_ci: runs are drawn again with replacement inside each arm, so the
interval reflects how much the result moves from fight to fight; a single
session's numbers are too few to decide anything (docs/HISTORY.md, 12-07).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np


def load_arms(path: str | Path) -> tuple[str, list[tuple[str, list[str]]]]:
    """(name, [(label, train.py args), ...]) from an A/B file; raises
    ValueError on anything malformed."""
    d = json.loads(Path(path).read_text())
    name = d.get("name")
    arms = d.get("arms")
    if not isinstance(name, str) or not name or any(c in name for c in " /\\"):
        raise ValueError(f"{path}: \"name\" must be a word (no spaces or slashes)")
    if not isinstance(arms, list) or len(arms) < 2:
        raise ValueError(f"{path}: \"arms\" must list at least two arms")
    out, seen = [], set()
    for a in arms:
        label, args = a.get("arm"), a.get("args", [])
        if not isinstance(label, str) or not label or any(c in label for c in " /\\"):
            raise ValueError(f"{path}: every arm needs an \"arm\" label (a word)")
        if label in seen:
            raise ValueError(f"{path}: arm {label!r} is listed twice")
        if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
            raise ValueError(f"{path}: arm {label!r}: \"args\" must be a list of strings")
        for bad in ("--ab", "--arm", "--name", "--pid", "--slot", "--takeover", "--online"):
            if bad in args:
                raise ValueError(f"{path}: arm {label!r} may not set {bad} (the takeover sets it)")
        seen.add(label)
        out.append((label, list(args)))
    return name, out


def load_cross(path: str | Path) -> tuple[str, list[str]] | None:
    """(name, train.py args) of the A/B file's crossed factor (12-09), None when
    it has none; raises ValueError on anything malformed, and when an arm sets
    one of the factor's own options (its "off" fights would not be off)."""
    d = json.loads(Path(path).read_text())
    c = d.get("cross")
    if c is None:
        return None
    if not isinstance(c, dict):
        raise ValueError(f'{path}: "cross" must be an object with a "name" and "args"')
    name, args = c.get("name"), c.get("args")
    if not isinstance(name, str) or not name or any(ch in name for ch in " /\\:"):
        raise ValueError(f'{path}: "cross" needs a "name" (a word, no colons)')
    if not isinstance(args, list) or not args or not all(isinstance(x, str) for x in args):
        raise ValueError(f'{path}: cross {name!r}: "args" must be a list of strings, not empty')
    opts = {x.split("=")[0] for x in args if x.startswith("--")}
    for bad in ("--ab", "--arm", "--ab-block", "--ab-cross", "--ab-cross-block", "--weights",
                "--name", "--pid", "--slot", "--takeover", "--online"):
        if bad in opts:
            raise ValueError(f"{path}: cross {name!r} may not set {bad}")
    for a in d.get("arms") or []:
        own = {x.split("=")[0] for x in a.get("args", []) if isinstance(x, str) and x.startswith("--")}
        if opts & own:
            raise ValueError(f"{path}: arm {a.get('arm')!r} sets {', '.join(sorted(opts & own))}, "
                             f"which cross {name!r} sets per fight")
    return name, list(args)


def weights_of(args: list[str], default: str) -> str:
    """The weights file an argument list picks (the last --weights, as argparse
    reads it), else `default`."""
    w = default
    for i, x in enumerate(args):
        if x == "--weights" and i + 1 < len(args):
            w = args[i + 1]
        elif x.startswith("--weights="):
            w = x.split("=", 1)[1]
    return w


class ArmCycle:
    """The next arm for each fight: shuffled blocks, each arm once per block.
    current() is the arm for the fight about to start; advance() after a
    fight that counted (not after a restart that played nothing)."""

    def __init__(self, labels: list[str], seed: int):
        self.labels = list(labels)
        self.seed = seed
        self.rng = random.Random(seed)
        self.block = 0
        self.pos = 0
        self.order = self._shuffled()
        self.counted = {k: 0 for k in self.labels}

    def _shuffled(self) -> list[str]:
        order = list(self.labels)
        self.rng.shuffle(order)
        return order

    def current(self) -> str:
        return self.order[self.pos]

    def advance(self) -> None:
        self.counted[self.current()] += 1
        self.pos += 1
        if self.pos == len(self.order):
            self.block += 1
            self.pos = 0
            self.order = self._shuffled()


def cross_cycles(labels: list[str], seed: int) -> dict[str, ArmCycle]:
    """The crossed factor's off / on order for each arm (12-09): one ArmCycle
    per arm, each with its own seed from the A/B's. Advance an arm's cycle
    when that arm's fight counted, before the arms' cycle moves on."""
    return {k: ArmCycle(["off", "on"], seed * 1009 + i + 1) for i, k in enumerate(labels)}


def bot_fits(n_moves: int) -> set[tuple[int, int]]:
    """The (inputs, moves) shapes this bot plays: with or without the extra block and with or without the habit
    block (12-18: the main net's habit version is 35 inputs wider, 279 with 78 moves; train.py reads a net's layout
    from its input width, mkx.features.layout_of, so every layout here plays)."""
    from .features import obs_size
    return {(obs_size(n_moves, extra, habits), n_moves) for extra in (False, True) for habits in (False, True)}


def check_weights(paths: list[str], fits: set[tuple[int, int]] | None = None) -> list[str]:
    """Problems with the arms' weight files: missing, unreadable (any error,
    a cut-off file included), not one of the shapes in `fits` ((inputs, moves)
    pairs this bot can play), or not the same shape as the others. Empty when
    all load."""
    from .policy import QPolicy
    out, shapes = [], {}
    for p in paths:
        try:
            pol = QPolicy.load(p)
        except FileNotFoundError:
            out.append(f"{p}: missing (has the sync brought it back yet?)")
            continue
        except Exception as e:                # a cut-off file is a BadZipFile or EOFError
            out.append(f"{p}: does not load ({type(e).__name__}: {e})")
            continue
        if fits is not None and (pol.obs_size, pol.n_actions) not in fits:
            out.append(f"{p}: does not fit this bot ({pol.obs_size} inputs / {pol.n_actions} moves; "
                       f"it plays {' or '.join(f'{i} / {n}' for i, n in sorted(fits))})")
            continue
        shapes[p] = (pol.obs_size, pol.n_actions)
    if len(set(shapes.values())) > 1:
        out.append("the networks differ in shape: " +
                   ", ".join(f"{p} {s[0]} inputs / {s[1]} moves" for p, s in shapes.items()))
    return out


def ratio(num: np.ndarray, den: np.ndarray) -> float:
    d = float(np.sum(den))
    return float(np.sum(num)) / d if d > 0 else float("nan")


def bootstrap_ci(cols: dict[str, np.ndarray], stat, n: int = 4000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float, float]:
    """(value, low, high) of stat(cols) over the runs, the interval from n
    redraws of the runs with replacement. cols: one value per run each."""
    k = len(next(iter(cols.values())))
    val = stat(cols)
    if k < 2:
        return val, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, k, k)
        draws[i] = stat({c: v[idx] for c, v in cols.items()})
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return val, float("nan"), float("nan")
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return val, float(lo), float(hi)


def bootstrap_diff(a: dict[str, np.ndarray], b: dict[str, np.ndarray], stat, n: int = 4000,
                   seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """(stat(b) - stat(a), low, high): both arms' runs redrawn on their own."""
    ka, kb = len(next(iter(a.values()))), len(next(iter(b.values())))
    val = stat(b) - stat(a)
    if ka < 2 or kb < 2:
        return val, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = np.empty(n)
    for i in range(n):
        ia, ib = rng.integers(0, ka, ka), rng.integers(0, kb, kb)
        draws[i] = stat({c: v[ib] for c, v in b.items()}) - stat({c: v[ia] for c, v in a.items()})
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return val, float("nan"), float("nan")
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return val, float(lo), float(hi)


def block_permutation_p(rows: list[dict], ref: str, other: str, stat, n: int = 5000,
                        seed: int = 0) -> float:
    """Two-sided p-value of stat(other) - stat(ref), from swapping the two arms' labels at
    random inside each block (the takeover's shuffled blocks, meta.json "ab_block"). Only the
    random part of the test is redrawn (which arm a fight got), so it holds however much the
    fights of one session or one opponent resemble each other. A run without a block is its
    own block and never moves, which only makes the test stricter. rows: dicts with "arm",
    "block" and the columns stat reads."""
    rs = [r for r in rows if r["arm"] in (ref, other)]
    if not rs:
        return float("nan")
    keys = [k for k in rs[0] if isinstance(rs[0][k], (int, float)) and not isinstance(rs[0][k], bool)]
    cols = {k: np.array([r[k] for r in rs], float) for k in keys}
    lab = np.array([r["arm"] == other for r in rs])
    blocks: dict = {}
    for i, r in enumerate(rs):
        blocks.setdefault(r.get("block") or f"run{i}", []).append(i)
    groups = [np.array(ix) for ix in blocks.values() if len(ix) > 1]

    def diff(m):
        return stat({k: v[m] for k, v in cols.items()}) - stat({k: v[~m] for k, v in cols.items()})

    d0 = diff(lab)
    if not np.isfinite(d0) or not groups:
        return float("nan") if not np.isfinite(d0) else 1.0
    rng = np.random.default_rng(seed)
    hits = 0
    m = lab.copy()
    for _ in range(n):
        for ix in groups:
            m[ix] = lab[ix][rng.permutation(len(ix))]
        d = diff(m)
        hits += bool(np.isfinite(d) and abs(d) >= abs(d0) - 1e-12)
    return (1 + hits) / (1 + n)


def aa_rates(rows: list[dict], stats: dict, n_assign: int = 300, n_boot: int = 1000,
             n_perm: int = 500, seed: int = 0) -> dict:
    """A/A check of the judging numbers: real runs (so no arm effect exists) get two fake arms
    the way the takeover deals them (consecutive runs paired into blocks, each pair's order at
    random), n_assign times. Per statistic: the share of splits whose 95% bootstrap interval
    leaves out zero, and whose randomization p is under 0.05. Both should come out near 5%;
    more means that method claims more certainty than the runs carry. rows: in time order."""
    rng = np.random.default_rng(seed)
    out = {k: [0, 0] for k in stats}
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and not isinstance(rows[0][k], bool)]
    for t in range(n_assign):
        rs = [dict(r) for r in rows]
        for b in range(0, len(rs), 2):
            pair = rs[b:b + 2]
            order = ["a", "b"] if rng.random() < 0.5 else ["b", "a"]
            for r, arm in zip(pair, order):
                r["arm"], r["block"] = arm, f"aa{b}"
        ca = {k: np.array([r[k] for r in rs if r["arm"] == "a"], float) for k in keys}
        cb = {k: np.array([r[k] for r in rs if r["arm"] == "b"], float) for k in keys}
        for name, f in stats.items():
            _, lo, hi = bootstrap_diff(ca, cb, f, n=n_boot, seed=int(rng.integers(1 << 30)))
            out[name][0] += bool(lo > 0 or hi < 0)
            p = block_permutation_p(rs, "a", "b", f, n=n_perm, seed=int(rng.integers(1 << 30)))
            out[name][1] += bool(p < 0.05)
    return {k: (v[0] / n_assign, v[1] / n_assign) for k, v in out.items()}


def with_weights(args: list[str], path: str) -> list[str]:
    """args with every --weights value replaced by path (one --weights added if none)."""
    out, i, seen = [], 0, False
    while i < len(args):
        x = args[i]
        if x == "--weights" and i + 1 < len(args):
            out += ["--weights", path]
            i += 2
            seen = True
            continue
        if x.startswith("--weights="):
            out.append(f"--weights={path}")
            seen = True
        else:
            out.append(x)
        i += 1
    return out if seen else out + ["--weights", path]


def snapshot_arms(arms: dict[str, list[str]], default: str, root: Path, stamp: str
                  ) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Freeze the arms' nets for one session: each arm playing a learner's latest.npz gets a
    copy of it, ab_<stamp>.npz in the same folder, taken now, and plays that copy all
    session (a learner going wrong mid-session cannot reach the fights; both arms are
    frozen at the same moment). Other weights files are left as they are.
    Returns (arms with the copies' paths, {arm: copy path relative to root})."""
    import shutil
    out, snaps = {}, {}
    for k, v in arms.items():
        w = weights_of(v, default)
        src = Path(root) / w
        if src.name == "latest.npz" and src.exists():
            dst = src.with_name(f"ab_{stamp}.npz")
            if not dst.exists():
                shutil.copy2(src, dst)
            rel = dst.relative_to(root).as_posix() if dst.is_relative_to(root) else str(dst)
            out[k], snaps[k] = with_weights(v, rel), rel
        else:
            out[k] = list(v)
    return out, snaps


SWITCH_FILE = Path("data") / "ab" / "switch.json"


def ab_switch(args, root: Path, path: Path | None = None) -> dict | None:
    """A takeover
    started with --ab deals its arms all session; restarting it to end the A/B would take its hook off his
    live game and need a hand-over. Instead train.py (a fresh one every match) reads the switch file
    (data/ab/switch.json: {"ab": <the A/B's name>, "weights": <the net to play, relative to root>, "since": ...}):
    a run the named A/B dealt plays those weights and is no longer that A/B's run (args.ab / arm / ab_block
    cleared, so the A/B's analysis ends at the switch; what the takeover dealt is returned for meta
    "ab_switched"). The crossed factor (--ab-cross and its options) stays as dealt. No file, another A/B,
    or any problem with the file: None, and the run plays as dealt (the switch never stops the bot)."""
    if not getattr(args, "ab", ""):
        return None
    f = Path(root) / (path or SWITCH_FILE)
    try:
        if not f.exists():
            return None
        sw = json.loads(f.read_text(encoding="utf-8"))
        if sw.get("ab") != args.ab:
            return None
        w = str(sw["weights"])
        if not (Path(root) / w).is_file():
            print(f"A/B switch: {w} is missing, this run plays as dealt", flush=True)
            return None
    except Exception as e:                    # noqa: BLE001 - never stop the bot over the switch file
        print(f"A/B switch: {f} unreadable ({e!r}), this run plays as dealt", flush=True)
        return None
    out = {"ab": args.ab, "arm": args.arm, "ab_block": args.ab_block, "weights_dealt": str(args.weights),
           "weights": w, "since": str(sw.get("since", ""))}
    args.weights, args.ab, args.arm, args.ab_block = w, "", "", ""
    print(f"A/B switch: {out['ab']} ended ({sw.get('since', '')}); this run plays {w}", flush=True)
    return out


LIVE_FILE = Path("data") / "ab" / "live_args.json"


def live_args(args, root: Path, path: Path | None = None) -> list[str]:
    """The takeover hands every match's train.py the same
    options all session, and restarting it takes its hook off his live game. The live-args file
    (data/ab/live_args.json: {"name": <the takeover's --name, online_nf>, "args": [train.py options], "since": ...})
    adds its options to every later train.py of that run name played with --online (after the takeover's own,
    so they win; train.py parses again and records them in meta "live_args"). Not online, another name, no
    file or anything wrong with it: none (the run plays as the takeover set it; never stops the bot)."""
    if not getattr(args, "online", False):
        return []
    f = Path(root) / (path or LIVE_FILE)
    try:
        if not f.exists():
            return []
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("name") != getattr(args, "name", None):
            return []
        extra = d.get("args")
        if not isinstance(extra, list) or not extra or not all(isinstance(x, str) for x in extra):
            print(f"live args: {f} has no list of options, this run plays without them", flush=True)
            return []
    except Exception as e:                    # noqa: BLE001 - never stop the bot over the live-args file
        print(f"live args: {f} unreadable ({e!r}), this run plays without them", flush=True)
        return []
    print(f"live args ({d.get('since', '')}): {' '.join(extra)}", flush=True)
    return list(extra)
