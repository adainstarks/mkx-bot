"""The part that learns: reads recorded fights, trains a Q-network, and keeps
writing its latest weights where the game-side loop picks them up.

    python -m mkx.learner --runs data/runs --out weights/latest.npz

It only needs files, so it runs equally well on this PC next to the game or
on the cluster with the run folders copied over.

Method: Double DQN over macro decisions, with a dueling head, n-step returns,
LayerNorm and a small ensemble whose minimum is the learning target (the last
two keep value estimates from running away when a small pile of data is
reused many times). Reward is damage dealt minus damage taken, in life bars
x10. Time is discounted per game frame, so long and short macros compare.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .actions import STARTER, action_set
from .dataset import RunFinder, RunLoader, read_meta
from .features import VERSION as FEATURE_VERSION, VERSION_EXTRA


class QNet(nn.Module):
    """Dueling MLP: (linear, LayerNorm, ReLU) x depth -> value + advantages."""

    def __init__(self, obs_size: int, n_actions: int, hidden: int = 256, depth: int = 2):
        super().__init__()
        self.linears = nn.ModuleList()
        self.norms = nn.ModuleList()
        d = obs_size
        for _ in range(depth):
            self.linears.append(nn.Linear(d, hidden))
            self.norms.append(nn.LayerNorm(hidden))
            d = hidden
        self.v = nn.Linear(d, 1)
        self.a = nn.Linear(d, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for lin, norm in zip(self.linears, self.norms):
            h = F.relu(norm(lin(h)))
        a = self.a(h)
        return self.v(h) + a - a.mean(dim=1, keepdim=True)

    def load_arrays(self, w: dict, prefix: str = "") -> None:
        """Inverse of export (weights saved by the learner or tools/grow_net.py)."""
        with torch.no_grad():
            for i, (lin, norm) in enumerate(zip(self.linears, self.norms)):
                lin.weight.copy_(torch.from_numpy(np.asarray(w[f"{prefix}w{i}"])))
                lin.bias.copy_(torch.from_numpy(np.asarray(w[f"{prefix}b{i}"])))
                norm.weight.copy_(torch.from_numpy(np.asarray(w[f"{prefix}g{i}"])))
                norm.bias.copy_(torch.from_numpy(np.asarray(w[f"{prefix}c{i}"])))
            self.v.weight.copy_(torch.from_numpy(np.asarray(w[f"{prefix}wv"])).view(1, -1))
            self.v.bias.copy_(torch.from_numpy(np.asarray(w[f"{prefix}bv"])).view(1))
            self.a.weight.copy_(torch.from_numpy(np.asarray(w[f"{prefix}wa"])))
            self.a.bias.copy_(torch.from_numpy(np.asarray(w[f"{prefix}ba"])))

    def export(self, prefix: str = "") -> dict[str, np.ndarray]:
        out = {}
        for i, (lin, norm) in enumerate(zip(self.linears, self.norms)):
            out[f"{prefix}w{i}"] = lin.weight.detach().cpu().numpy()
            out[f"{prefix}b{i}"] = lin.bias.detach().cpu().numpy()
            out[f"{prefix}g{i}"] = norm.weight.detach().cpu().numpy()
            out[f"{prefix}c{i}"] = norm.bias.detach().cpu().numpy()
        out[f"{prefix}wv"] = self.v.weight.detach().cpu().numpy()[0]
        out[f"{prefix}bv"] = self.v.bias.detach().cpu().numpy()[0]
        out[f"{prefix}wa"] = self.a.weight.detach().cpu().numpy()
        out[f"{prefix}ba"] = self.a.bias.detach().cpu().numpy()
        return out


class Ensemble(nn.Module):
    """A few Q-networks trained side by side. Acting uses their average;
    learning targets use their minimum."""

    def __init__(self, k: int, obs_size: int, n_actions: int, hidden: int, depth: int):
        super().__init__()
        self.nets = nn.ModuleList(QNet(obs_size, n_actions, hidden, depth)
                                  for _ in range(k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # [k, batch, actions]
        return torch.stack([n(x) for n in self.nets])

    def export(self) -> dict[str, np.ndarray]:
        out = {"ensemble": np.array(len(self.nets))}
        for i, n in enumerate(self.nets):
            out.update(n.export(f"n{i}_"))
        return out


class NStep:
    """Builds n-step transitions from one run's stream, holding back the last
    n-1 until the frames after them have arrived."""

    def __init__(self, n: int, gamma_frame: float, reward_scale: float):
        self.n, self.g, self.scale = n, gamma_frame, reward_scale
        self.carry: dict[str, np.ndarray] | None = None

    def feed(self, new: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
        if "cut" not in new:
            new = {**new, "cut": np.zeros(len(new["action"]), dtype=bool)}
        if self.carry is not None:
            new = {k: np.concatenate([self.carry[k], new[k]]) for k in new}
        L = len(new["action"])
        rew, frm, cut = new["reward"], new["frames"], new["cut"]
        rets, discs, last = [], [], []
        for i in range(L):
            ret, elapsed, done = 0.0, 0.0, False
            for j in range(self.n):
                if i + j >= L:
                    break
                ret += (self.g ** elapsed) * float(rew[i + j]) * self.scale
                elapsed += float(frm[i + j])
                if cut[i + j] or j == self.n - 1:
                    done = True
                    break
            if not done:
                break                    # needs decisions that have not arrived yet
            rets.append(ret)
            discs.append(self.g ** elapsed)
            last.append(i + j)
        m = len(rets)
        if m == 0:
            self.carry = new
            return None
        out = {
            "obs": new["obs"][:m],
            "action": new["action"][:m],
            "ret": np.asarray(rets, dtype=np.float32),
            "disc": np.asarray(discs, dtype=np.float32),
            "next_obs": new["next_obs"][np.asarray(last)],
        }
        if "next_mask" in new:
            out["next_mask"] = new["next_mask"][np.asarray(last)]
        self.carry = {k: v[m:] for k, v in new.items()}
        return out


class Replay:
    def __init__(self, obs_size: int, capacity: int = 2_000_000, keep_online: bool = False,
                 mask_actions: int = 0, opp_floor: int = 0):
        self.cap = capacity
        # per-matchup floor (--opp-floor, 12-07): a slot holding a matchup's
        # decision is skipped by writes of other matchups while that matchup
        # has opp_floor slots or fewer, so a matchup the copies stop playing
        # keeps its newest opp_floor decisions instead of leaving the ring.
        # group = matchup id per slot (-1: not counted, e.g. demonstrations,
        # kept online games, runs before --floor-since)
        self.opp_floor = opp_floor
        self.group = np.full(capacity, -1, dtype=np.int32)
        self.group_ids: dict[str, int] = {}
        self.group_count: list[int] = []
        # masked targets (--masked-targets, 12-05): per decision, the moves the
        # bot could pick on its next state (mkx/target_mask.py); all allowed
        # where a transition came without one
        self.next_mask = np.ones((capacity, mask_actions), dtype=bool) if mask_actions else None
        self.last_idx: np.ndarray | None = None     # the rows the last sample() drew
        self.n = 0
        self.obs = np.zeros((capacity, obs_size), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_size), dtype=np.float32)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.ret = np.zeros(capacity, dtype=np.float32)
        self.disc = np.zeros(capacity, dtype=np.float32)
        self.demo = np.zeros(capacity, dtype=bool)
        self.demo_idx: list[int] = []             # positions of demonstration data
        # online games against people (--online-frac, 12-04): with keep_online
        # they get a share of every batch and are never overwritten, like
        # demonstrations; without it they are ordinary play
        self.keep_online = keep_online
        self.online = np.zeros(capacity, dtype=bool)
        self.online_idx: list[int] = []
        self._w = 0
        # decisions ever added; the ring keeps the newest `cap`. The update
        # budget counts these: replay.n stops at cap, and with it the budget
        # used to (12-04: learner 88385 would have stopped at 8M updates
        # however much new play came in)
        self.added = 0

    def group_id(self, key: str | None) -> int:
        """the matchup id for a run's floor key (-1 with no floor or no key)"""
        if not self.opp_floor or not key:
            return -1
        g = self.group_ids.get(key)
        if g is None:
            g = self.group_ids[key] = len(self.group_count)
            self.group_count.append(0)
        return g

    def floor_kept(self) -> tuple[int, int]:
        """(matchups at or under the floor, the slots they hold)"""
        low = [c for c in self.group_count if c <= self.opp_floor]
        return len(low), sum(low)

    def _floored(self, w: int, group: int) -> bool:
        """slot w holds another matchup's decision and that matchup is down
        to its floor (a write of the same matchup may replace it: its count
        stays the same)"""
        g = int(self.group[w])
        return g >= 0 and g != group and self.group_count[g] <= self.opp_floor

    def add(self, t: dict[str, np.ndarray], demo: bool = False, online: bool = False,
            group: int = -1) -> None:
        online = online and self.keep_online and not demo
        if demo or online or not self.opp_floor:
            group = -1                             # kept anyway, or no floor
        for i in range(len(t["action"])):          # ring buffer
            w = self._w
            # Play never overwrites a demonstration: skip its slot. Human runs
            # load last, so the ring reaches them after `cap` new decisions;
            # before 12-04 they were overwritten there and the batch share
            # meant for human play drew those bot decisions. Kept online
            # games are skipped by every write. (A demo over a demo keeps
            # its entry.) With --opp-floor, a slot of another matchup that is
            # down to its floor is skipped too.
            skipped = 0
            while skipped < self.cap and (self.online[w] or (self.demo[w] and not demo)
                                          or self._floored(w, group)):
                w, skipped = (w + 1) % self.cap, skipped + 1
            if skipped >= self.cap:
                return                             # nothing but kept data
            old = int(self.group[w])
            if old >= 0:
                self.group_count[old] -= 1
            self.group[w] = group
            if group >= 0:
                self.group_count[group] += 1
            if demo and not self.demo[w]:
                self.demo_idx.append(w)
            if online:
                self.online_idx.append(w)          # (slots already kept were skipped)
            self.obs[w] = t["obs"][i]
            self.next_obs[w] = t["next_obs"][i]
            if self.next_mask is not None:
                self.next_mask[w] = t["next_mask"][i] if "next_mask" in t else True
            self.action[w] = t["action"][i]
            self.ret[w] = t["ret"][i]
            self.disc[w] = t["disc"][i]
            self.demo[w] = demo
            self.online[w] = online
            self._w = (w + 1) % self.cap
            self.n = min(self.n + 1, self.cap)
            self.added += 1

    def sample(self, batch: int, rng: np.random.Generator, recent_frac: float = 0.25,
               recent: int = 20_000, demo_frac: float = 0.0, demo_pool=None,
               online_frac: float = 0.0):
        """Mostly uniform, with a share drawn from the newest data so fresh
        experience is seen soon after it arrives, a share of demonstrations
        (human play) so the bot keeps learning from them, and optionally a
        share of its online games against people."""
        idx = rng.integers(0, self.n, size=batch)
        k = int(batch * recent_frac)
        if k and recent < self.n < self.cap:
            idx[:k] = rng.integers(self.n - recent, self.n, size=k)
        pool = self.demo_idx if demo_pool is None else demo_pool
        kd = int(round(batch * demo_frac))
        if kd and len(pool):
            idx[batch - kd:] = np.asarray(pool)[rng.integers(0, len(pool), size=kd)]
        else:
            kd = 0
        ko = min(int(round(batch * online_frac)), batch - kd)
        if ko and self.online_idx:
            idx[batch - kd - ko:batch - kd] = np.asarray(self.online_idx)[
                rng.integers(0, len(self.online_idx), size=ko)]
        self.last_idx = idx
        return (torch.from_numpy(self.obs[idx]), torch.from_numpy(self.action[idx]),
                torch.from_numpy(self.ret[idx]), torch.from_numpy(self.disc[idx]),
                torch.from_numpy(self.next_obs[idx]), torch.from_numpy(self.demo[idx]))


def is_clone_run(meta: dict) -> bool:
    """A training run against a P2 clone (tools/train_copies.py names the
    opponent 'clone <character>:<variation> (<model>)')."""
    return str(meta.get("opp") or "").startswith("clone ")


def masked_best(q_next: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Double DQN's choice on the next states [batch, 1]: the online net's
    best move among those the bot could pick there (mask [batch, actions];
    a row with none allowed falls back to all moves)."""
    if mask is not None:
        mask = mask | ~mask.any(dim=1, keepdim=True)
        q_next = q_next.masked_fill(~mask, float("-inf"))
    return q_next.argmax(dim=1, keepdim=True)


def same_character(a: str, b: str | None) -> bool | None:
    """'char_scorpion_b' vs 'char_scorpion_a' -> True (skins differ, the
    character is the same). None when either is unknown."""
    if not a or not b:
        return None
    return a.rsplit("_", 1)[0] == b.rsplit("_", 1)[0]


def floor_key(meta: dict) -> str | None:
    """the matchup a run's decisions count toward for --opp-floor: the
    opponent's character (skins dropped) and variation, e.g.
    'char_triborg:1'; None when the run does not say who the opponent was"""
    opp = str(meta.get("opp_char") or "")
    if not opp:
        return None
    return f"{opp.rsplit('_', 1)[0]}:{meta.get('opp_trait')}"


def save_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:      # the actor is reading it right now
            time.sleep(0.05)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="data/runs",
                    help="folder(s) of run folders, comma-separated, e.g. data/runs,data/human_runs")
    ap.add_argument("--out", default="weights/latest.npz")
    ap.add_argument("--variation", default="",
                    help="e.g. Ninjitsu (default: the newest run's)")
    ap.add_argument("--character", default="",
                    help="e.g. char_scorpion_a (default: the newest run's character)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--ensemble", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--nstep", type=int, default=5)
    ap.add_argument("--gamma-frame", type=float, default=0.996,
                    help="discount per game frame (0.996 ~ 4 s horizon)")
    ap.add_argument("--reward-scale", type=float, default=10.0)
    ap.add_argument("--q-max", type=float, default=15.0,
                    help="targets are clipped to +-this (1.5 life bars at scale 10)")
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--utd", type=float, default=4.0,
                    help="at most this many updates per recorded decision (the buffer's "
                         "contents at the start, then every decision added)")
    ap.add_argument("--capacity", type=int, default=2_000_000,
                    help="replay buffer size in decisions (small values for tests)")
    ap.add_argument("--online-frac", type=float, default=0.0,
                    help="share of every batch drawn from online games against people "
                         "(runs with \"online\": true); they are then never overwritten. "
                         "0 = they are ordinary play (12-04: off until a test shows it helps)")
    ap.add_argument("--online-since", default="",
                    help="leave out online runs (\"online\": true) recorded before this stamp, "
                         "compared with the start of the run name like --since; human "
                         "demonstrations and offline runs are not affected. 12-07: in the online "
                         "runs before the 12-05 input fixes (1205_0902) the game did not carry out "
                         "the moves that were recorded, and in the 12-04 runs played without the "
                         "tick clock about a fifth of the recorded damage was rollback flicker (a "
                         "hit shown, then taken back); since then under 1%")
    ap.add_argument("--persons-online", action="store_true",
                    help="runs against a stand-in (meta p2_person: mkx/person.py, recorded opponents replayed on a copy) "
                         "count as games against people for --online-frac. 12-11: the h1p learner, trained on them")
    ap.add_argument("--persons-since", default="",
                    help="with --persons-online: leave out stand-in runs recorded before this stamp")
    ap.add_argument("--opp-floor", type=int, default=0,
                    help="keep at least this many decisions per matchup (opponent character and "
                         "variation) in the replay buffer: while a matchup holds this many or "
                         "fewer, other matchups' decisions skip its slots. 0 = off. 12-07: the "
                         "buffer keeps the newest 2M decisions, about 3 days of play; a matchup "
                         "the copies stop playing leaves it in that time (five had left by 12-07)")
    ap.add_argument("--floor-since", default="",
                    help="only bot runs from this stamp on count toward --opp-floor and are kept "
                         "by it (compared with the start of the run name like --since); older "
                         "runs are overwritten as usual. Use 1205_0902: before the 12-05 input "
                         "fixes the game did not carry out 12-26%% of the recorded attack presses")
    ap.add_argument("--skip-runs", default="",
                    help="comma-separated run names to leave out (held-out tests)")
    ap.add_argument("--skip-clones", action="store_true",
                    help="leave out bot runs against a P2 clone (meta opp 'clone ...'). 12-06: the "
                         "network is told the opponent's character and variation only, so a clone "
                         "and the game AI of the same fighter look alike to it; the clones barely "
                         "fought back (worstmm: 803-0 in virtual rounds, 78-84% of their frames in "
                         "hit reactions) and their fights taught it that spears land (Kitana "
                         "Assassin since 03:58: 754 clone spears at 0.12 of a bar, 292 Very Hard "
                         "ones at 0.015), in the very matchups the clones were picked for")
    ap.add_argument("--follow-runs", choices=("all", "only", "skip"), default="all",
                    help="runs a partner recorded (train.py --follow, meta 'follow': player 2 of a "
                         "copy on its own net, in step with the bot): all = like any run; only = "
                         "these and nothing else (no other bot runs, no human demonstrations); skip "
                         "= leave them out. 12-12 (docs/PARTNERS.md): the exploiter's learner "
                         "(hellfire_x1) trains on its own fights against the bot alone")
    ap.add_argument("--follow-demos", action="store_true",
                    help="12-15 (the superexploiters): with --follow-runs only, keep the human demonstrations "
                         "too (people's online play as the character, tools/person_demos.py)")
    ap.add_argument("--since", default="",
                    help="leave out bot runs recorded before this stamp, compared with the start "
                         "of the run name (MMDD_HHMMSS, e.g. 1205_0511; same year only); human "
                         "demonstrations are always kept. 12-05: runs before the input fixes "
                         "recorded moves the game never carried out")
    ap.add_argument("--hidden-only-since", default="",
                    help="bot runs recorded from this stamp on (compared with the start of the run "
                         "name like --since) are kept only if their frames were hidden per run (meta "
                         "hide_regime 'auto', the k = 0 draws included: train.py --hide-frames auto); "
                         "earlier runs and human demonstrations load as usual. 12-08: the h6a learner "
                         "of the A + B + C tournament (docs/HISTORY.md) learns only from play where the "
                         "bot saw his starts late")
    ap.add_argument("--no-catchup", action="store_true",
                    help="the update budget counts only decisions added after the first load (utd "
                         "per new decision), not the ones the first load put in the buffer; the "
                         "starting net is published at once. 12-08, h6a: it starts from a trained "
                         "net (--init) whose learner already went through those runs")
    ap.add_argument("--stale-moves", default="",
                    help="JSON file {move name: stamp (MMDD_HHMM)}: bot runs recorded before a "
                         "move's stamp keep none of its decisions (left out like moves not in the "
                         "list). 12-06: conversions, jump-ins and jump attacks changed what those "
                         "moves do; the old outcomes held their values down. Human demonstrations "
                         "are kept.")
    ap.add_argument("--max-updates", type=int, default=0,
                    help="stop after this many updates (0 = no limit; A/B tests)")
    ap.add_argument("--min-data", type=int, default=1000)
    ap.add_argument("--export-every", type=float, default=20.0, help="seconds")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--device", default="auto", help="cpu, cuda or auto (cuda when there is one)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop-after", type=float, default=0.0,
                    help="stop after this many minutes (0 = run until killed)")
    ap.add_argument("--once", action="store_true",
                    help="train on what is there until the update budget is used, then exit")
    # learning from demonstrations (runs with "bot": "human" in meta.json), the
    # recipe of Deep Q-learning from Demonstrations (Hester et al. 2018)
    ap.add_argument("--pretrain", type=int, default=0,
                    help="updates on demonstrations alone before anything else")
    ap.add_argument("--pretrain-only", action="store_true",
                    help="pretrain, report how well it predicts held-out human choices, exit")
    ap.add_argument("--demo-frac", type=float, default=0.25,
                    help="share of every batch drawn from demonstrations")
    ap.add_argument("--margin", type=float, default=0.8,
                    help="large-margin loss: the human's choice must score this much above others")
    ap.add_argument("--lambda-demo", type=float, default=1.0)
    ap.add_argument("--extra-features", action="store_true",
                    help="observations with the extra block (mkx/features.py, 12-04): the opponent's "
                         "move from the game's data, the bot's own move, the opponent's character")
    ap.add_argument("--masked-targets", action="store_true",
                    help="Double DQN target's best next move only among the moves the bot could pick"
                         " there (its act-time masks rebuilt from the recorded rows, mkx/target_mask.py)")
    ap.add_argument("--init", default="",
                    help="start from these weights (same move list, e.g. from tools/grow_net.py)")
    args = ap.parse_args()
    args.variation = args.variation.replace("_", " ")   # 12-15: "Dragon_Breath" (sbatch's ARGS splits at spaces)

    torch.set_num_threads(args.threads)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                       if args.device == "auto" else args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    runs_roots = [Path(r) for r in args.runs.split(",") if r]
    out = Path(args.out)
    character = args.character or None
    variation = args.variation or None
    pretrained = 0                        # updates spent pretraining (not budgeted)
    budget_base: int | None = None        # decisions dropped by the first load (not budgeted)
    skip_runs = {s.strip() for s in args.skip_runs.split(",") if s.strip()}
    stale_moves = {}
    if args.stale_moves:
        stale_moves = json.loads(Path(args.stale_moves).read_text())
        print(f"learner: {len(stale_moves)} stale moves (decisions left out of bot runs before "
              f"{min(stale_moves.values())}..{max(stale_moves.values())})", flush=True)
    imitation = {}

    macros: list[str] | None = None
    skipped: set[Path] = set()
    follow_left_out = follow_said = 0     # --follow-runs: runs left out so far, and the count last printed
    loaders: dict[Path, tuple[RunLoader, NStep]] = {}
    replay: Replay | None = None
    net = target = opt = None
    updates = 0
    log_path = out.parent / "learner_log.jsonl"
    stop_file = Path("STOP_LEARNER")      # create this file to end the learner
    stop_file.unlink(missing_ok=True)
    t_start = time.time()
    t_export = 0.0
    loss_ema = q_ema = None

    def publish() -> None:
        w = net.export()
        w["step"] = np.array(updates)
        w["features"] = np.array(VERSION_EXTRA if args.extra_features else FEATURE_VERSION)
        save_atomic(out, w)
        rec = {"t": round(time.time() - t_start, 1), "data": replay.n, "added": replay.added,
               "demos": len(replay.demo_idx), "online": len(replay.online_idx), "updates": updates,
               "loss": round(loss_ema or 0.0, 5), "q": round(q_ema or 0.0, 4),
               "runs": len(loaders), "masked_targets": bool(args.masked_targets), **imitation}
        if args.opp_floor:                    # matchups, how many are down to the floor, their slots
            low, kept = replay.floor_kept()
            rec["floor"] = [len(replay.group_count), low, kept]
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"learner: {rec}", flush=True)

    if args.opp_floor:
        print(f"learner: per-matchup floor {args.opp_floor} decisions"
              + (f" (bot runs from {args.floor_since} on)" if args.floor_since else ""), flush=True)
    print(f"learner: watching {', '.join(map(str, runs_roots))}, writing {out}", flush=True)
    finders = {root: RunFinder(root) for root in runs_roots}    # 12-12: not a glob of every run each pass
    while True:
        # -- take in new data ------------------------------------------------
        found = [r for root in runs_roots for r in finders[root]()]
        if macros is None and found:
            # train for the current move list of the newest run's character;
            # runs that used a subset of it are re-indexed by name, anything
            # else is skipped
            newest = read_meta(found[-1])
            character = args.character or newest["me"]
            variation = args.variation or newest.get("variation") or None
            macros = [m.name for m in action_set(character, variation)]
            print(f"learner: training {character} ({variation}), {len(macros)} macros", flush=True)
        for run in found:
            if run not in loaders and run not in skipped:
                if run.name in skip_runs:
                    print(f"learner: skipping {run.name} (held out)", flush=True)
                    skipped.add(run)
                    continue
                meta = read_meta(run) or {}
                if (args.follow_runs != "all" and bool(meta.get("follow")) != (args.follow_runs == "only")
                        and not (args.follow_demos and meta.get("bot") == "human")):
                    follow_left_out += 1      # counted, not a line each: thousands of runs with 'only'
                    skipped.add(run)
                    continue
                if args.skip_clones and meta.get("bot") != "human" and is_clone_run(meta):
                    print(f"learner: skipping {run.name} (a clone fight: {meta.get('opp')})", flush=True)
                    skipped.add(run)
                    continue
                if args.since and meta.get("bot") != "human" and run.name[:len(args.since)] < args.since:
                    print(f"learner: skipping {run.name} (before --since {args.since})", flush=True)
                    skipped.add(run)
                    continue
                if (args.online_since and meta.get("online") and meta.get("bot") != "human"
                        and run.name[:len(args.online_since)] < args.online_since):
                    print(f"learner: skipping {run.name} (an online run before --online-since "
                          f"{args.online_since})", flush=True)
                    skipped.add(run)
                    continue
                if args.persons_since and meta.get("p2_person") and run.name[:len(args.persons_since)] < args.persons_since:
                    print(f"learner: skipping {run.name} (a stand-in run before --persons-since "
                          f"{args.persons_since})", flush=True)
                    skipped.add(run)
                    continue
                if (args.hidden_only_since and meta.get("bot") != "human"
                        and run.name[:len(args.hidden_only_since)] >= args.hidden_only_since
                        and meta.get("hide_regime") != "auto"):
                    print(f"learner: skipping {run.name} (from {args.hidden_only_since} on, "
                          f"hidden-frame runs only; hide_regime {meta.get('hide_regime')})", flush=True)
                    skipped.add(run)
                    continue
                if same_character(meta.get("me", ""), character) is False:
                    # another character's play (human runs): its move names
                    # overlap ('1', 'block' ...) but the moves are not the same
                    print(f"learner: skipping {run.name} ({meta.get('me')} is not {character})",
                          flush=True)
                    skipped.add(run)
                    continue
                if variation and meta.get("variation") != variation:
                    # same names, different moves: Ninjitsu's b+2 is a sword
                    # slash, Hellfire's is a punch
                    print(f"learner: skipping {run.name} (variation "
                          f"{meta.get('variation', 'not recorded')}, not {variation})", flush=True)
                    skipped.add(run)
                    continue
                stale = None
                if stale_moves and meta.get("bot") != "human":
                    stale = {m for m, s in stale_moves.items() if run.name[:len(s)] < s}
                try:
                    ld = RunLoader(run, macros, extra=args.extra_features,
                                   mask_for=(character, variation) if args.masked_targets else None,
                                   stale=stale)
                except ValueError as e:
                    print(f"learner: skipping {e}", flush=True)
                    skipped.add(run)
                    continue
                # the matchup this run's decisions count toward (--opp-floor):
                # bot runs only, from --floor-since on
                ld.floor_key = (floor_key(meta) if args.opp_floor and meta.get("bot") != "human"
                                and run.name[:len(args.floor_since)] >= args.floor_since else None)
                loaders[run] = (ld, NStep(args.nstep, args.gamma_frame, args.reward_scale))
        if follow_left_out != follow_said:
            print(f"learner: --follow-runs {args.follow_runs}: {follow_left_out} runs left out so far",
                  flush=True)
            follow_said = follow_left_out
        for ld, ns in loaders.values():
            new = ld.poll()
            if ld.dead and not getattr(ld, "dead_said", False):
                ld.dead_said = True
                print(f"learner: {ld.dir.name}: decisions in a dead fight left out", flush=True)
            t = ns.feed(new) if new is not None else None
            if t is None:
                continue
            is_demo = ld.meta.get("bot") == "human"
            if replay is None:
                obs_size = t["obs"].shape[1]
                replay = Replay(obs_size, args.capacity, keep_online=args.online_frac > 0,
                                mask_actions=len(macros) if args.masked_targets else 0,
                                opp_floor=args.opp_floor)
                shape = (args.ensemble, obs_size, len(macros), args.hidden, args.depth)
                net, target = Ensemble(*shape).to(dev), Ensemble(*shape).to(dev)
                if args.init:
                    w0 = dict(np.load(args.init))
                    for i, qn in enumerate(net.nets):
                        qn.load_arrays(w0, f"n{i}_")
                    print(f"learner: started from {args.init}", flush=True)
                target.load_state_dict(net.state_dict())
                # a demonstration of a plain starter (2,1) says nothing against
                # the moves that extend it (R_aura_21): leave those out of the
                # large-margin loss
                compat = torch.zeros(len(macros), len(macros), dtype=torch.bool)
                for j, name in enumerate(macros):
                    st = STARTER.get(name)
                    if st in macros:
                        compat[macros.index(st), j] = True
                compat = compat.to(dev)
                opt = torch.optim.Adam(net.parameters(), lr=args.lr)
                print(f"learner: obs {obs_size}, {len(macros)} macros, on {dev}, "
                      f"{sum(p.numel() for p in net.parameters())} weights", flush=True)
            replay.add(t, demo=is_demo, online=bool(ld.meta.get("online") or (args.persons_online and ld.meta.get("p2_person"))),
                       group=replay.group_id(getattr(ld, "floor_key", None)))

        if replay is None or (replay.n < args.min_data and not replay.demo_idx):
            if args.once:
                raise SystemExit("not enough data")
            time.sleep(2.0)
            continue

        def step(demo_frac: float, demo_pool=None) -> None:
            """One update: Double DQN loss on everything, plus the
            large-margin loss on demonstration samples (the human's choice
            must score at least `margin` above every other move)."""
            nonlocal updates, loss_ema, q_ema
            obs, act, ret, disc, nxt, dem = replay.sample(args.batch, rng, demo_frac=demo_frac,
                                                          demo_pool=demo_pool,
                                                          online_frac=args.online_frac)
            obs, act, ret, disc, nxt, dem = (x.to(dev, non_blocking=True)
                                             for x in (obs, act, ret, disc, nxt, dem))
            with torch.no_grad():
                nmask = (torch.from_numpy(replay.next_mask[replay.last_idx]).to(dev)
                         if replay.next_mask is not None else None)
                best = masked_best(net(nxt).mean(dim=0), nmask)
                tq = target(nxt).min(dim=0).values.gather(1, best).squeeze(1)
                y = (ret + disc * tq).clamp(-args.q_max, args.q_max)
            qs = net(obs)                                    # [k, batch, actions]
            sel = act.view(1, -1, 1).expand(qs.shape[0], -1, 1)
            q = qs.gather(2, sel).squeeze(2)
            loss = F.smooth_l1_loss(q, y.unsqueeze(0).expand_as(q))
            if dem.any():
                margins = torch.full_like(qs, args.margin).scatter_(2, sel, 0.0)
                margins.masked_fill_(compat[act].unsqueeze(0), -1e4)
                je = (qs + margins).max(dim=2).values - q    # >= 0, 0 when the human's move wins
                loss = loss + args.lambda_demo * je[:, dem].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            with torch.no_grad():
                for p, tp in zip(net.parameters(), target.parameters()):
                    tp.lerp_(p, args.tau)
            updates += 1
            lv, qv = loss.item(), q.mean().item()
            loss_ema = lv if loss_ema is None else 0.99 * loss_ema + 0.01 * lv
            q_ema = qv if q_ema is None else 0.99 * q_ema + 0.01 * qv

        def agreement(positions) -> dict:
            """How often the network's top move is the human's choice."""
            if not len(positions):
                return {}
            pos = np.asarray(positions)
            with torch.no_grad():
                qm = net(torch.from_numpy(replay.obs[pos]).to(dev)).mean(dim=0)
            a = torch.from_numpy(replay.action[pos]).to(dev)
            top3 = qm.topk(3, dim=1).indices
            return {"top1": round(float((qm.argmax(1) == a).float().mean()), 3),
                    "top3": round(float((top3 == a.view(-1, 1)).any(1).float().mean()), 3)}

        # -- pretraining on demonstrations ------------------------------------
        if args.pretrain and not pretrained and replay.demo_idx:
            demos = list(replay.demo_idx)
            cut_at = int(len(demos) * 0.8)              # last 20% of each run's order held out
            train_pool, held = demos[:cut_at], demos[cut_at:]
            common = np.bincount(replay.action[np.asarray(train_pool)]).argmax()
            base = float((replay.action[np.asarray(held)] == common).mean())
            before = agreement(held)
            print(f"learner: pretraining on {len(train_pool)} human decisions "
                  f"({len(held)} held out); always guessing '{macros[common]}' would be right "
                  f"{100 * base:.0f}% of the time; before: {before}", flush=True)
            for k in range(args.pretrain):
                step(1.0, train_pool)
                if (k + 1) % 2000 == 0:
                    print(f"learner: pretrain {k + 1}/{args.pretrain}, held-out agreement "
                          f"{agreement(held)}, loss {loss_ema:.4f}", flush=True)
            after = agreement(held)
            imitation = {"imitation_heldout": after, "imitation_baseline": round(base, 3)}
            pretrained = updates
            print(f"learner: pretraining done: held-out agreement {after} "
                  f"(always-'{macros[common]}' baseline {100 * base:.0f}%)", flush=True)
            if args.pretrain_only:
                publish()
                return
            # from here on all demonstrations are used
            publish()
            t_export = time.time()

        # -- train -----------------------------------------------------------
        # utd updates per decision: what the buffer holds when training starts
        # (all runs on disk load in the first pass; what overflowed then is not
        # counted), plus every decision added after that, so a full buffer
        # keeps learning from new play
        if budget_base is None:
            budget_base = replay.added if args.no_catchup else replay.added - replay.n
            if args.no_catchup:
                print(f"learner: no catch-up pass: {replay.n} decisions loaded, training from the "
                      f"next new one ({args.utd:g} updates each)", flush=True)
                publish()                 # the starting net, for the copies and the sync
                t_export = time.time()
        budget = int(args.utd * (replay.added - budget_base)) - (updates - pretrained)
        if budget <= 0:
            if args.once:
                break
            time.sleep(1.0)
        n_steps = min(budget, 200)
        if args.max_updates:
            n_steps = min(n_steps, args.max_updates - updates)
        for _ in range(n_steps):
            step(args.demo_frac if replay.demo_idx else 0.0)
        if args.max_updates and updates >= args.max_updates:
            break

        # -- publish ---------------------------------------------------------
        now = time.time()
        if updates and now - t_export >= args.export_every:
            t_export = now
            publish()
        if args.stop_after and now - t_start > args.stop_after * 60:
            break
        if stop_file.exists():
            stop_file.unlink(missing_ok=True)
            break
    if net is not None:
        publish()
        print(f"learner: done, {updates} updates on {replay.n} decisions -> {out}",
              flush=True)


if __name__ == "__main__":
    main()
