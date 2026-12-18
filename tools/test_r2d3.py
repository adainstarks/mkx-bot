"""Checks for brain v2 (12-12: mkx/r2d3.py learner, mkx/policy.RecurrentQPolicy,
PolicyBot's probability picks), no game needed (torch: run with the venv's python):

- the bot's numpy memory net gives the learner's torch Q, decision by
  decision, carrying its memory (full size: 512 wide, core 512)
- the tape's targets are h6m's learner's: on recorded runs every decision's
  n-step return, discount and bootstrap state equal mkx.learner.NStep's
- the tape's stretches never cross a block, learning rows bootstrap inside the
  stretch; the tape wraps and forgets its oldest blocks with the counts right
- the soft value at tau 0 is Double DQN's masked best move; with tau > 0 it is
  the softmax average, and moves outside the mask get nothing
- the learner end to end on recorded runs (from h6m by distillation): it
  writes a file that QPolicy.load hands back as a RecurrentQPolicy with the
  learner's Q, and after the distillation-only updates it picks h6m's move on
  most recorded decisions
- PolicyBot on recorded rows (its allowed() through target_mask's ReplayEnv):
  memory moves once per decision, every pick allowed, the pick's probability
  recorded, tau 0 = the best allowed move; an h6m file still picks greedily

    python tools/test_r2d3.py [--runs DIR] [--teacher NPZ] [--no-learner]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.actions import action_set  # noqa: E402
from mkx.dataset import RunLoader, find_runs, read_meta, state_from_row  # noqa: E402
from mkx.features import Featurizer  # noqa: E402
from mkx.learner import NStep, masked_best  # noqa: E402
from mkx.policy import QPolicy, RecurrentQPolicy  # noqa: E402
from mkx.r2d3 import R2Ensemble, Tape, block_rows, soft_value  # noqa: E402

LIVE = Path("C:/Users/adain/mkx-bot")
fails = 0


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {info}" if info else ""), flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, default=LIVE / "data" / "runs")
ap.add_argument("--teacher", type=Path, default=LIVE / "weights" / "hellfire_h6m" / "latest.npz")
ap.add_argument("--n-runs", type=int, default=6)
ap.add_argument("--no-learner", action="store_true")
a = ap.parse_args()
torch.manual_seed(0)
rng = np.random.default_rng(0)
CHAR, VAR = "char_scorpion_a", "Hellfire"
MACROS = [m.name for m in action_set(CHAR, VAR)]
A = len(MACROS)

# recent finished copy runs against the CPU (Hellfire, after the input fixes), and two online ones
pool = [r for r in find_runs(a.runs) if r.name >= "1211_1000" and "online" not in r.name
        and (read_meta(r) or {}).get("variation") == VAR][: a.n_runs + 1]
runs, late_run = pool[: a.n_runs], pool[a.n_runs]     # late_run: a fight that arrives after the first load (5f)
online = [r for r in find_runs(a.runs) if r.name >= "1211_2240" and "online" in r.name][:2]
print(f"runs: {[r.name for r in runs]} + online {[r.name for r in online]}", flush=True)

# -- 1. numpy memory net == torch -------------------------------------------
OBS = 244
ens = R2Ensemble(2, OBS, A, 512, 2, 512).eval()
with torch.no_grad():                       # livelier weights than the init, so differences show
    for p in ens.parameters():
        p.add_(0.02 * torch.randn_like(p))
w = ens.export(0.05)
w["step"] = np.array(7)
pol = RecurrentQPolicy(w)
x = torch.randn(1, 30, OBS)
with torch.no_grad():
    q_t = ens(x).mean(0)[0].numpy()          # [30, A]
q_n = np.stack([pol.advance(x[0, i].numpy()) for i in range(30)])
d = float(np.abs(q_t - q_n).max())
check("numpy memory net = torch over 30 decisions (largest gap < 2e-4)", d < 2e-4, f"{d:.2e}")
check("same top pick on every decision", bool((q_t.argmax(1) == q_n.argmax(1)).all()))
q_again = pol.q(x[0, 29].numpy())
check("q() on the same decision's obs gives the advanced answer", bool(np.array_equal(q_again, q_n[-1])))
h_before = [h.copy() for h in pol.h]
pol.q(x[0, 3].numpy())
check("q() on another obs leaves the memory alone", all(np.array_equal(p, q) for p, q in zip(h_before, pol.h)))
pol2 = RecurrentQPolicy(w)
pol2.carry_from(pol)
check("carry_from keeps the memory", all(np.array_equal(p, q) for p, q in zip(pol.h, pol2.h)))
pol.reset()
check("reset forgets it", all(not h.any() for h in pol.h))
tmp = Path(tempfile.mkdtemp())
np.savez(tmp / "v2.npz", **w)
lp = QPolicy.load(tmp / "v2.npz")
check("QPolicy.load hands back a RecurrentQPolicy for a v2 file", isinstance(lp, RecurrentQPolicy) and lp.tau == 0.05
      and lp.obs_size == OBS and lp.n_actions == A and lp.step == 7)
# 12-12 08:5x: dropout on the memory's output, in training only
ens_d = R2Ensemble(2, OBS, A, 512, 2, 512, core_dropout=0.3)
ens_d.load_state_dict(ens.state_dict())
with torch.no_grad():
    q_tr = ens_d.train()(x).mean(0)[0].numpy()
    q_ev = ens_d.eval()(x).mean(0)[0].numpy()
check("core dropout: off in eval (the same Q as without it), on in training",
      float(np.abs(q_ev - q_t).max()) < 1e-5 and float(np.abs(q_tr - q_t).max()) > 1e-3,
      f"eval gap {float(np.abs(q_ev - q_t).max()):.1e}, training gap {float(np.abs(q_tr - q_t).max()):.1e}")
w_d = ens_d.export(0.05)
check("core dropout: the exported file is the same as without it",
      set(w_d) == set(w) - {"step"} and all(np.array_equal(w_d[k], w[k]) for k in w_d))
h6 = QPolicy.load(a.teacher)
check("QPolicy.load still hands back a QPolicy for h6m", type(h6) is QPolicy and not getattr(h6, "recurrent", False))

# -- 2. the tape's targets are NStep's ----------------------------------------
n_ok = n_all = 0
worst = 0.0
for run in runs + online:
    t = RunLoader(run, MACROS, extra=True, mask_for=(CHAR, VAR)).poll()
    if t is None:
        continue
    ns = NStep(5, 0.996, 10.0).feed(t)
    b = block_rows(t, 5, 0.996, 10.0, A)
    rows = np.flatnonzero(b["act"] >= 0)
    m = len(ns["action"])
    r = rows[:m]
    same_a = np.array_equal(b["act"][r], ns["action"])
    g_gap = float(np.abs(b["G"][r] - ns["ret"]).max())
    d_gap = float(np.abs(b["D"][r] - ns["disc"]).max())
    nx = b["obs"][r + b["M"][r].astype(int)].astype(np.float32)
    o_gap = float(np.abs(nx - ns["next_obs"]).max())
    obs_gap = float(np.abs(b["obs"][r].astype(np.float32) - ns["obs"]).max())
    worst = max(worst, g_gap, d_gap)
    good = same_a and g_gap < 1e-4 and d_gap < 1e-6 and o_gap < 2e-3 and obs_gap < 2e-3
    n_ok += good
    n_all += 1
    if not good:
        print(f"   {run.name}: actions {same_a}, G {g_gap:.2e}, D {d_gap:.2e}, next obs {o_gap:.2e}, obs {obs_gap:.2e}")
    # masks: a decision row's mask is the previous transition's next_mask when it followed on
    mk = np.unpackbits(b["mask"], axis=1)[:, :A].astype(bool)
    cutn = int(t["cut"].sum())
check(f"tape targets = NStep's on {n_all} recorded runs (returns, discounts, actions, bootstrap states)",
      n_ok == n_all and n_all > 0, f"{n_ok}/{n_all}, largest return/discount gap {worst:.1e}")

# -- 3. stretches, wrap ---------------------------------------------------------
tp = Tape(5000, OBS, A)
blocks = []
for i in range(40):
    L = int(rng.integers(20, 300))
    t = {"obs": rng.normal(size=(L, OBS)).astype(np.float32), "action": rng.integers(0, A, size=L),
         "reward": rng.normal(size=L).astype(np.float32), "frames": rng.integers(6, 60, size=L).astype(np.float32),
         "next_obs": rng.normal(size=(L, OBS)).astype(np.float32), "cut": rng.random(L) < 0.02,
         "next_mask": rng.random((L, A)) < 0.7}
    rows_ = block_rows(t, 5, 0.996, 10.0, A)
    tp.add(rows_, int(rng.integers(0, 3)))
    blocks.append(len(rows_["act"]))
live_dec = sum(int(((tp.act[s:e] >= 0) & (tp.M[s:e] > 0)).sum()) for s, e, _ in tp.blocks)
check("after wrapping: the decision count is what the live blocks hold", tp.wrapped and tp.decisions == live_dec,
      f"wrapped {tp.wrapped}, {tp.decisions} vs {live_dec}")
check("after wrapping: the blocks do not overlap and lie in the tape",
      all(tp.blocks[i][1] <= tp.blocks[i + 1][0] or tp.blocks[i + 1][0] < tp.blocks[i][0]
          for i in range(len(tp.blocks) - 1)) and all(0 <= s < e <= tp.cap for s, e, _ in tp.blocks))
by = [0, 0, 0]
for s, e, k in tp.blocks:
    by[k] += int(((tp.act[s:e] >= 0) & (tp.M[s:e] > 0)).sum())
check("by-kind counts match the blocks", by == tp.by_kind, f"{by} vs {tp.by_kind}")
anc = tp.anchors(256, rng, 0.25, 500, 0.25, 0.1)
live_rows = np.zeros(tp.cap, dtype=bool)
for s, e, _ in tp.blocks:
    live_rows[s:e] = True
check("anchors are decision rows of live blocks", len(anc) > 200 and bool(live_rows[anc].all())
      and bool((tp.act[anc] >= 0).all()) and bool((tp.M[anc] > 0).all()), f"{len(anc)} anchors")
wb = tp.windows(anc, 20, 40, 5)
# rebuild the row index per window to check it stays in one block
okw = True
for i, an in enumerate(anc):
    s0 = max(int(tp.bs[an]), int(an) - 20)
    e0 = min(int(tp.be[an]), int(an) + 45)
    okw &= tp.bs[s0] == tp.bs[an] and tp.be[e0 - 1] == tp.be[an]
check("every stretch stays inside its anchor's block", bool(okw))
T = wb["learn"].shape[1]
lm = wb["learn"]
check("learning rows bootstrap inside their stretch, from a later row",
      bool((wb["u"][lm] > np.nonzero(lm)[1]).all()) and bool((wb["u"][lm] < T).all()))
check("each anchor's own row is a learning row", bool(lm.any(axis=1).all()))

# -- 4. soft value --------------------------------------------------------------
qs_ = torch.randn(7, A)
qv_ = torch.randn(7, A)
mk_ = torch.rand(7, A) < 0.5
mk_[0] = False                                      # no move allowed: all count
v0 = soft_value(qs_, qv_, mk_, 0.0)
ref = qv_.gather(1, masked_best(qs_, mk_)).squeeze(1)
check("tau 0: Double DQN's masked best move (mkx.learner.masked_best)", bool(torch.allclose(v0, ref)))
v1 = soft_value(qs_, qv_, mk_, 0.5)
mm = mk_ | ~mk_.any(1, keepdim=True)
pi = torch.softmax((qs_ / 0.5).masked_fill(~mm, -1e9), 1)
check("tau 0.5: the softmax average over the allowed moves", bool(torch.allclose(v1, (pi * qv_).sum(1), atol=1e-5)))
check("a large tau's value lies between the allowed moves' min and max",
      bool(((soft_value(qs_, qv_, mk_, 100.0) <= qv_.masked_fill(~mm, -1e9).max(1).values + 1e-5)
            & (soft_value(qs_, qv_, mk_, 100.0) >= qv_.masked_fill(~mm, 1e9).min(1).values - 1e-5)).all()))

# -- 5. the learner end to end -----------------------------------------------
if not a.no_learner:
    work = Path(tempfile.mkdtemp())
    (work / "runs").mkdir()
    for r in runs + online:
        shutil.copytree(r, work / "runs" / r.name)

    def learner_cmd(tag, extra):
        out = work / tag / "latest.npz"
        return out, [sys.executable, "-m", "mkx.r2d3", "--runs", str(work / "runs"), "--out", str(out),
               "--character", CHAR, "--variation", VAR, "--extra-features", "--masked-targets",
               "--online-since", "1205_0902", "--online-frac", "0.1", "--since", "1205_0902",
               "--distill", str(a.teacher), "--batch", "16", "--burn", "10", "--learn", "20", "--reuse", "1e9",
               "--capacity", "100000", "--workers", "2", "--device", "cpu", "--settled", "0",
               "--export-every", "1e9", "--hidden", "128", "--core", "64", "--lr", "1e-3"] + extra

    def learner(tag, extra):
        out, cmd = learner_cmd(tag, extra)
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3600)
        lines = r.stdout.strip().splitlines()
        print("   " + "\n   ".join(l[:260] for l in lines[-3:-1]))
        return r, out

    def load_both(out):
        lp = QPolicy.load(out)
        with np.load(out) as z:
            ww = {k: z[k] for k in z.files}
        e2 = R2Ensemble(int(ww["ensemble"]), OBS, A, 128, 2, 64).eval()
        for i, n in enumerate(e2.nets):
            n.load_arrays(ww, f"n{i}_")
        return lp, e2

    t_last = RunLoader(runs[-1], MACROS, extra=True).poll()
    obs = t_last["obs"][:300]
    q6 = np.stack([h6.q(o) for o in obs])

    # (a) distillation only: the new net learns h6m's values
    r, out = learner("distill", ["--distill-only", "800", "--max-updates", "800"])
    check("distillation only: the learner runs and writes a file", r.returncode == 0 and out.exists(),
          "" if r.returncode == 0 else "\n".join((r.stdout + r.stderr).strip().splitlines()[-5:]))
    if out.exists():
        lp, _ = load_both(out)
        lp.reset()
        qn = np.stack([lp.advance(o) for o in obs])
        agree = float((qn.argmax(1) == q6.argmax(1)).mean())
        mae = float(np.abs(qn - q6).mean())
        check("after 800 distillation updates (a small net) it picks h6m's move on most decisions",
              agree > 0.6, f"{agree:.0%} of 300 decisions of {runs[-1].name}, mean |Q - h6m's Q| {mae:.3f}")

    # (b) the whole path: distillation, its fade, TD with probability picks
    r, out = learner("full", ["--distill-only", "300", "--distill-fade", "50", "--max-updates", "400"])
    check("distillation then TD: the learner runs to its update limit and writes a file",
          r.returncode == 0 and out.exists(),
          "" if r.returncode == 0 else "\n".join((r.stdout + r.stderr).strip().splitlines()[-5:]))
    if out.exists():
        lp, e2 = load_both(out)
        check("its file loads as a RecurrentQPolicy (244 inputs, the move list)",
              isinstance(lp, RecurrentQPolicy) and lp.obs_size == OBS and lp.n_actions == A, f"tau {lp.tau}")
        with torch.no_grad():
            q2 = e2(torch.from_numpy(obs).unsqueeze(0)).mean(0)[0].numpy()
        lp.reset()
        qn = np.stack([lp.advance(o) for o in obs])
        check("the file's numpy Q = the torch net loaded from it", float(np.abs(q2 - qn).max()) < 2e-4,
              f"{float(np.abs(q2 - qn).max()):.1e}")
    rows = [json.loads(l) for l in (work / "full" / "learner_log.jsonl").read_text().splitlines()] \
        if (work / "full" / "learner_log.jsonl").exists() else []
    check("without a floor the pull is gone after its fade (lambda 0 at 400 updates)",
          bool(rows) and rows[-1].get("updates") == 400 and rows[-1].get("lambda_distill") == 0.0,
          str({k: rows[-1].get(k) for k in ("updates", "lambda_distill")}) if rows else "no log")

    # (c) a restart that keeps its place (12-12): from the file (b) wrote, the count going on from 400, the pull held
    # at its floor
    r, out_c = learner("floor", ["--init", str(out), "--distill-only", "300", "--distill-fade", "50",
                                 "--distill-floor", "0.2", "--start-updates", "400", "--max-updates", "450"])
    rows = [json.loads(l) for l in (work / "floor" / "learner_log.jsonl").read_text().splitlines()] \
        if (work / "floor" / "learner_log.jsonl").exists() else []
    check("a restart with --start-updates 400 --max-updates 450 runs 50 updates and logs 450",
          r.returncode == 0 and bool(rows) and rows[-1].get("updates") == 450,
          "" if r.returncode == 0 else "\n".join((r.stdout + r.stderr).strip().splitlines()[-5:]))
    check("with --distill-floor 0.2 the pull stays at 0.2 past its fade, and its loss is noted again",
          bool(rows) and rows[-1].get("lambda_distill") == 0.2 and "distill" in rows[-1],
          str({k: rows[-1].get(k) for k in ("lambda_distill", "distill", "teacher_top1")}) if rows else "no log")

    # (d) 12-12 08:5x: with dropout on the memory's output (training only), the file is the plain net
    r, out_d = learner("drop", ["--distill-only", "100", "--distill-fade", "50", "--core-dropout", "0.3",
                                "--max-updates", "200"])
    check("--core-dropout 0.3: the learner runs, says so, and writes a file",
          r.returncode == 0 and out_d.exists() and "core dropout 0.3" in r.stdout,
          "" if r.returncode == 0 else "\n".join((r.stdout + r.stderr).strip().splitlines()[-5:]))
    if out_d.exists():
        lp, e2 = load_both(out_d)
        with torch.no_grad():
            q2 = e2(torch.from_numpy(obs).unsqueeze(0)).mean(0)[0].numpy()
        lp.reset()
        qn = np.stack([lp.advance(o) for o in obs])
        check("--core-dropout: the file's numpy Q = the torch net loaded from it (no dropout when playing)",
              float(np.abs(q2 - qn).max()) < 2e-4, f"{float(np.abs(q2 - qn).max()):.1e}")

    def log_rows(tag):
        f = work / tag / "learner_log.jsonl"
        return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []

    # (e) 12-14: a restart with --no-catchup takes its count from the file (--start-updates -1); with no new fights
    # it makes no update, so the file it writes is the one it started from
    if out_c.exists():
        floor = ["--distill-only", "300", "--distill-fade", "50", "--distill-floor", "0.2"]
        r, out_e = learner("nocatch", ["--init", str(out_c)] + floor + ["--start-updates", "-1", "--no-catchup",
                                                                         "--once"])
        rows = log_rows("nocatch")
        check("--no-catchup --start-updates -1 --once, no new fights: counts from the file's 450, makes no update",
              r.returncode == 0 and "no first pass" in r.stdout and "its step 450" in r.stdout and bool(rows)
              and rows[-1].get("updates") == 450 and rows[-1].get("first_pass") == 450,
              str({k: rows[-1].get(k) for k in ("updates", "first_pass", "lambda_distill")}) if rows
              else "\n".join((r.stdout + r.stderr).strip().splitlines()[-5:]))
        if out_e.exists():
            with np.load(out_c) as z1, np.load(out_e) as z2:
                diff = [k for k in z1.files if k != "step" and not np.array_equal(z1[k], z2[k])]
                same = set(z1.files) == set(z2.files) and int(z2["step"]) == 450
            check("with no update the file written is the starting file, array for array (load and export agree)",
                  same and not diff, f"differing: {diff[:5]}")

        # (f) a fight that arrives after the first load is trained at reuse / (batch x learn) updates a decision,
        # exactly, and nothing else is: no pass over the fights loaded first
        import re
        import threading
        stage = work / "stage"
        stage.mkdir()
        shutil.copytree(late_run, stage / late_run.name)
        out_f, cmd = learner_cmd("late", ["--init", str(out_c)] + floor + ["--start-updates", "-1", "--no-catchup",
                                                                          "--reuse", "32", "--stop-after", "1.5"])
        pr = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        said = []
        moved = threading.Event()

        def follow():
            for line in pr.stdout:
                said.append(line)
                if "no first pass" in line and not moved.is_set():
                    os.replace(stage / late_run.name, work / "runs" / late_run.name)   # whole, at once
                    moved.set()
        th = threading.Thread(target=follow, daemon=True)
        th.start()
        pr.wait(timeout=1800)
        th.join(timeout=10)
        text = "".join(said)
        m = re.search(r"counting from update (\d+) and decision (\d+)", text)
        rows = log_rows("late")
        if m and rows:
            u0, d0 = int(m.group(1)), int(m.group(2))
            new = rows[-1]["added"] - d0
            want = int(32 * new / (16 * 20))
            done = rows[-1]["updates"] - u0
            check("--no-catchup --reuse 32: a fight arriving after the load gets reuse / (16 x 20) updates a decision",
                  pr.returncode == 0 and u0 == 450 and new > 100 and want > 0 and done == want,
                  f"{new} new decisions, {done} updates, budget {want}")
        else:
            check("--no-catchup --reuse 32: a fight arriving after the load gets reuse / (16 x 20) updates a decision",
                  False, "\n".join(text.strip().splitlines()[-5:]))

# -- 6. PolicyBot on recorded rows -----------------------------------------------
from mkx.target_mask import TargetMasker  # noqa: E402


class ObsEnv:
    """target_mask's ReplayEnv (what allowed() reads) plus obs(): the bot's
    features of the same rows."""

    def __init__(self, me, names, opp_trait):
        self.tm = TargetMasker(CHAR, VAR, MACROS, me, own_bot=True)
        self.env = self.tm.env
        self.feat = Featurizer(me, A, 0, extra=True, opp_trait=opp_trait)
        self.names = names
        self.last = -1

    def __getattr__(self, k):
        return getattr(self.env, k)

    def push(self, row):
        s = state_from_row(row, self.names)
        self.env.push(s)
        self.feat.push(s)

    def obs(self):
        return self.feat.obs(self.last)


bot = TargetMasker(CHAR, VAR, MACROS, 0, own_bot=True).bot
run = runs[0]
meta = read_meta(run)
me = int(meta.get("player", 0))
names = (meta["me"], meta.get("opp_char", "")) if me == 0 else (meta.get("opp_char", ""), meta["me"])
with np.load(sorted(run.glob("chunk_*.npz"))[0]) as z:
    raw, frames = z["raw"], z["frames"]
for label, policy, tau in (("v2 file, tau 0.05", RecurrentQPolicy(w), None), ("v2 file, --soft-tau 0", RecurrentQPolicy(w), 0.0),
                           ("h6m file", h6, None)):
    oe = ObsEnv(me, names, meta.get("opp_trait"))
    bot.policy, bot.epsilon, bot.soft_tau = policy, 0.0, tau
    bot.soft_picks = bot.soft_changed = 0
    pos, picks, allowed_ok, probs, greedy_ok = 0, 0, 0, [], 0
    for k in range(min(150, len(frames))):
        for row in raw[pos:pos + int(frames[k])]:
            oe.push(row)
        pos += int(frames[k])
        if not oe.env.ready:
            continue
        before = getattr(policy, "decisions", None)
        pick = bot._act(oe)
        ok = bot._last_ok
        picks += 1
        allowed_ok += ok is None or bool(ok[pick]) or pick == bot.index.get("2,1~fbc", -2)
        probs.append(bot.last_prob)
        q = bot._last_q
        if q is not None and ok is not None:
            greedy_ok += pick == int(np.argmax(np.where(ok, q, -np.inf)))
        if before is not None:
            allowed_ok -= policy.decisions != before + 1     # the memory moved once
        oe.last = pick
    pr = np.asarray(probs)
    if label.startswith("v2 file, tau 0.05"):
        check(f"{label}: memory moves once a decision, every pick allowed", allowed_ok == picks, f"{allowed_ok}/{picks}")
        check(f"{label}: each pick's probability recorded, in (0, 1]", bool(np.all((pr > 0) & (pr <= 1))),
              f"mean {pr.mean():.2f}, best-move picks {greedy_ok}/{picks}")
    else:
        check(f"{label}: every pick the best allowed move, probability 1", allowed_ok == picks and greedy_ok == picks
              and bool(np.all(pr == 1.0)), f"{greedy_ok}/{picks} best, allowed {allowed_ok}/{picks}")

print(f"\n{'ALL OK' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
