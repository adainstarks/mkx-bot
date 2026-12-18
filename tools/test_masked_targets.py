"""Checks for the learner's masked targets (12-05, learner.py --masked-targets,
mkx/target_mask.py), no game needed:
- masked_best takes the best allowed move, and every move when none is allowed
- NStep carries each transition's next-state mask with its next_obs
- Replay stores the masks and gives back the rows a sample drew
- RunLoader with mask_for on the newest finished training runs: one mask per
  transition, the bot's next recorded pick allowed by it (99%+, and only
  meter moves refused: the refill-frame edge), everything else unchanged
- the learner runs end to end with --masked-targets on two recorded runs

    python tools/test_masked_targets.py [--runs DIR] [--no-learner]
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.actions import action_set  # noqa: E402
from mkx.dataset import RunLoader, read_meta  # noqa: E402
from mkx.learner import NStep, Replay, masked_best  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, default=ROOT / "data" / "runs")
ap.add_argument("--no-learner", action="store_true")
a = ap.parse_args()

# -- masked_best ----------------------------------------------------------------
q = torch.tensor([[1.0, 5.0, 3.0], [2.0, 1.0, 0.0], [0.0, 0.0, 9.0]])
m = torch.tensor([[True, False, True], [False, False, False], [True, True, True]])
check("masked_best: the best allowed move; every move when none is allowed",
      masked_best(q, m).view(-1).tolist(), [2, 0, 2])
check("masked_best: no mask = the plain argmax", masked_best(q, None).view(-1).tolist(), [1, 0, 2])

# -- NStep ------------------------------------------------------------------------
L = 12
idx = np.arange(L)
masks = np.stack([idx % 2 == 0, idx % 3 == 0, np.ones(L, dtype=bool), idx == 5], axis=1)
data = {"obs": idx[:, None].astype(np.float32), "action": idx % 4, "reward": np.zeros(L, np.float32),
        "frames": np.full(L, 10, np.float32), "next_obs": (idx[:, None] + 100).astype(np.float32),
        "cut": idx == 6, "next_mask": masks}
ns = NStep(5, 0.996, 10.0)
outs = [ns.feed({k: v[:6] for k, v in data.items()}), ns.feed({k: v[6:] for k, v in data.items()})]
outs = [o for o in outs if o is not None]
got = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
j = (got["next_obs"][:, 0] - 100).astype(int)
check("NStep: a mask with every transition", got["next_mask"].shape, (len(got["action"]), 4))
check("NStep: each mask is its next state's (n steps on, or the cut)", bool((got["next_mask"] == masks[j]).all()), True)
check("NStep: next states of the first three", j[:3].tolist(), [4, 5, 6])
plain = NStep(5, 0.996, 10.0).feed({k: v for k, v in data.items() if k != "next_mask"})
check("NStep: no mask in, none out", "next_mask" in plain, False)

# -- Replay -----------------------------------------------------------------------
rp = Replay(1, capacity=50, mask_actions=4)
rp.add(got)
check("Replay: masks stored", bool((rp.next_mask[:rp.n] == got["next_mask"]).all()), True)
batch = rp.sample(8, np.random.default_rng(0))
nxt = batch[4].numpy()[:, 0]
check("Replay: last_idx is the rows the sample drew",
      bool((rp.next_mask[rp.last_idx] == masks[(nxt - 100).astype(int)]).all()), True)
rp2 = Replay(1, capacity=50, mask_actions=4)
rp2.add({k: v for k, v in got.items() if k != "next_mask"})
check("Replay: a transition without a mask = every move allowed", bool(rp2.next_mask[:rp2.n].all()), True)
check("Replay: no masks unless asked", Replay(1, capacity=5).next_mask, None)

# -- RunLoader on recorded runs -------------------------------------------------------
# The runs are the newest finished training runs, so they were recorded under
# today's rules (12-08). The old fixture was the second-newest *_h6aa_s* run
# (12-05), recorded before the 12-06 after_spear mask: today's masker refused 3
# of its 374 picks, all after_spear. On today's runs the masker refuses only
# meter moves, on decisions whose first frame changed the bot's meter (the
# copies' meter refill lands there, and the mask, like obs, is taken one row
# earlier): 12 of about 9,000 picks in 30 runs 12-08 10:12-10:26, 0 to 3 a run,
# so one run of ~300 picks cannot carry a 99.9% bar. A refused pick that is
# not a meter move means the masker and the bot disagree on a rule (or the
# copies have not been restarted on the code being tested).
N_RUNS = 6


def training_run(d: Path) -> bool:
    """A finished exploring training run (not online, not an exam) with today's rules."""
    m = read_meta(d) or {}
    if (m.get("bot") != "policy" or not m.get("hf_ground_rule") or float(m.get("eps") or 0) <= 0
            or "_online" in d.name or "_exam" in d.name):
        return False
    return time.time() - max(f.stat().st_mtime for f in d.iterdir()) > 120   # not still being written


macros = [m.name for m in action_set("char_scorpion_a", "Hellfire")]
cand = [p.parent for p in sorted(a.runs.glob("*/meta.json"))[-120:] if training_run(p.parent)]
if len(cand) < N_RUNS:
    print(f"skip: fewer than {N_RUNS} finished training runs among the newest under {a.runs}")
else:
    shapes, refused, n_ok, n_all, meter_moves = [], [], 0, 0, set()
    for run in cand[-N_RUNS:]:
        ld = RunLoader(run, macros, mask_for=("char_scorpion_a", "Hellfire"))
        out = ld.poll()
        bot = ld.masker.bot
        meter_moves = {bot.macros[i].name for i, _ in bot._ex_bars} | {"xray"}
        n = len(out["action"])
        shapes.append(out["next_mask"].shape == (n, len(macros)))
        keep = ~out["cut"][:-1]
        ok = out["next_mask"][np.arange(n - 1), out["action"][1:]][keep]
        nxt = out["action"][1:][keep]
        refused += [macros[int(x)] for x in nxt[~ok]]
        n_ok, n_all = n_ok + int(ok.sum()), n_all + len(ok)
        print(f"     {run.name}: the bot's next pick allowed {int(ok.sum())} of {len(ok)}"
              + (f", refused {dict(Counter(macros[int(x)] for x in nxt[~ok]))}" if (~ok).any() else ""))
    check(f"RunLoader: one mask per transition ({N_RUNS} runs)", all(shapes), True)
    check(f"RunLoader: the bot's next pick allowed (99%+ over {N_RUNS} runs)", n_ok >= 0.99 * n_all, True)
    check("RunLoader: the picks it refuses are meter moves only (the refill-frame edge)",
          dict(Counter(x for x in refused if x not in meter_moves)), {})
    run = cand[-1]
    out = RunLoader(run, macros, mask_for=("char_scorpion_a", "Hellfire")).poll()
    base = RunLoader(run, macros).poll()
    check("RunLoader: everything else as without masks",
          all(np.array_equal(base[k], out[k]) for k in base) and "next_mask" not in base, True)

# -- the learner, end to end --------------------------------------------------------
if not a.no_learner and len(cand) >= 2:
    tmp = Path(tempfile.mkdtemp(prefix="mt_"))
    try:
        for r in cand[-2:]:
            shutil.copytree(r, tmp / "runs" / r.name)
        cmd = [sys.executable, "-m", "mkx.learner", "--runs", str(tmp / "runs"), "--out", str(tmp / "w.npz"),
               "--masked-targets", "--extra-features", "--once", "--max-updates", "40", "--min-data", "50",
               "--capacity", "50000", "--device", "cpu", "--threads", "2", "--export-every", "1000"]
        res = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=600,
                             env={**os.environ, "PYTHONPATH": str(ROOT)})
        tail = (res.stdout + res.stderr).strip().splitlines()[-3:]
        print("     " + "\n     ".join(tail))
        w = np.load(tmp / "w.npz") if (tmp / "w.npz").exists() else None
        check("learner --masked-targets: ran and exported", (res.returncode, w is not None), (0, True))
        if w is not None:
            check("learner --masked-targets: 40 updates", int(w["step"]), 40)
            log = (tmp / "learner_log.jsonl").read_text().strip().splitlines()[-1]
            check("learner log says masked_targets", '"masked_targets": true' in log, True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
elif not a.no_learner:
    print("skip learner check: fewer than two finished training runs")

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
