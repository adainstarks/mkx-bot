"""Where the data is.

The recorded runs live in the live checkout (~/mkx-bot/data) even when this code runs from the dev clone
(~/mkx-bot-ab): copies and the takeover record there. MKX_DATA=<folder> overrides.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # this checkout
LIVE = Path.home() / "mkx-bot"


def _data() -> Path:
    env = os.environ.get("MKX_DATA")
    if env:
        return Path(env)
    if (LIVE / "data" / "runs").is_dir():
        return LIVE / "data"
    return ROOT / "data"


DATA = _data()
RUNS = DATA / "runs"                 # <MMDD_HHMMSS>_<tag>_s<slot>/: meta.json, chunk_*.npz, curve.jsonl
HUMAN_RUNS = DATA / "human_runs"     # people's play in the bot's format (README.md)
COPIES = DATA / "copies"             # copies' logs: watchdog.log, level_<pid>.out, train_slot<N>.log, sync_*.out
INDEX = DATA / "index"               # the analysis cache (tools/q.py index); not in git, rebuilt any time
AB = ROOT / "data" / "ab"                 # online A/B definitions (arms and their flags)
RULES = ROOT / "data" / "analysis"   # in git: exclude.txt (runs left out), levels.json (CPU levels by rule)
WEIGHTS = DATA.parent / "weights"
