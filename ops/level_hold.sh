#!/bin/bash
# ops/level_hold.sh PID LEVEL [MINUTES]: hold a training copy's CPU at LEVEL (0-19; Practice Very Hard is 15) with
# tools/ai_level_set.py, which refuses his own game. Its log, data/copies/level_<PID>.out, is how the analysis
# index (mkx/analysis/context.py) learns the level of that copy's runs: keep it. A stretch without such a log needs
# a rule in data/analysis/levels.json.
LIVE=${MKX_LIVE:-/c/Users/adain/mkx-bot}; PY="/c/Program Files/Python312/python.exe"
pid=${1:?pid}; lvl=${2:?level}; cd "$LIVE" || exit 1
log=data/copies/level_$pid.out; [ -e "$log" ] && log=data/copies/level_${pid}_$(date +%m%d_%H%M%S).out
nohup "$PY" -u tools/ai_level_set.py --pid "$pid" --level "$lvl" --minutes "${3:-2880}" > "$log" 2>&1 &
echo "[$(date +%H:%M:%S)] holding copy $pid at level $lvl: log $log"
