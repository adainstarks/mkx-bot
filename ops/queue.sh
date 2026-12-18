#!/bin/bash
# ops/queue.sh PID:SLOT QUEUE_FILE: one copy plays the lines of QUEUE_FILE one after another, each until its total:
#   NAME|BLOCK MIN|TOTAL MIN|opponents (a list name from ops/opponents.txt or the list)|extra train.py args
# Lines added to the file while it runs are picked up. Stop after the current line: touch QUEUE_FILE.stop
# (ops/soft_stop.sh ends the current one too). Example lines: ops/examples/queue_lines_1211.txt
OPS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; LIVE=${MKX_LIVE:-/c/Users/adain/mkx-bot}; PY="/c/Program Files/Python312/python.exe"
copy=${1:?PID:SLOT}; Q=$(realpath "${2:?queue file}"); n=0
cd "$LIVE" || exit 1
while true; do
  [ -f "$Q.stop" ] && { echo "[$(date +%H:%M:%S)] stopped"; rm -f "$Q.stop"; break; }
  total=$(wc -l < "$Q")
  if [ $n -ge $total ]; then sleep 5; continue; fi
  n=$((n+1)); line=$(sed -n "${n}p" "$Q"); [ -z "$line" ] && continue
  IFS='|' read -r name blk tot opp extra <<< "$line"
  lst=$(grep "^$opp|" "$OPS/opponents.txt" | cut -d'|' -f2); [ -n "$lst" ] && opp=$lst
  echo "[$(date +%H:%M:%S)] line $n: $name, extra: $extra"
  "$PY" -u tools/train_copies.py --name "$name" --copies "$copy:cmd" --speed 8 --draw 20 --opponents $opp \
    --block-minutes "$blk" --total-minutes "$tot" --no-relaunch -- $(cat "$OPS/common_args.txt") $extra > "data/copies/one_$name.out" 2>&1
done
