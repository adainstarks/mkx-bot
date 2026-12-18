#!/bin/bash
# ops/launch_copy_slot.sh SLOT [launch_copy.py args, e.g. --p2-pad]: launch one training copy on slot $1.
# Refuses while his own game (an MK10.exe without -nostartupmovies) runs. At most 3 tries. Prints "LIVE pid N",
# sets the copy to BelowNormal, then waits on the launcher (the copy's hooks live in its Frida session: do not stop
# this while the copy trains).
slot=${1:?slot}
cd /c/Users/adain/mkx-bot
PY="/c/Program Files/Python312/python.exe"
his_game() { powershell.exe -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='MK10.exe'\" | Where-Object { \$_.CommandLine -notmatch 'nostartupmovies' }).Count" | tr -dc 0-9; }
for try in 1 2 3; do
  if [ "$(his_game)" != "0" ]; then echo "[$(date +%H:%M:%S)] his game is running: not launching"; exit 3; fi
  log=data/copies/launch_slot${slot}_$(date +%m%d).log
  echo "[$(date +%H:%M:%S)] slot $slot try $try: launching"
  "$PY" -u tools/launch_copy.py --options data/options_training.ini --offline \
      --native-clock --game-args=-nostartupmovies --slot $slot --practice char_scorpion_a:Hellfire,char_scorpion_a:Hellfire "${@:2}" > $log 2>&1 &
  lp=$!
  for i in $(seq 1 120); do
    if grep -q "in the fight" $log; then
      pid=$(grep -o "\[[0-9]*\] in the fight" $log | head -1 | tr -dc 0-9)
      echo "[$(date +%H:%M:%S)] slot $slot try $try: LIVE pid $pid"
      powershell.exe -NoProfile -Command "(Get-Process -Id $pid).PriorityClass = 'BelowNormal'; '{0} priority {1}' -f $pid, (Get-Process -Id $pid).PriorityClass"
      wait $lp
      echo "[$(date +%H:%M:%S)] slot $slot launcher exited"
      exit 0
    fi
    if grep -q "giving up on this copy" $log || ! kill -0 $lp 2>/dev/null; then break; fi
    sleep 3
  done
  pid=$(grep -o "copy started: pid [0-9]*" $log | head -1 | tr -dc 0-9)
  echo "[$(date +%H:%M:%S)] slot $slot try $try: dead (copy pid ${pid:-none}), closing it"
  [ -n "$pid" ] && taskkill //PID $pid //F > /dev/null 2>&1
  kill $lp 2>/dev/null; wait $lp 2>/dev/null
  sleep 8
done
echo "[$(date +%H:%M:%S)] slot $slot: gave up after 3 tries"
