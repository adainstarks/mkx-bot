#!/bin/bash
# ops/soft_stop.sh: every copy run of the live repo ends at a safe point (the STOP file); copies stay up.
# let the arm run end on its own (STOP file), then take the file away; only while no other run of the live repo is on
cd /c/Users/adain/mkx-bot; touch STOP
for i in $(seq 1 40); do n=$(powershell.exe -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'train_copies.py|train.py' }).Count" | tr -dc 0-9); [ "$n" = "0" ] && break; sleep 1; done
rm -f STOP; echo "runs left: $n"
