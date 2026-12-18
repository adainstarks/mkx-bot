#!/bin/bash
# Run by hand: it types the Steam account name and password into the Steam sign-in window of the
# mkx-steam-login job on Hamilton. The password is read without echo and reaches xdotool on stdin, never on a
# command line, in a file or in a log.
H=/projects/was4g/mkx/headless
J=$(squeue -u "$USER" -n mkx-steam-login -h -o %i | head -1)
[ -z "$J" ] && { echo "The Steam job is not running, so there is no sign-in window."; exit 1; }
X() { srun --jobid="$J" --overlap -n1 apptainer exec "$H/mkx-steam.sif" env DISPLAY=:5 "$@"; }
X xdotool search --name Steam > /dev/null 2>&1 < /dev/null || { echo "Cannot reach the Steam window."; exit 1; }
echo "Steam's sign-in window on Hamilton is ready (job $J)."
read -r -p "Steam account name: " U
read -r -s -p "Password (not shown): " PW; echo
X xdotool mousemove 520 320 click 1 < /dev/null; X xdotool key ctrl+a BackSpace < /dev/null
printf '%s' "$U" | X xdotool type --delay 40 --file -
X xdotool mousemove 520 395 click 1 < /dev/null; X xdotool key ctrl+a BackSpace < /dev/null
printf '%s' "$PW" | X xdotool type --delay 40 --file -
PW=""; unset PW
X xdotool key Return < /dev/null
echo
echo "Sent. Now Steam Guard:"
echo " - if the Steam app on your phone asks you to approve the sign-in, approve it, then press Enter here;"
echo " - if Steam emailed you a code instead, type the code here."
read -r -p "Steam Guard code (or just Enter): " G
[ -n "$G" ] && { printf '%s' "$G" | X xdotool type --delay 80 --file -; X xdotool key Return < /dev/null; }
echo "Done. Check the job's screenshot to confirm the sign-in."
