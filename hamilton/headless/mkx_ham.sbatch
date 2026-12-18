#!/bin/bash
#SBATCH -p research-gpu
#SBATCH -w c4
#SBATCH -c 20
#SBATCH --mem=59952M
#SBATCH --gres=gpu:1
#SBATCH -t 4-00:00:00
#SBATCH -J mkx-ham
#SBATCH -o /projects/was4g/mkx/headless/mkx_ham_%j.out
# MKX on Hamilton: Steam (second account) + games in a bwrap container rooted on c3's local disk (docs/HEADLESS_HAMILTON.md)
H=/projects/was4g/mkx/headless; B=/scratch/was4g/mkx; OUT=$H/shots
echo "node $(hostname) start $(date +%H:%M:%S)"
bash $H/ham_setup.sh
rm -f $OUT/STOP $OUT/screen.png; mkdir -p $B/tmp && chmod 700 $B/tmp
bwrap --unshare-user --unshare-pid --unshare-ipc --die-with-parent \
  --bind $B/root / --dev-bind /dev /dev --proc /proc --ro-bind /sys /sys \
  --bind $B/tmp /tmp --bind $B $B --bind /projects /projects \
  --ro-bind /etc/resolv.conf /etc/resolv.conf --ro-bind /etc/hosts /etc/hosts \
  --ro-bind $B/passwd /etc/passwd --ro-bind $B/group /etc/group --chdir / \
  /usr/bin/bash $H/ham_inside.sh
echo "job end $(date +%H:%M:%S)"
