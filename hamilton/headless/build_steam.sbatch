#!/bin/bash
#SBATCH -p research
#SBATCH -w c4
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 01:30:00
#SBATCH -J mkx-steam
#SBATCH -o /projects/was4g/mkx/headless/build_%j.out
H=/projects/was4g/mkx/headless
echo "node $(hostname) $(date)"; apptainer --version; df -h /tmp | tail -1
export APPTAINER_CACHEDIR=$H/cache
T=/tmp/was4g_sif; mkdir -p $T; export APPTAINER_TMPDIR=$T
time apptainer build --fakeroot $H/mkx-steam.sif $H/mkx-steam.def
ls -la $H/mkx-steam.sif; rm -rf $T
echo "done $(date)"
