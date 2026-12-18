#!/bin/bash
# The learner on a Hamilton GPU node. It trains on the runs that
# tools/hamilton_sync.py uploads and writes weights that the sync tool brings
# back to the PC for train.py.
#   sbatch -p research-gpu -w c6 --export=ALL,NAME=hellfire_h1,ARGS="--variation Hellfire" hamilton/learner.sbatch
# CODE=code_f: run the code in /projects/was4g/mkx/code_f (default: code), so a
# running learner keeps its own copy while a newer one is set up beside it.
# INIT_FROM=FILE: as the job starts, copy FILE to weights/NAME/init_<MMDD_HHMM>.npz
# and start the net from that copy (--init). So a restart queued behind a
# running learner starts from the net that learner published last (12-07):
#   sbatch -p research-gpu --dependency=afterany:JOB --export=ALL,NAME=hellfire_h6m,CODE=code_f,INIT_FROM=/projects/was4g/mkx/weights/hellfire_h6m/latest.npz,ARGS="..." /projects/was4g/mkx/code_f/hamilton/learner.sbatch
# MODULE=mkx.r2d3: brain v2's learner (12-12) instead of mkx.learner (same --runs/--out/--device/--threads).
# The learner appends to weights/NAME/learner_log.jsonl, so a restart's rows
# follow the old job's (its update count starts again from 0).
# Stop it: touch /projects/was4g/mkx/<CODE>/STOP_LEARNER (it publishes once more), or scancel.
#SBATCH -J mkx-learner
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 4-00:00:00
#SBATCH -o /projects/was4g/mkx/logs/learner_%j.log
main() {
    M=${MKX_ROOT:-/projects/was4g/mkx}     # MKX_ROOT only for tools/test_learner_sbatch.py
    cd $M/${CODE:-code} || exit 1
    mkdir -p $M/weights/$NAME
    if [ -n "$INIT_FROM" ]; then
        INIT=$M/weights/$NAME/init_$(date +%m%d_%H%M).npz
        cp "$INIT_FROM" "$INIT" || exit 1
        ARGS="$ARGS --init $INIT"
    fi
    echo "node $(hostname), $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader), name $NAME, code ${CODE:-code}, args $ARGS"
    $M/env/bin/python -u -m ${MODULE:-mkx.learner} \
        --runs $M/data/runs,$M/data/human_runs \
        --out $M/weights/$NAME/latest.npz --device cuda --threads 4 $ARGS
}
main "$@"; exit
