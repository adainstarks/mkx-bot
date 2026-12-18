#!/bin/bash
# The exams' check for a learner restart queued behind a running learner
# (12-07). At a set time (sbatch --begin), if the exams of SERIES flag a
# matchup (tools/analysis/exam_report.py: the mean of its last two exams 20+
# points under the mean of its first two), end the running learner OLD so the
# restart NEW, queued with --dependency=afterany:OLD, starts now instead of
# when OLD's time runs out. Nothing is cancelled unless NEW is still waiting in
# the queue (else the learner would stop with nothing to follow it), and
# nothing when the report flags nothing or fails.
#   sbatch -p interactive -t 15 -c 2 --mem=8G --begin=2026-12-08T18:45 --export=ALL,CODE=code_f,SERIES=winpp_s2,OLD=89220,NEW=89300 /projects/was4g/mkx/code_f/hamilton/exam_check.sh
#SBATCH -J mkx-exam-check
#SBATCH -o /projects/was4g/mkx/logs/exam_check_%j.log
M=${MKX_ROOT:-/projects/was4g/mkx}     # MKX_ROOT only for tools/test_learner_sbatch.py
cd $M/${CODE:-code} || exit 1
echo "$(date '+%m-%d %H:%M') exam check of ${SERIES:?}: learner ${OLD:?}, queued restart ${NEW:?}"
$M/env/bin/python tools/analysis/exam_report.py --runs $M/data/runs
out=$($M/env/bin/python tools/analysis/exam_report.py --runs $M/data/runs --flags "$SERIES")
rc=$?
echo "$out"
if [ $rc -eq 0 ]; then
    echo "nothing flagged: nothing cancelled"
elif [ $rc -eq 2 ]; then
    state=$(squeue -h -j "$NEW" -o %T 2>/dev/null)
    if [ "$state" = "PENDING" ]; then
        echo "flagged: ending learner $OLD, so restart $NEW starts"
        scancel "$OLD"
    else
        echo "flagged, but restart $NEW is not waiting (state: ${state:-not in the queue}): nothing cancelled"
    fi
else
    echo "the report failed (exit $rc): nothing cancelled"
fi
