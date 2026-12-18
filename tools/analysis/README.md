# tools/analysis: scripts that read the recorded runs

Most questions about the fights go through `tools/q.py` and the library in `mkx/analysis/`
([docs/ANALYSIS.md](../../docs/ANALYSIS.md)). The scripts here answer a few questions of their own. All of them
only read `data/runs/`.

| Script | What it answers |
|---|---|
| `online_fights.py` | one line per online run, and an online A/B's arms compared (totals only, never per match) |
| `lost_rounds.py` | every round the bot lost, one by one (`q.py lost` runs it) |
| `fbc_read_ab.py` | the online A/B of the FBC read |
| `exam_report.py` | the copies' exams (`tools/train_copies.py --exam-every`) lined up per matchup, to show one being forgotten |
| `tele_vs_guard.py` | the far teleport against each opponent move, next to guarding the same move |
