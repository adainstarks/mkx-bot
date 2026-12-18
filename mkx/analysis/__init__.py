"""Game-data analysis (12-11): one shared library and one cached index, so every question about the
recorded fights is answered the same way, fast. The command line is tools/q.py; the guide is
docs/ANALYSIS.md.

    fight.py    rounds, damage, true combos, who had the pad (the definitions every tool shares)
    runinfo.py  what a run is, from its folder name and meta.json (online arms kept hidden)
    index.py    the cached index: data/index/runs.parquet and rounds.parquet (and runs_view.csv,
                rounds_view.csv for readers without pandas)
    tables.py   per-event tables made in the same pass: every decision, hit sequence and move started
                (data/index/tables/<table>_<MMDD>.npz, numpy only)
    context.py  what meta.json lacks: CPU levels (holder logs, rules), the exclude list
    stats.py    win rates with intervals, the even rate, paired comparisons
    paths.py    where the data is (the live checkout's data/ even from the dev clone)
"""
