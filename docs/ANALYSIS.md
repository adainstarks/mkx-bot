# Analysing the fights (12-11)

One library (`mkx/analysis/`) and one command (`tools/q.py`) over a cached index of every recorded run. Ask them
first. Write a one-off script only for what they cannot say, and if the question will come back, add it to q.py.
Where everything lives: [README.md](../README.md) and [ARCHITECTURE.md](ARCHITECTURE.md).

## Quick start

```
python tools/q.py index                      # bring the cache up to date (new and changed runs; ~8 min from nothing)
python tools/q.py copies                     # what each copy is playing now, and the held CPU levels
python tools/q.py learners                   # the Hamilton jobs and each one's last stats row
python tools/q.py sum --since -2h --by tag,level
python tools/q.py trend --tag cpu19b --since today --bin 30min
python tools/q.py pair --tag p8 --split arm  # two arms on the opponents both played, with bootstrap intervals
python tools/q.py online --since 1211 --by opp
python tools/q.py online --ab v2r_1216       # an online A/B: the arms' totals only, never per match
python tools/q.py lost --since 1212_0000     # every lost online round, deeply (tools/analysis/lost_rounds.py)
python tools/q.py runs --opp sub-zero --level 19 --last 20
python tools/q.py combos --since today --by opp
python tools/q.py combos --kind online --list --top 20            # the bot's biggest true combos, with openers
python tools/q.py combos --kind online --openers --side opp       # what the opponents open their combos with
python tools/q.py picks --tag cpu19b --since -3h
python tools/q.py picks --kind online --outcomes --by pick,band --min 50 --sort net   # what each pick did (own frames, no reflex)
python tools/q.py picks --level 19 --outcomes --where "op_state=attack startup"
python tools/q.py habits --since 1211 --by opp --top 12           # the moves each opponent starts, and how they end
python tools/q.py habits --kind online --side bot --by none       # the bot's own moves: hit / blocked / whiff
python tools/q.py counters --tag cpu19b                           # the stats-row counters, per game minute
python tools/q.py trend --level 19 --since 1211 --bin 1h --plot level19.png
python tools/q.py learners --curve 91661 --plot h6m_curve.png     # one learner hour by hour (cached)
python tools/q.py setup RUN_A RUN_B          # which rules differ between two runs
```

Any query takes `--update` (index the new runs first) and these filters:
- `--since` / `--until`: `1211_1800`, `1211`, `18:00`, `-2h`, `-3d`, `today`, `yesterday`.
- `--tag GLOB[,GLOB]`, `--kind copy|online|human`, `--vs cpu|standin|person|clone|dummy`.
- `--level 19`, `--opp TEXT`, `--person subzero_2`, `--net h6m,h7p`.
- `--arm NAME` (copies only), `--flag NAME[=VALUE]`, `--with-excluded`.

`sum`, `trend` and `combos` take `--by` with any of:
- `opp`, `level`, `net`, `tag`, `kind`, `vs`, `slot`, `day`, `hour`, `setup`, `person`.
- `arm`, but for copies only.

`picks --outcomes` and `habits` take `--by` with those run columns or any column of their table (below), and
`--where COL=VALUE[,COL=VALUE]` on table columns. They count only rows where the bot had the pad.

## The numbers, and what they mean (mkx/analysis/fight.py, stats.py)

- **Rounds on copies are virtual.** Practice refills life, so a round ends once either side has taken a full bar
  since it began. The side that took the bar lost it; if both took one, the one further past lost. Damage is the
  raw life's drop per frame, capped at half a bar. An unfinished last round is left out.
- **Rounds online are the game's real rounds** (life refills at each new one):
  - A rise of more than 0.3 in either life splits rounds. Pieces under 2 s, or that do not start near full, are skipped.
  - The KO is the first row where a side stays at 0 for 30 frames.
  - A round is the bot's if it had the pad for half of it or more. Only the bot's rounds count, and rounds the person played
    are left out.
  - A match ends at a reload (the fight tick drops by more than 600) or once a side has two rounds. A match is the
    bot's if it had the pad for half of it or more.
  - Damage online uses *steadied* life: the most it reaches over the next 10 frames, so rollback flicker is not
    damage. A drop over half a bar is a refill read backwards and is dropped. Only frames the bot had the pad count.
- **Who had the pad**: each decision covers its `frames` rows; a `human_control` decision means he had it
  (`tools/takeover.py` hand-over).
- **True combos** (12-06 on, when can-block was recorded) follow the bot's own reward rule (`Env._combo_count`,
  `fight.true_combos`, index VERSION 3): a hit that lands right after a frame where the victim could block starts
  a new combo, and a frame where he is out of his hit reaction (0x46/0x42) with nothing landing ends one. A short
  could-block window while he is still in the reaction (the corner slam's 12 frames) does not end it. A combo needs
  2 or more hits. Never sum damage per decision and call it a combo (the false 48-50% of 12-06).
  - VERSION 2 used the strict split (any could-block frame ends it): it cut the 12-07 round 3 ender, one 40.0%
    combo by the game's own counter, into 30.2 + 9.8.
  - The 15-frame rule of the 12-10 lab script (`closeout/twins_envrule.py`) is not the bot's: it joins separate
    exchanges (a hit, he walks for 3 frames, attacks for 100+, gets hit again) into 44-51% 'combos'.
- **Drops** (`fight.drop_classes`, VERSION 3, after a check of the tables):
  - chip: the victim is in blockstun (0x4A/0x4B) on the drop's row or the next;
  - a hit: otherwise, he is in a hit reaction (0x46/0x42) on it or the next two (61,590 of 61,619 hits: on the
    row itself);
  - damage with no reaction: the rest (armour, damage over time: 346 drops, 25 bars on 4 hours of level-19
    copies). It counts as damage, not as a hit.
  - VERSION 2's rule (blockstun from the row before to 3 after, or a guard stance) called 150 hits in 12 runs
    chip: overheads, lows and throws that beat a guard, and combo starters right after a blocked string.
- **CPU level** (a run counts as held if it began no more than 15 s before the holder's first write):
  - Practice's label gives Very Easy 2, Easy 4, Medium 7, Hard 10, Very Hard 15. Very Hard itself spikes to 19
    for 18-29% of the time (measured 12-11).
  - A copy held at a level by `ops/level_hold.sh` gets that level from its holder log: `data/copies/level_<pid>.out`,
    matched to the slot through `data/copies/watchdog.log`.
  - Stretches without a log take a rule in `data/analysis/levels.json`. `level_src` says which: label, holder or rule.
- **Opponent names** come from the game's trait number (`mkx.movedata.variation_name`). The `char_x_<letter>`
  ending is the costume, not the variation.
- **Net**: the weights folder (`h6m`), and `step0`/`step1` = the net's update count in the run's first and last stats
  rows. The file changes under a running copy as the sync pulls new ones.
- **Won %** comes with a 95% Wilson interval. It treats rounds as independent, so it is a little narrow.
- **Even %** is the mean over opponents (5+ rounds each) of each one's win rate: a different mix of opponents does
  not move it. **Share %** = damage dealt / (dealt + taken).
- **pair**: per-opponent table on the opponents both groups played, then B - A with bootstrap intervals (runs
  resampled within each opponent). That is the fair comparison for two arms, nets or levels.

## Pitfalls

- **Online A/B arms are never shown per run or per match.**
  - The index keeps the arm as `arm_hidden`.
  - On loading, it also takes out of every per-run column what would give the arm away: the flags the arms set, any
    flag that differs between the A/B's runs, the net and its update count when the arms' nets differ, and the
    stats-row counters (`mkx/analysis/context.py` hide_ab).
  - Only `q.py online --ab NAME` (totals) and `tools/analysis/online_fights.py --ab NAME` (the verdict) read the arm.
  - The copies' arms are fine to show.
- Stand-ins are far easier than people. Judge with level 19 and the online data, not stand-ins alone.
- A new gate is checked against outcomes in old runs (route landing, damage) before it goes live (12-05: a gate cut
  every aura combo).
- A learner relearning after a fix is judged by its trend over hours to a day, not by a short window.
- **Excluded runs** (`data/analysis/exclude.txt`):
  - Runs on a wrong net, a broken setup, and the like.
  - Add a line with the reason; queries leave them out unless `--with-excluded`.
- A run still being written is indexed as it stands, and redone once its files change.
- Old runs have fewer raw columns:
  - Under 23: no move hash or block request.
  - Under 25 (before 12-06): no can-block, so no true combos.
  - Under 27 (before 12-10): no clone position.
- `meta.json` has no CPU level, no pid, no slot pid. That is why the holder logs and the watchdog log must be kept.
- **A decision's `frame` is the frame its step ended** (`mkx/runner.py` Recorder.decision logs `out.state.frame`).
  It covers the `frames` rows up to and including that frame; `fight.pad_mask` lays the decisions end to end the
  same way. The press log's frames are the press frames. (12-17: a one-off script that ran decisions forward from
  `frame` put the off-record Jacqui fight's teleport picks at her guns' ends instead of their starts.)

## The index (data/index/, not in git; `q.py index --full` rebuilds it)

`runs.parquet`, one row per run:
- What it is: `name`, `kind` (copy / online / human), `tag`, `slot`, `start`, `day`.
- The opponent: `opp_kind`, `opp`, `opp_var`, `opp_name`, `person`, `cpu_label`, `level`, `level_src`.
- The bot: `me`, `my_var`, `net`, `weights`, `arm` (copies), `arm_hidden` (online), `ab`, `setup` (active rules
  joined), `flags` (JSON of the active rules), `player`.
- Its stats rows: `step0`/`step1`, `time0`/`time1`, `curve` (the integer counters summed, JSON).
- Totals:
  - `frames`, `game_min`, `decisions`, `raw_cols`, `picks` (JSON, macro -> count), `bot_frac`.
  - `dealt`, `taken` (bars), `rounds_w`/`rounds_l`/`rounds_q`, `matches_w`/`matches_l`.
  - True combos: `b_hits`/`b_combos`/`b_combo_dmg`/`b_max_combo` (the bot's on the opponent), and `o_*` (his on the bot).
- Housekeeping: `sig`, `error`, `excluded` (added on load).

`rounds.parquet`, one row per round:
- Which: `name`, `i`, `place` (1-3 in the match online), `first`/`last` raw row.
- When and what: `start_s`, `dur_s`, `result` (W/L/?), `kind` (virtual / real).
- The bot's part: `bot`, `bot_frac`, `dealt`, `taken`.

In Python: `from mkx.analysis import index; runs, rounds = index.load()`.

`runs_view.csv`, `rounds_view.csv`: the same as plain CSV for readers without pandas, with
levels and exclusions applied, online arms hidden and the copies' arm as `variant`.

`tables/<table>_<MMDD>.npz` (VERSION 2 on; VERSION 3 from 12-11 evening), one file per table per day, numpy only
(`mkx/analysis/tables.py` has every column):
- `decisions`: every decision of the bot: `pick`, `idle` (only moved or guarded), `reflex` / `reflex_move` (a
  reflex pressed inside the decision: 3.8% of online decisions, and 21.6 of the 23.7 bars 'dealt during idle
  picks' on 12-11 online), both states
  (`fight.state_name`: blocking, airborne, attack startup / active / recovery, getting up, neutral/walking,
  dash/run, throwing, already in hitstun, other), `dist` and `band` (close < 150 <= mid < 300 <= far < 450 <=
  full; 12-11: 36 / 39 / 20 / 5% of decisions), backs to the wall, lives, meters, the opponent's current move
  and its block height, the bot's can-block flag, and what followed: damage and chip each way over the
  decision's own frames (`*_own`: what the pick did) and over 1 s (`*_60`: runs on into the next decisions, so
  what followed), frames to the first hit each way, whether the opponent blocked.
- `combos`: every hit sequence both ways (`side` bot / opp; 12-06 on), with `opener` / `opener_kind` (bot: the
  press that started it, a pick or the reflex that pressed it; reflexes open 29% of the bot's combo damage online
  on 12-11; opponent: his move at the first hit), the first move, the victim's state, distance, cornered.
- `moves`: every move either fighter started (hash changes, attack starts, throw attempts): name, `follow` (an
  outcome animation of the move before: SpearHit, SpearBlock, HellFireHit, TakedownHit, pFuncSupermoveHit; not an
  attack of its own, and the move before it now gets its outcome: the spear reads 85% hit online instead of a
  whiff), block height, range, the defender's state, `own_len`, then `hit` / `blocked` / `stuffed` (hit out of
  its start-up) / `whiff` (none of those) within `dur` (until the next move that is not a follow-up, at most 90
  frames), `dmg`, `back_t` / `back_ph` / `back_dmg` (the defender's hits back), `punish` (hit back in its
  recovery or right after it), `after45` (VERSION 2's punish: the 45 frames after `dur`, which mostly caught the
  attacker's next move), `prev` (the attacker's move just before, within 30 frames). `ph0` is 1 for nearly every
  move, string parts included.
- Press rows: `tables.press_rows(presses, raw[:, 0], (raw[:, 17], raw[:, 18]))`. The game's frame counter starts
  over inside some runs (a rematch; 23 of 398 runs on 12-11), so a press is matched by frame, order and pad.
- Every table has `run`, `r` (first raw row), `t` (seconds), `pad` (the bot had the pad), `rnd` (round `i`).

In Python: `from mkx.analysis import tables; d = tables.load("moves", days=["1211"], columns=[...])` (numpy) or
`tables.frame(...)` (pandas). Learner curves: `data/index/learners/<job>.csv` (written by `q.py learners --curve`).

## Not built yet (the gaps, 12-11 evening)

- **The windows are fixed**: 1 s after a decision, 90 frames per move, 45 frames after a move for a punish. A slow
  projectile or a long string can fall outside them; read the frames before trusting one case.
- **Round ends and recording gaps count as hits** (found 12-11):
  - a round that ends by timeout or by the opponent quitting shows as one row where the loser's life drops to 0:
    1209_031622_online_ab_s9 row 3479 (45.6% at once, 14.6 s into the round: a quit, and the top of `combos
    --list` with 61.5%), 1207_003641_online_h6m_s9 row 8336 (35.6%, 87 s into the round: a timeout, the loser
    goes into the dazed 0x460d state);
  - recording gaps: the frame counter jumps by 30+ frames and the damage of the gap lands on one row (12-11
    copies: 25 jumps in 400 runs, 26 rows with damage, 2.5 bars; online 34 jumps, 1 with damage).
  - The largest real one-row drops are 19% (parries, EX powerslams, Rock Fist EX; 211 online and 400 copy runs
    scanned). The fix: a 'lump' class in `fight.drop_classes` for a row with a drop above 0.25 or a frame jump.
- **`blocked` can carry over** from an earlier blocked part of a string (the table check: 13 of 312 bot and 39 of
  345 opponent blocked moves had no chip and no new blockstun).
- **Learner curves are not joined to runs** by time (the learner's `t` is seconds since it started).
- **Human recordings' decisions** are the labelled pad actions, one per frame or so, not policy picks.
- **People's recordings (data/human_runs, 12-02)**:
  - Life never reaches 0 there: rounds end with the loser at 0.03-3% of a bar. So they are read with a KO line of
    1% (`real_rounds(..., ko=0.01)`).
  - Only a few rounds are found: 4 in the 17-minute Sub-Zero / Scorpion session. The table check found why: the
    round winner's life does not refill at the next round in these recordings. Do not use their rounds; split at
    the loser's refill if rounds are ever needed.
- **Plots**: only `trend --plot` and `learners --curve --plot` so far.
