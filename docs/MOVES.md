# MKX move data

`data/moves/mkx_moves.json` holds 3,150 move rows for 33 characters and 2,218
combo routes. This page lists the sources, checks the frame data against an
independent source, and gives digests for Scorpion (Ninjitsu and Hellfire)
and Sub-Zero (Grandmaster).

The dataset is built by `tools/parse_mko_moves.py` and
`tools/build_movedata.py`. The digests come from
`python tools/make_moves_doc.py [Character Variation ...]`; with no
arguments it writes the three named above.

## Sources

- **Hit level, damage, frame data, variations:** the game's own move tables,
  read from `MKScript/CHAR_*_A.mko` in the install folder
  (`tools/parse_mko_moves.py`). These are the numbers the pause menu's Move
  List shows. How the table was found: [MEMORY_MAP.md](MEMORY_MAP.md), "The
  move table".
- **Display names and special-move inputs:** the MKKomplete fan site, joined
  to the game's rows by input (basic attacks, kombos) or by name (specials;
  the `link` field is the match score, and low scores are guesses).
- **Combo routes:** the descriptions of ahmz1404's combo-guide playlist on
  YouTube (97 videos, 2015 to 2019; the later videos are post-patch).

## Reading the tables

- **Inputs:** `b f u d` are back, forward, up, down; `1 2 3 4` are front
  punch, back punch, front kick, back kick; `bl` is block and `th` throw.
  `b,f,1` is back, forward, front punch; `+` joins inputs pressed together.
- **Combo routes:** `~` means cancel into, `mb` meter burn (the EX version),
  `nj2` / `njp` a neutral jump with 2 / a punch, `j1` a button in a jump, and
  `run` forward, forward + block. Routes write strings and motions in
  shorthand: `214` is the string 2,1,4, `bf4` is b,f,4, `db3` is d,b,3.
- **Frames:** start-up, active and recover are frame counts (60 per second).
  On block and on hit are the attacker's frame advantage: negative means the
  defender acts first. Cancel is the frame from which the move can be
  cancelled into a special; 0 means the table gives none.
- **Hits:** the hit level. `type4` is the game's hit level 4, the one value
  its numbering leaves unnamed. Hell Fire uses it, and so do other
  characters' stomps, ground pounds and air throws. It is taken to be
  unblockable: EX Hell Fire got through standing and crouching blocks 28 of
  28 (see [MEMORY_MAP.md](MEMORY_MAP.md)).
- **Specials** have one row per version, in the game's order: plain, then EX.
  The teleport has four rows: ground plain and EX, then air plain and EX.
  Both Burner (Flame Aura) rows show the EX input; the plain input is d,b,4.
- **Projectile specials** (Spear, Fire Ball, Ice Ball, Ice Klone) show a long
  active window and a negative recover value, as stored in the game's table.
- Rows with no display name show the game's own key, for example the X-rays
  `SC_SUPERMOVE` and `SZ_Supermove`.

## Check against the SuperCombo wiki

The SuperCombo wiki has hand-copied in-game frame data for ten characters
(saved in `data/moves/raw/supercombo/`). Comparing it with the parsed game
files checks the parser. For each character: the wiki's rows that have
numbers, how many of them have the same six frame numbers (start-up, active,
recover, block and hit advantage, cancel) in the game-file data, and how many
of those also have the same hit level.

| Character | Wiki rows with numbers | Same six frame numbers | Hit level also the same |
|---|---|---|---|
| Ermac | 111 | 95 (86%) | 93 |
| Cassie Cage | 72 | 64 (89%) | 62 |
| D'Vorah | 74 | 71 (96%) | 66 |
| Ferra/Torr | 70 | 60 (86%) | 50 |
| Erron Black | 90 | 70 (78%) | 68 |
| Jacqui Briggs | 83 | 70 (84%) | 67 |
| Jason | 73 | 66 (90%) | 49 |
| Alien | 94 | 88 (94%) | 58 |
| Bo' Rai Cho | 106 | 94 (89%) | 91 |
| Goro | 61 | 53 (87%) | 50 |

## Digests

### Scorpion (Ninjitsu)

**Basic Attacks**

| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |
|---|---|---|---|---|---|---|---|---|---|
| Palm Strike | 1 | high | 2 | 9 | 2 | 10 | +2 | +11 | 16 |
| Down Strike | b+1 | mid | 3 | 11 | 3 | 28 | -8 | +24 | 17 |
| Low Poke | d+1 | mid | 2 | 6 | 2 | 18 | -7 | +11 | 18 |
| Crescent Punch | 2 | high | 3 | 9 | 4 | 26 | -12 | +2 | 16 |
| Doom Slice | b+2 | mid | 7 | 17 | 4 | 33 | -14 | +59 | 0 |
| Doom Blade | f+2 | mid | 9.75 | 15 | 12 | 28 | -11 | +41 | 22 |
| Uppercut | d+2 | high | 14 | 8 | 7 | 35 | -16 | +25 | 0 |
| Side Kick | 3 | high | 5 | 7 | 5 | 20 | +2 | +26 | 15 |
| Shin Strike | b+3 | low | 3 | 11 | 5 | 30 | -11 | +5 | 19 |
| Hop Kick | f+3 | mid | 5 | 12 | 2 | 34 | -8 | +4 | 19 |
| Toe Kick | d+3 | low | 2 | 7 | 2 | 15 | -4 | +12 | 16 |
| Roundhouse | 4 | high | 7 | 10 | 1 | 25 | +2 | +7 | 21 |
| Downfall | b+4 | low | 8.65 | 13 | 6 | 30 | -4 | +18 | 18 |
| Flame Heel | f+4 | overhead | 7 | 25 | 3 | 23 | -8 | +10 | 39 |
| Low Kick | d+4 | low | 3 | 8 | 2 | 15 | -7 | +18 | 18 |

**Combo Attacks**

| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |
|---|---|---|---|---|---|---|---|---|---|
| Torment | 1,1 | mid | 3 | 7 | 2 | 16 | +1 | +18 | 16 |
| Damnation | 1,1,4 | mid | 5 | 13 | 2 | 27 | -1 | +43 | 24 |
| Brimstone | 1,2 | mid | 3 | 7 | 5 | 19 | -6 | +18 | 17 |
| Gravedigger | 1,2,3 | mid | 5 | 9 | 2 | 28 | -2 | +27 | 16 |
| Grievance | b+1,2 | mid | 3 | 16 | 3 | 24 | -4 | +4 | 22 |
| Affliction | b+1,2,1 | mid | 9 | 16 | 3 | 36 | -1 | +19 | 0 |
| Eternal Flame | 2,1 | mid | 3 | 13 | 2 | 13 | +2 | +24 | 18 |
| Dead End | 2,1,2 | overhead | 9 | 20 | 4 | 37 | -4 | +23 | 0 |
| Eternal Vengeance | 2,1,4 | mid | 5 | 22 | 2 | 25 | +2 | +33 | 24 |
| Judgment Day | b+3,2 | mid | 5 | 18 | 3 | 25 | -9 | +23 | 21 |
| Soulless | b+3,2,f+2 | overhead | 9 | 15 | 3 | 43 | -12 | +6 | 0 |
| Cataclysm | f+4,2 | mid | 7 | 11 | 2 | 37 | -7 | +17 | 0 |

**Special Moves**

| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |
|---|---|---|---|---|---|---|---|---|---|
| Teleport | d,b,3 | mid | 5 | 21 | 3 | 30 | -23 | +18 | 0 |
| Teleport | d,b,3 | mid | 9.75 | 21 | 23 | 34 | -24 | +46 | 0 |
| Teleport | d,b,3 | mid | 5 | 20 | 9 | 35 | -26 | +15 | 0 |
| Teleport | d,b,3 | mid | 9.75 | 20 | 25 | 36 | -28 | +42 | 0 |
| Spear | b,f,1 | high | 3 | 23 | 101 | -52 | -23 | +56 | 0 |
| Spear | b,f,1 | high | 5 | 19 | 101 | -60 | -5 | +56 | 47 |
| Takedown | b,f,4 | low | 11 | 11 | 8 | 58 | -32 | +15 | 0 |
| Takedown | b,f,4 | low | 15 | 11 | 8 | 58 | -32 | +15 | 0 |

**Xray**

| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |
|---|---|---|---|---|---|---|---|---|---|
| SC_SUPERMOVE |  | mid | 33.7 | 21 | 20 | 20 | 0 | +2 | 0 |

**What a bot needs from this**

- Lows (must be blocked crouching): b+3, b+4, d+3, d+4
- Overheads (must be blocked standing): 2,1,2, b+3,2,f+2, f+4
- Fastest normals: d+1 (6f), 3 (7f), d+3 (7f), d+2 (8f)
- Most punishable when blocked: d+2 (-16), b+2 (-14), 2 (-12), b+3,2,f+2 (-12), f+2 (-11), b+3 (-11)
- Plus on block: 1 (+2), 3 (+2), 4 (+2), 1,1 (+1), 2,1 (+2), 2,1,4 (+2)

**Combo routes: Mortal Kombat X: SCORPION Beginner Combo Guide** (2015-05-08, https://www.youtube.com/watch?v=SKZd3won5H8)

- *Midscreen*
  - `ALL VARIATIONS`
  - `f+4, bf4`
  - `123, bf1, nj2, f+4, bf4`
  - `123, bf1, nj2, j4, db3, d+2`
  - `214, db3, d+2`
  - `f+4, bf1, j1, 214, db3, d+2`
  - `j1, 214, db3, 21, bf1, nj2, f+4, bf4`
  - `j1, 214, db3, 21, x-ray`
  - `NINJUTSU`
  - `b+2, b+2, d+2`
  - `f+2, b+2, b+2, d+2`
  - `f+2, b+2, nj2, f, d+2`
  - `f+2, 4, bf1, j1, 214, db3, d+2`
  - `b+2, 4, bf1, j1, 214, db3, d+2`
  - `INFERNO`
  - `123, db4, f, nj2, d+2`
  - `123, db4, f+4, bf4`
  - `123, db4, f, nj2, f+4, bf4`
  - `123, db4, f, nj2, j4, db3, d+2`
  - `123, db4, j1, 214, db3, d+2`
  - `123, db4, j1, 214, db3, 21, bf1, nj2, f, d+2`
  - `j1, 214, db3, 21, db4, b, j2, f+4, bf1, nj2, f+4, bf4`

### Scorpion (Hellfire)

**Basic Attacks**

| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |
|---|---|---|---|---|---|---|---|---|---|
| Palm Strike | 1 | high | 2 | 9 | 2 | 10 | +2 | +11 | 16 |
| Down Strike | b+1 | mid | 3 | 11 | 3 | 28 | -8 | +24 | 17 |
| Low Poke | d+1 | mid | 2 | 6 | 2 | 18 | -7 | +11 | 18 |
| Crescent Punch | 2 | high | 3 | 9 | 4 | 26 | -12 | +2 | 16 |
| Flame Fist | b+2 | mid | 7 | 17 | 4 | 35 | -2 | +44 | 0 |
| Crushing Blow | f+2 | overhead | 9 | 17 | 3 | 31 | -6 | +18 | 0 |
| Uppercut | d+2 | high | 14 | 8 | 7 | 35 | -16 | +25 | 0 |
| Side Kick | 3 | high | 5 | 7 | 5 | 20 | +2 | +26 | 15 |
| Shin Strike | b+3 | low | 3 | 11 | 5 | 30 | -11 | +5 | 19 |
| Hop Kick | f+3 | mid | 5 | 12 | 2 | 34 | -8 | +4 | 19 |
| Toe Kick | d+3 | low | 2 | 7 | 2 | 15 | -4 | +12 | 16 |
| Roundhouse | 4 | high | 7 | 10 | 1 | 25 | +2 | +7 | 21 |
| Sweep | b+4 | low | 7 | 8 | 5 | 27 | -9 | +19 | 0 |
| Flame Heel | f+4 | overhead | 7 | 25 | 3 | 23 | -8 | +10 | 39 |
| Low Kick | d+4 | low | 3 | 8 | 2 | 15 | -7 | +18 | 18 |

**Combo Attacks**

| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |
|---|---|---|---|---|---|---|---|---|---|
| Torment | 1,1 | mid | 3 | 7 | 2 | 16 | +1 | +18 | 16 |
| Damnation | 1,1,4 | mid | 5 | 13 | 2 | 27 | -1 | +43 | 24 |
| Brimstone | 1,2 | mid | 3 | 7 | 5 | 19 | -6 | +18 | 17 |
| Gravedigger | 1,2,3 | mid | 5 | 9 | 2 | 28 | -2 | +27 | 16 |
| Grievance | b+1,2 | mid | 3 | 16 | 3 | 24 | -4 | +4 | 22 |
| End Game | b+1,2,1 | mid | 5 | 16 | 5 | 24 | -1 | +42 | 29 |
| Eternal Flame | 2,1 | mid | 3 | 13 | 2 | 13 | +2 | +24 | 18 |
| Eternal Vengeance | 2,1,4 | mid | 5 | 22 | 2 | 25 | +2 | +33 | 24 |
| Judgment Day | b+3,2 | mid | 5 | 18 | 3 | 25 | -9 | +23 | 21 |
| Catastrophe | b+3,2,f+2 | overhead | 7 | 12 | 5 | 32 | -9 | +19 | 17 |

**Special Moves**

| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |
|---|---|---|---|---|---|---|---|---|---|
| Teleport | d,b,3 | mid | 5 | 21 | 3 | 30 | -23 | +18 | 0 |
| Teleport | d,b,3 | mid | 9.75 | 21 | 23 | 34 | -24 | +46 | 0 |
| Teleport | d,b,3 | mid | 5 | 20 | 9 | 35 | -26 | +15 | 0 |
| Teleport | d,b,3 | mid | 9.75 | 20 | 25 | 36 | -28 | +42 | 0 |
| Spear | b,f,1 | high | 3 | 23 | 101 | -52 | -23 | +56 | 0 |
| Spear | b,f,1 | high | 5 | 19 | 101 | -60 | -5 | +56 | 47 |
| Takedown | b,f,4 | low | 11 | 11 | 8 | 58 | -32 | +15 | 0 |
| Takedown | b,f,4 | low | 15 | 11 | 8 | 58 | -32 | +15 | 0 |
| Fire Ball | d,b,1 | high | 7 | 35 | 200 | -171 | -11 | +11 | 0 |
| Fire Ball | d,b,1 | high | 10 | 35 | 200 | -171 | +8 | +11 | 0 |
| Hell Fire | d,b,2 | type4 | 6 | 27 | 4 | 32 | +10 | -1 | 0 |
| Hell Fire | d,b,2 | type4 | 9 | 27 | 4 | 32 | +10 | -1 | 0 |
| Burner | d,b,4+bl | mid | 6 | 18 | 29 | 0 | -11 | +13 | 0 |
| Burner | d,b,4+bl | mid | 8 | 18 | 29 | 0 | -11 | +13 | 0 |

**Xray**

| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |
|---|---|---|---|---|---|---|---|---|---|
| SC_SUPERMOVE |  | mid | 33.7 | 21 | 20 | 20 | 0 | +2 | 0 |

**What a bot needs from this**

- Lows (must be blocked crouching): b+3, b+4, d+3, d+4
- Overheads (must be blocked standing): b+3,2,f+2, f+2, f+4
- Fastest normals: d+1 (6f), 3 (7f), d+3 (7f), d+2 (8f)
- Most punishable when blocked: d+2 (-16), 2 (-12), b+3 (-11)
- Plus on block: 1 (+2), 3 (+2), 4 (+2), 1,1 (+1), 2,1 (+2), 2,1,4 (+2)

**Combo routes: Mortal Kombat X: SCORPION Beginner Combo Guide** (2015-05-08, https://www.youtube.com/watch?v=SKZd3won5H8)

- *Midscreen*
  - `ALL VARIATIONS`
  - `f+4, bf4`
  - `123, bf1, nj2, f+4, bf4`
  - `123, bf1, nj2, j4, db3, d+2`
  - `214, db3, d+2`
  - `f+4, bf1, j1, 214, db3, d+2`
  - `j1, 214, db3, 21, bf1, nj2, f+4, bf4`
  - `j1, 214, db3, 21, x-ray`
  - `NINJUTSU`
  - `b+2, b+2, d+2`
  - `f+2, b+2, b+2, d+2`
  - `f+2, b+2, nj2, f, d+2`
  - `f+2, 4, bf1, j1, 214, db3, d+2`
  - `b+2, 4, bf1, j1, 214, db3, d+2`
  - `INFERNO`
  - `123, db4, f, nj2, d+2`
  - `123, db4, f+4, bf4`
  - `123, db4, f, nj2, f+4, bf4`
  - `123, db4, f, nj2, j4, db3, d+2`
  - `123, db4, j1, 214, db3, d+2`
  - `123, db4, j1, 214, db3, 21, bf1, nj2, f, d+2`
  - `j1, 214, db3, 21, db4, b, j2, f+4, bf1, nj2, f+4, bf4`

**Combo routes: Mortal Kombat X: SCORPION (Hellfire) NEW Combo Guide** (2016-10-13, https://www.youtube.com/watch?v=EeFofUe_vJI)

- *Midscreen*
  - `f4~db4, [ 3 / 4]~bf4 - (3 is easier but 4 does more damage) - 25-27%`
  - `b2, run, 214~db3, d2 - 27%`
  - `[ 114 / (123) / 214 ]~db3, (run), d2 - 23-26%`
  - `[ 114 / (123) / 214 ]~db3, (run), 21~bf1, jump over 2, f4~[ db3 / bf4 ] - 25-32%`
  - `123~db3, run, 4~bf1, jump over 2, f4~[ db3 / bf4 ] - 30-32%`
  - `neutral jump 2, jump 3~db3, 21~bf1, jump over 2, f4~db4, [ 3 / 4 ]~[ db3 / bf4 ] - 30-32%`
  - `[ 114 / (123) / 214 ]~db3, (run), 21~bf1, jump over 2, f4~db4, [ 3 / 4 ]~[ db3 / bf4 ] - 29-36%`
  - `123~db3, run, 4~bf1, jump over 2, f4~db4, [ 3 / 4 ]~[ db3 / bf4 ] - 34-37%`
  - `[ 114 / (123) / 214 ]~db3, (run), 21~bf1, jump over 2, f4~db4, 21~db1[hold 1, run], 4~[ db3 / bf4 ] - 30-37%`
  - `21~db1[hold 1, run], b12~db4, 214~db3, 21~bf1, jump over 2, f4~[ db3 / bf4 ] - 34-36%`
  - `b3~db1[hold 1, run], 214~db3, 21~bf1, jump over 2, f4~db4, [ 3 / 4 ]~[ db3 / bf4 ] - 31-34%`
  - `[ 21 / b12 / f4 ]~db4, 214~db3, 21~bf1, jump over 2, 4~db3 - 36-38`
  - `[ 21 / b12 / f4 ]~db4, 214~db3, 21~bf1, jump over 2, f4~bf4 - 37-40%`
- *1 Bar*
  - `[ b3 / f3 ]~db3 mb, jump 3~db3, 21~bf1, jump over 2, f4~db4, 3~[ db3 / bf4 ] - 30-31%`
- *Corner*
  - `f4~db4, 123~db3, 4~bf1, jump over 2, 4~bf4 - 40%`
- *X-Ray*
  - `f4~db4, 214~db3, [ 21 / 4 ]~x-ray - 50-52%`

### Sub-Zero (Grandmaster)

**Basic Attacks**

| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |
|---|---|---|---|---|---|---|---|---|---|
| Back Hand | 1 | high | 2 | 7 | 2 | 15 | 0 | +6 | 14 |
| Gut Buster | b+1 | mid | 3 | 11 | 3 | 29 | -4 | 0 | 22 |
| Quick Chop | f+1 | mid | 3 | 10 | 2 | 24 | -5 | +16 | 14 |
| Low Chop | d+1 | mid | 2 | 7 | 2 | 14 | -3 | +15 | 16 |
| Straight Chop | 2 | high | 3 | 10 | 2 | 29 | -12 | +9 | 18 |
| Overhead Smash | b+2 | overhead | 9 | 17 | 3 | 22 | -13 | +45 | 0 |
| Rising Fist | d+2 | high | 14 | 11 | 4 | 42 | -20 | +24 | 0 |
| Gut Kick | 3 | high | 5 | 14 | 2 | 27 | -1 | +11 | 19 |
| Knee Breaker | b+3 | low | 3 | 14 | 3 | 20 | -5 | +6 | 20 |
| Chin Breaker | f+3 | mid | 5 | 9 | 3 | 30 | -5 | +3 | 23 |
| Shin Shatter | d+3 | low | 2 | 9 | 2 | 12 | -1 | +14 | 15 |
| Roundhouse | 4 | high | 7 | 15 | 3 | 24 | 0 | +13 | 23 |
| Ice Trip | b+4 | low | 7 | 15 | 2 | 26 | -5 | +23 | 0 |
| Quick Kick | f+4 | mid | 5 | 12 | 2 | 38 | -3 | +1 | 18 |
| Low Kick | d+4 | low | 3 | 9 | 6 | 18 | -6 | +17 | 18 |

**Combo Attacks**

| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |
|---|---|---|---|---|---|---|---|---|---|
| Frosty | 1,1 | mid | 2 | 10 | 2 | 31 | -5 | +7 | 17 |
| Hailstone | 1,1,2 | mid | 9 | 19 | 5 | 41 | -9 | +23 | 0 |
| Permafrost | 1,1,4 | low | 5 | 19 | 4 | 28 | -14 | +18 | 0 |
| Black Ice | 1,2 | low | 3 | 12 | 7 | 22 | -6 | +11 | 22 |
| Ice Age | f+1,2 | mid | 9 | 18 | 2 | 22 | -2 | +40 | 0 |
| Tundra | 1,2,3 | mid | 5 | 16 | 5 | 20 | -8 | +39 | 26 |
| Snow Fall | b+1,2 | mid | 7 | 12 | 4 | 25 | -6 | +20 | 19 |
| Cold Punish | 2,4 | mid | 5 | 13 | 4 | 25 | -5 | +27 | 20 |
| Ice Pain | 2,4,2 | mid | 7 | 19 | 7 | 25 | -15 | +45 | 0 |
| Ices Up | b+3,3 | low | 3 | 13 | 3 | 24 | -8 | +12 | 19 |
| Cold Encounter | b+3,3,d+4 | low | 7 | 20 | 3 | 22 | -12 | +31 | 23 |
| Absolute Zero | f+3,3 | low | 9.65 | 9 | 25 | 19 | -4 | +45 | 22 |
| Cold Blooded | f+4,2 | mid | 2 | 22 | 4 | 26 | -7 | +6 | 33 |
| Ability To Freeze | f+4,2,1+3 | mid | 9 | 13 | 2 | 37 | -11 | 0 | 0 |

**Special Moves**

| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |
|---|---|---|---|---|---|---|---|---|---|
| Ice Blast | d,f,2+bl | mid | 9 | 23 | 4 | 24 | -5 | +37 | 0 |
| Ice Blast | d,f,2+bl | mid | 8 | 15 | 4 | 14 | -10 | +58 | 0 |
| Ice Ball | d,f,2 | high | 0 | 31 | 200 | -164 | -18 | +114 | 0 |
| Ice Ball | d,f,2 | mid | 0 | 21 | 200 | -155 | -8 | +105 | 0 |
| Slide | b,f,4 | low | 8 | 9 | 12 | 14 | -22 | +30 | 0 |
| Slide | b,f,4 | low | 10.65 | 9 | 12 | 21 | -22 | +24 | 0 |
| Ice Klone | d,b,2 | mid | 0 | 8 | 150 | -118 | -4 | +85 | 0 |
| Ice Klone | d,b,2 | mid | 0 | 6 | 240 | -223 | +11 | +100 | 0 |

**Xray**

| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |
|---|---|---|---|---|---|---|---|---|---|
| SZ_Supermove |  | mid | 31 | 13 | 1 | 15 | +19 | +3 | 0 |

**What a bot needs from this**

- Lows (must be blocked crouching): 1,1,4, 1,2, b+3, b+3,3, b+3,3,d+4, b+4, d+3, d+4, f+3,3
- Overheads (must be blocked standing): b+2
- Fastest normals: 1 (7f), d+1 (7f), f+3 (9f), d+3 (9f)
- Most punishable when blocked: d+2 (-20), 2,4,2 (-15), 1,1,4 (-14), b+2 (-13), 2 (-12), b+3,3,d+4 (-12), f+4,2,1+3 (-11)
- Plus on block: none

**Combo routes: Mortal Kombat X: SUB-ZERO Combo Guide** (2015-08-05, https://www.youtube.com/watch?v=jyt2falDOSg)

- *Universal Kombos*
  - `11, bf4`
  - `12, bf4`
  - `b33, bf4`
  - `f42, bf4`
  - `f33, bf4`
  - `123, bf4`
  - `b2, bf4`
  - `b12, bf4`
  - `nj2, j2, run, 1, f42, bf4`
  - `b12, df2, f, nj2, d2`
  - `b12, df2, b, j2, 123, bf4`
  - `b2, run, f42, bf4`
  - `242, run, 1, f42, bf4`
  - `b12, df2, b, j1, 242, run, f42, bf4`
  - `b33, df2 mb, b, j1, 242, run, 1, f42, bf4`
  - `b12, xray`
- *Cryomancer Kombos*
  - `nj2, j2, run, f42 1+3`
  - `b2, run, f42 1+3`
  - `b12, df2, b, j1, b2, run, f42 1+3`
  - `db1 mb, run, f42 1+3`
  - `b12, db2 mb, b2, run, f42 1+3`
- *Grandmaster + Unbreakable Kombos*
  - `nj2, j2, run, f42 1+3`
  - `b2, run, f42 1+3`
  - `242, run, 1, f42 1+3`
  - `b12, df2, b, j1, 242, run, f42 1+3`
  - `b33, df2 mb, b, j1, 242, run, 1, f42 1+3`
- *Grandmaster Kombos*
  - `db1 mb, run, f42, bf4`
  - `db1 mb, run, f42 1+3`
  - `db2 - bf4 mb, ff, nj2, f42, bf4`
  - `db2 - bf4 mb, ff, nj2, f42 1+3`
- *Unbreakable Kombos*
  - `db2 - b2, run, f42, bf4`
  - `db2 - b2, run, f42 1+3`

