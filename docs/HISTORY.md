# History of the Hellfire Scorpion bot

This page is a condensed history of the bot, from the state it was in on 2 December 2026 to the final freeze on 18
December 2026, with one fix on 20 December (section 20). The bot plays Mortal Kombat X (PC, Steam) as Hellfire
Scorpion. It reads both fighters 60 times a second, picks a move with a neural network and
presses buttons on a virtual Xbox controller. The goal was to beat adain, the developer, or Gus,
a friend who plays the game and built a separate bot. By the wrap-up on 18 December 2026 the bot beat both.

Online, the bot played only in private matches against people who knew it was a bot, never in ranked or public
matches. The code and the trained networks are private.

## Terms

- **Notation:** b, f, u, d are back, forward, up, down; 1, 2, 3, 4 are front punch, back punch, front kick, back
  kick. b+3 is back and 3 pressed together; 1,2,3 is a string of three buttons; d2 is down and back punch.
- **Frame data, plus and minus:** how many frames (1/60 s each) a move takes to start, stays active and recovers. A
  move that is -8 on block leaves the attacker busy 8 frames after the defender is free; a plus move leaves the
  attacker free first.
- **Stuffed:** hit out of a move's start-up. **Chip:** the small damage some moves do through a block.
- **Hit confirm:** going on into a combo only if the first hit connected. **True combo:** hits the opponent could
  not block in between, judged by the game's own can-block flag.
- **FBC (fireball run cancel):** Hellfire Scorpion's fireball cancelled into a run, used for pressure and in combos.
- **Oki:** pressure on an opponent who is knocked down and getting up. **Breaker:** a combo breaker; it costs the
  defender 2 bars of meter. **Anti-air:** an attack that hits a jumping opponent.
- **Macro:** a short input script the bot can pick: a walk, a block, a normal, a special or a combo route.
  **Reflex or rule:** hand-written code that acts, or forbids a pick, in one situation.
- **DQN (deep Q-network):** a network that scores each move by the reward expected to follow. Double DQN and a
  dueling head are standard refinements; the bot used an ensemble of two such networks.
- **GRU (gated recurrent unit):** a layer that carries a memory from one decision to the next. **R2D3:** a recipe
  for a recurrent DQN that also learns from recorded demonstrations.
- **Copy:** a game instance that plays only for training. **Lockstep:** the copy waits for the bot's input each frame.
- **Level 19:** the CPU's hardest level on the game's internal 0-19 scale. Practice mode's Very Hard is level 15
  with short spikes to 19.
- **Virtual round:** Practice mode refills life, so on the copies a round ends once either side has taken a full
  life bar. **Damage share:** damage dealt divided by damage dealt plus damage taken.
- **A/B test:** arm A runs without a change, arm B with it. Online, each match drew its arm at random and the arm
  was hidden from the player. **Paired test:** two copies side by side against the same opponents, one arm each.
- **Stand-in:** an opponent net trained to imitate people's online play. **Sparring partner:** a second bot that
  drives player 2 on a copy. **Exploiter:** a sparring partner trained only to beat the current bot.

## Nets

| Name | What it was |
|---|---|
| h2hard, h3mix, h4mix, h5 | The first DQN nets (3-4 December), trained against the Hard and Very Hard CPU. |
| h6 | h5's recipe restarted on clean data after the input audit (5 December). Stopped. |
| h6m | h6 with masked targets. The main net from 6 to 16 December. |
| h6o, h6a, h6n, h7p | Challengers to h6m (7-11 December): a 5% share of online fights, training on hidden frames, no demonstrations, stand-in fights counted as people. None replaced it. |
| v2, v2r | Brain v2 (R2D3), first trained on 12 December. v2r is v2 retrained against memorizing its training fights. It played online from 12 December and was the only main net from 16 December. |

## 1. Reading the game and pressing buttons

By 2 December 2026 these parts worked against the live game:

- **Eyes:** both fighters are read 60 times a second with no missed frames: life,
  position, meter, stamina, what each fighter is doing (walking, blocking, attacking, hit, thrown) and the attack
  phase (start-up, active, recovery).
- **Hands:** a virtual controller. The loop keeps time with the game, so inputs land on exact frames.
- **Moves:** 35 macros for Scorpion: movement, blocks, normals, throws, spear, teleport, takedown and X-ray.
- **Recording and learning:** every frame and decision was saved to disk. A learner trained a small network on the
  recordings while a live loop played the newest network.

Move data for every character (hit level, damage, frame data) was collected, with
about 2,200 combo routes from the web.

## 2. First bots and the first learner

The first brains were a random bot and a hand-written rule bot, kept as baselines, and PolicyBot, which runs the
trained network in plain numpy. The learner was a Double DQN over the macros. Its reward was damage dealt minus
damage taken, discounted over about the next 4 seconds, with 5-step returns. The first goal was to beat the CPU in
Practice (Medium, then Hard, then Very Hard), measured in life bars dealt and taken per game minute with
exploration off. One hour of play gives about 36,000 decisions and the network was tiny (a few hundred thousand
weights), so experience, not compute, was the limit.

## 3. Recorded human play (2 December 2026)

adain and Gus played each other online on 2 December 2026 with both players' inputs recorded. adain, as
player 1, played Grandmaster Sub-Zero, Predator (Hish-Qu-Ten) and Raiden (Thunder God); Gus played Hellfire
Scorpion, Leatherface (Killer) and Kenshi (Possessed). The three matchups lasted 17.1, 30.5 and 11.8 minutes. The
six runs were converted into the bot's format (7,388 to 20,021 decisions each). Attacks were anchored on the frames
where the game started a move; everything else became held input in 6-frame decisions. When the opponent attacked
within range, Gus's Scorpion blocked 62% of the time and adain's Sub-Zero 53%. The bot, after one night of
training, blocked 4% of the time.

Gus's Hellfire Scorpion run (about 10,800 decisions) became the demonstration set. h6m drew 25% of every batch from
it, with a margin loss in the style of DQfD (Deep Q-learning from Demonstrations) that pushes the demonstrated
move's score above the others, so each of those decisions was replayed about 62 times as often as each of the
bot's own. h6n, trained without them, came out level with h6m. Brain v2 used a 5% share.

## 4. Sped-up game copies (3 December 2026)

Playing at normal speed was too slow to learn from, so several copies of the game ran at once, faster than real time.

- A fight at double speed missed 5 frames in 7,200.
- Three copies ran at once, each with its own bot. Together they played about 1,300 fight frames a second, about 22
  times real time, at 74% CPU.
- A watchdog restarted whatever broke. In a test it killed a frozen trainer 25 s after the freeze and had a killed
  copy playing again 34 s later.
- The learner moved to the university's GPU cluster: about 210 updates a second, against 60 on the PC's CPU.

## 5. Reflexes and the first nets against the CPU (3-4 December 2026)

Rules could be tested in minutes, so they came first:

- **Reading the attack:** the incoming hit's height from its first start-up frame, and its move hash joined to the
  frame data. A Very Hard Hellfire Scorpion's highs, mids, lows and overheads were all blocked. Only the
  unblockable EX Hell Fire hit, and a teleport reflex took that to zero.
- **Punish:** against the CPU's f+4 (-8 on block), d+1 hit 59% of the time. Punishing raised damage dealt from 5% to
  29% of a bar a minute.
- **Whiff punish** (A/B): 9.2% of a bar a minute against 0.0%; 12 of 12 hit.
- **Anti-air:** d2 timed 10 frames before the opponent lands hit 81 of 90 times (52 of 55 against Very Hard
  Grandmaster Sub-Zero) and raised damage dealt from 18% to 81-83% of a bar a minute.
- **Throw escape** keyed on the thrower's move hash; an **interrupt and press guard** netted +0.10 bars a minute
  against Very Hard Sub-Zero (about 3.5 standard errors) at no measurable cost.
- **X-ray:** Practice's meter was on REFILL, so the bot fired 4.5 X-rays a game minute until it was set to NORMAL.
  Of 6,804 X-rays, 26% landed and 55% were blocked, so the X-ray was limited to three bars and an opponent within
  150 units, at 26% life or less and not blocking.
- **Hell Fire** (4 December): against a hovering Ermac, 39 of 219 Hell Fires hit in 15 minutes. Hell Fire was then
  allowed only while the opponent was in a hit reaction.
- **Held presses** (4 December): attacks pressed on the frame block was let go were mostly dropped, 244 of 403
  presses made during the bot's own dash never started an attack, and a motion such as d,b,X counts only if X comes
  within 17 frames of down. Presses were held back to fit these windows.

The nets trained alongside. Very Hard was too strong to learn from at first (0.37 bars a minute dealt, against
0.76-0.88 against Hard), so training moved to Hard. After 36 game hours, h2hard netted +0.34 bars a minute against
Hard Hellfire Scorpion and +0.24 against Hard Grandmaster Sub-Zero with exploration off; on 2 December the net had
been at -0.7 to -1.0. h3mix (Hard and Very Hard) grew the move list from 72 to 78 macros and the input from 179 to
185 numbers: +0.49 and +0.21 against Hard, -0.94 and -0.79 against Very Hard. h4mix won 516-285 and 414-273 in
rounds against those two at Hard, and lost 209-621 and 245-419 at Very Hard. Against Very Hard about 34-36% of the
damage the bot took landed in its own start-up and about 24% in its recovery, and it blocked about 1% of the time.
h5 finished with 3,263,000 updates on 2,000,000 decisions.

## 6. Playing online (from 3 December 2026)

Online, adain starts the match and then hands the controller over to the bot, which plays and records the fight. The first online runs date from 3 December, and 26 were recorded on 4 December. Online play needed its own
fixes: every reflex timed for a 3-frame input delay, a gate against attacks that would be stuffed (throws
included), no reach slack, combo links released early, a stats row for every fight, a clean exit instead of random
moves when no net loads, and the right side picked every time (132 of 132 checks).
From 12 December, people's presses were logged on every frame and each run stored a keyed hash of who played, with
no names. The online opponents agreed that their fights could train the bot.

The online A/B system arrived on 7 December. A verdict needed about 40 runs an arm over about 3 days, a
randomization test at p < 0.05 and an interval clear of zero; an A/A check (two identical arms) made false calls
2-6% of the time. From 9-10 December the arm was drawn per match; before, a rematch kept the same net, so an hour
of rematches counted as one draw. Every change then took the same path: built from online recordings, checked
against old online fights, tested on paired copies against the CPU at level 19, then a hidden online A/B with every
lost round analyzed. Learners were judged by their trend over hours to a day, not by a short window.

## 7. The input audit (5 December 2026)

On 5 December training stopped until every input problem was measured, fixed and checked in the game. A press audit
matched every press to the move the game started for it, and a lab on a copy in lockstep made every pattern
frame-exact. "Late" below means the game kept the press and started the move once the previous one allowed, which is
normal for the later buttons of a string.

| Audit | On time | Late | Never came out | First press of a pick came out |
|---|---|---|---|---|
| Before any fix | 24.7% | 22.0% | 49.8% | 31.0% |
| After the first fixes | 47.1% | 38.7% | 7.7% | 95.2% |
| Final (22 opponents, 9,721 presses) | 51.4% | 41.6% | 6.1% | 98.3% |

The causes included presses made while the bot could not act, EX moves pressed without meter, held directions
eating the next motion, cancels outside their windows, dash and run timing, presses on the frame block is let go,
late jumps and the Flame Aura. After the fixes no decision was made while the bot was hit, knocked down or getting
up; a wake-up guard cut get-ups where the bot was hit first from 29.8% to 5.4%. Three more causes followed:

- **Cause X:** a cancel-window table cut every aura combo route before its teleport (1 of 112 got through). After
  the fix the teleport came out 14 of 14 times.
- **Cause Y:** some macros stop at once unless the opponent is in a hit reaction, yet the bot kept picking them. A
  dead-pick mask removed them there, and the oki Hell Fire fell to 0.2% of picks.
- **Cause Z:** plain Hell Fire did zero damage 787 times out of 787 on a lying opponent, while EX Hell Fire hit 95%.

Moves then landed far more often: b+3,2,f+2 from 17% to 55%, throws from 4% to 57%, the 1,2,3 route from 48% to
63%, and cancels came out 96-99.6% of the time. The learner won 60.2% of its training rounds (34.9% the night
before) and 90.5% of evaluation rounds against Very Hard opponents (45.0%).

## 8. The main net h6m (5-11 December 2026)

The learner restarted on clean data only (h6), but with little data its top move matched h5's only 10% of the
time, so the copies kept playing h5 with the fixes. The Double DQN target had taken its best next move over all 78
macros, and in 59% of recorded states that move was one the bot could not pick (most often the X-ray). Masked
targets limit it to allowed moves (the rebuilt masks allowed 59,712 of 59,713 recorded picks); h6 with them became
h6m, the main net.

On 6 December combos began to be judged by the can-block flag instead of by summing damage over decisions. A route
counted at 57% was a 31.7% true combo followed by a blockable 1,2,3. Lab true combos: jump-in 43.08%, aura routes
36.34% midscreen and 34.07% in the corner, the 1,2,3 route 25.05%. Other work in this period:

- **Clones out:** five clones of people's play were punching bags (803 of 803 virtual rounds won). Without them in
  training, the Very Hard damage share rose from 0.50 to 0.56-0.58 within hours.
- **Free moves answered:** the opponent was hit out of Jason's Pursuit 74 of 75 times (before, 586 of 723). Goro's
  far Jump Stomp had hit 179 of 194 times; afterwards 47 of 47 escapes dodged it.
- **Online losses:** in 64 online runs, 48% of the damage taken came during the bot's own start-up, and 56% of that
  from attacks not yet visible inside the online lag of about 5 frames. In-fight adaptation followed (a move that
  got the bot hit first in 2 of its last 3 uses within 60 s is left out of the next picks), with a predictive
  punish, a j2 into f+4 string (a 38.8% true combo), reach caps and a throw gate.
- **Knockdowns:** on one night 177 of 378 attacks on a downed opponent whiffed and 45 were punished. An oki gate and
  predicted get-up timing followed.
- **Teleports** (9 December): picked online while the opponent could block (232 times), they netted -10.6 life
  bars in total; while the opponent could not (147 times), +3.6. The teleport was held back in the first case.
- **Meter** (10 December): the EX Flame Aura added 3.1-3.3 points of damage to the aura combos in the lab. Two bars
  stay in reserve for a breaker; all meter may go when the opponent is at 40% life or less, or in a round that wins
  the match (checked on 186 online runs).
- **CPU levels** (10 December): Practice's Very Easy to Very Hard are levels 2, 4, 7, 10 and 15, and Very Hard
  spikes to a temporary 19. From then on the copies held the CPU at 19.

## 9. Ground zero (11-12 December 2026)

By 11 December the bot was strong against the CPU and readable by people:

- Online it won 72% and 77% of rounds in two sessions on 10 December, and 45% after midnight on 11 December.
- The same bot won 75.1% of rounds against the CPU at level 15 and 44.4% at level 19.
- Stand-ins were too easy: the bot won 95-99% of rounds against them and about 45-55% against the people they
  imitated. People made 51% of its attacks touch nothing (stand-ins 37-40%) and met 62-70% of its get-ups (38-52%).
- People learned it within a match: it won 66% of first rounds, 56% of second rounds and 49% of third rounds. The
  same spot always got the same answer, and the net kept no memory of the fight.

On the night of 11-12 December the bot went 15-23 in matches. One Raiden (Displacer) player won all 8 matches
against it, with 62-92% of the damage landing in the bot's start-up. The brain was rebuilt from scratch, and the
body (reading the game, the controller, the recording, the cluster jobs) stayed. Measurements of that night set the targets:
the bot's attacks into a free opponent were stuffed 26-28% of the time (people's 3-4%); 83% of the damage it took
came while it was committed to a move; and its first attack came exactly 6 frames after it was free half the time,
while people attacked within 5 frames 31% of the time and the bot 1%.

## 10. Brain v2: memory and probability picks (12-14 December 2026)

Brain v2 is a variant of R2D3. Inputs (244), moves (78), rules, reward and discount stayed as
in h6m, so a test against h6m measured the brain alone.

| | h6m | v2 and v2r |
|---|---|---|
| Network | 2 layers of 256; 0.3M weights | 2 input layers of 512, a GRU of 512, a 512 join; two nets, 5.1M weights |
| Memory | none | the GRU, trained on 60-decision stretches (20 to warm up, 40 to learn from) |
| Picks | always the top move | drawn from the values by softmax at temperature 0.02 |
| Data | the newest 2M decisions | all 4.21M decisions since the input fixes |
| Time per decision | under 1 ms | 3.9 ms |

At temperature 0.02 the best move is picked 75-81% of the time, with about 2 moves in play, for a cost of 0.006 in
expected value a decision. Each batch drew 10% from online fights (1.9% of the data) and 5% from the
demonstrations. v2 first fit h6m's values (20,000 updates); then that pull toward the teacher faded over 100,000.

- **Drift:** in the first paired test at level 19 the early v2 won 91.4% of rounds against h6m's 87.9%. Once the
  pull reached zero its picks drifted to rare moves that get punished (the spear from 0.23 to 0.57 a game minute),
  and it fell to 77.5% against 99.1%. A permanent pull of 0.2 brought it level (92.5% against 92.2%).
- **Memorization:** on fights it had trained on, its memory predicted what followed at a correlation of 0.853; on
  new fights 0.334, below h6m's 0.481 and close to an empty memory's 0.285. Each decision had been replayed about
  1,024 times.
- **v2r** was retrained with less replay, dropout 0.3 on the memory and the 0.2 floor from the start. On fights
  recorded after both nets were frozen, another fight's memory changed its pick 52-62% of the time, against v2's
  75-78%. Its memory still did not beat an empty one on new fights (0.451 against 0.479).
- **v2r against h6m** at level 19: +3.2 points of rounds [+1.6, +4.7], both near 95%. The 13 practice opponents had
  little left to teach, so the copies moved to all 33 characters in all 100 variations. There v2r won 88.6% of
  rounds against h6m's 84.2% (+4.4 [+2.8, +6.1]), ahead against 47 opponents and behind against 22. The lowest rates
  were against Kung Jin (Bojutsu) 15%, Shinnok (Necromancer) 28% and Jax (Pumped Up) 35%.
- v2r went online on 12 December. On 14 December it turned out to be starved by its replay cap (about 3% of its
  GPU in use) and was restarted with a higher cap.

## 11. Game copies on the cluster (14-15 December 2026)

Game data had become the limit, and a fourth copy on the PC slowed every copy (the total fell from 31.7 to 22.2
decisions a second). Copies therefore ran on the cluster as well.

The first bot game there made 7.4 decisions a second at 7.78 times real time with no missed inputs, and an input check
at level 19 matched the PC (presses on time 55.4% against 54.7%). 5 copies gave 22.1 decisions a second, 7 gave 28.0
and 9 gave 28.6. Seven copies (30.0) plus the PC's three (25.2) made about 55, double the PC alone.

## 12. Sparring partners and exploiters (12-17 December 2026)

Neither the CPU nor the stand-ins adapted to the bot, so a second bot process drove player 2 on a copy, in step
with the main bot within 20 ms. The second pad needed rolled motion inputs (in the first lab the
partner could do no special moves at all); with them, the bot took 60% of rounds in the mirror match.

- **x1, the Hellfire Scorpion exploiter,** started from h6m and trained only on partner fights. Over 12 December
  h6m's share of rounds against it fell from 55.9% to 43%, and it caught up with v2r's head start in about 3 hours.
  Its frame trap was 1,2,3 then b4 (88% of the time).
- **b1, the Bo' Rai Cho (Dragon Breath) exploiter** (15 December), was remapped from x1's net and pretrained on
  about 8,000 decisions from 8 online runs of people (its first choice matched theirs 72.6% of the time). Its corner
  gas loop is a true combo of about 41%. It took 82.1% of rounds from h6m and 18.8% from v2r, mostly with f+1 into
  the gas; h6m's hole was its takedown, punished 73-74% of the time.
- **b1 stopped** (17 December): it blocked 85% of the bot's far spears and almost never answered them, which taught
  the main net that far spears cost nothing. Its fights, about 10-15% of v2r's decisions, were then skipped.
- **b2** is b1 with an approach rule. Time spent close / mid / far / full screen: b2 46/40/10/4%, b1 28/28/12/32%,
  people 52/34/11/3%. Over 17 December the life the bot lost to it per game minute fell from 0.34-0.44 to 0.06.
- **People-like partners** (17 December), for characters the bot met often online and lost to often: Reptile
  (Nimble; 81 game minutes online, the bot winning 45% of rounds), built from 19 runs of people (26,179 decisions,
  first choice matching 64.2%); and Tremor (Crystalline; 48 minutes at 38%), from 9,622 decisions (80.3%, where
  always blocking would score about 66%). Both passed the input check and rotated every 2 hours on a cluster copy.

## 13. One net, and guards against every move (15-16 December 2026)

A hidden online A/B of h6m against v2r ran over two days: h6m 35-4 in matches (82.8% of rounds), v2r 32-8 (76.7%),
damage share 65.4% against 65.2%, no verdict. On 16 December v2r became the only main net: h6m's learner stopped
and its last weights were frozen, every copy played v2r, and v2r's learner also read the A/B copies' fights.

Predicted get-up timing for oki had run online on a coin per knockdown. Timed oki netted +4.76% of a life bar in the
150 frames after a get-up and untimed oki -4.31% (difference +9.06 ±4.71), and early whiffs fell from 13.3 to 3.2
per 100. From then on it ran on every online knockdown.

A scripted opponent, the tormentor, played every string, special (air versions included) and jump-in in a
fighter's move list at random gaps, weighted toward overheads and lows, across the whole roster. From what it and
the online runs showed, a bundle of guards was built on tables of recorded hits: 677 late overheads on 33 fighters
(moves that hit a crouch-guarding bot in 22,165 runs); hits from an object a move leaves behind (Stunt Double
Johnny Cage's shadow elbow, Tremor's Rock Shower), which carry no height label when they land; a rush guard for 13
moves that cover ground (pressing an attack into Scorpion's Teleport got the bot hit 93% of 1,084 times, while
holding block blocked it 81% of the time); and string, armor and wait guards and a Sumo Stomp answer.

In 21 tormentor runs with the new overhead table, every one of 339 overheads, 467 lows, 1,448 mids and 424 highs
was blocked. On paired copies over 76 opponents the bundle netted +0.086 (±0.035) bars a game minute more than the
live rules, better against 48, and it went online. So did a fix for hits that land after the bot's blockstun ends
while the opponent is still in the move: those hits fell from 172 (7.1% of such moments) to 6 (0.2%), level on net
damage.

## 14. The bolt-on parts (16-18 December 2026)

Ten parts were planned for v2r, each judged by trend against a saved copy of v2r, one at a time:

| Part | What | Result |
|---|---|---|
| 1 | Free test of the memory | Restarting the memory never beat carrying it; an empty memory was slightly worse. The planned memory fixes were skipped. |
| 2 | The pull aimed at a saved v2r instead of the old h6m teacher | +1.171 against +1.070 bars a game minute net, better against 66 of 100 opponents. On. |
| 3 | A training-only head that predicts the next state | No measurable gain (+0.028 ±0.020, then +0.001 ±0.015). Kept. |
| 4 | Habit inputs | Section 16. Kept. |
| 5 | Play speed | One BLAS thread per copy: three bots at once took 1.4-1.7 ms a decision instead of 162 ms. A fused play net was built and left off. |
| 6-8 | Values as histograms, residual blocks, a learned matchup vector | Built and unit-tested, left off. The 51-bin values cost 2.73 ms a decision against 1.34 ms. |
| 9-10 | Scheduled resets, better returns | Not built. |

## 15. Rules added in the last days (13-18 December 2026)

- **d2:** banned online outside combo routes on 12 December, back as an anti-air only on 13 December. On the ground
  it hit 30% of the time and was stuffed 41%; as an anti-air it hit 81%. At the end it replaced the Flame Aura
  anti-air within 300 units (the aura had touched nothing in 86 of 274 forward jumps), and the net's own d2 against
  a jump was kept to forward jumps (+7.4% of life each, against -3.1% for straight jumps and -5.2% for back jumps).
- **Zoning** (17 December): a scripted zoner, a Full Auto Jacqui Briggs who fires her gun from range, tested far
  play. A gun guard cut the life the bot lost from 0.316 to 0.171 bars a game minute (damage share 87.4% to 93.3%);
  a teleport timed to the end of her gun cut it from 0.211 to 0.019 (91.7% to 99.2%), and from 0.181 to 0.107
  against a harder version that sometimes waits. Online that teleport stops for the match once it is blocked twice
  and as often as it hit. A table of far moves to answer with a teleport netted +0.114 (±0.063) bars a minute.
- **FBCs** (15-17 December): online the bot had made 0.09 FBCs a game minute, the Hellfire Scorpion players it
  fought 1.17, mostly on block (76%) and after 24 of 28 blocked 1,2,3 strings. Added: an FBC after a blocked 1,2,3
  (on the cluster copies, damage taken fell in all four windows checked and dealt rose in three), an FBC extender in
  the b+3 combo, a hit-confirmed combo from the low b+3, and an FBC after a blocked b+3. Online the finisher comes at
  once: attacks within 14 frames of the run's end netted +3.74% of a bar over 2 s, a guard first -1.52%.
- **FBC read:** a finisher that throws when the opponent holds block (online, that throw had landed 8 of 8). On
  copies it netted -0.044 (±0.028), but the CPU escaped 119 of 135 of its throws, so it was judged online instead.
- **Get-ups** (17 December): a wake-up EX takedown on a coin per get-up, keeping the meter reserve. In a first read
  23 takedowns came in 527 get-ups, 20 hit, net -0.005 [-0.021, +0.011]; a larger read had 26 of 30 hit.
- **Jason** (17 December): one Jason player won all four of the bot's lost matches that evening. The Bear Hug
  grabbed the bot in blockstun 38 of 38 times. A Bear Hug landed 1 of 15 times on a bot in the air and 365 of 377
  times on the ground; a grab jump and get-up armor against Jason's loop were built.
- **Neutral start:** the bot started 48% of exchanges and people 47%, but 39% against 55% on 17 December. At mid
  range the bot's openers netted +2.0% and people's -2.5%. Online the bot then started something after 12 quiet
  frames, at every range.
- **Last fixes** (17-18 December): X-rays only in the one route that does 50% or more (50.31% in the lab), with the
  plain X-ray pick removed; no Flame Aura tail thrown into empty air (27 of 630 combo auras missed, and 16 of those
  were followed by nothing that touched); and a raw 4 (the 4 of 2,1,4 hitting after a blocked 2,1) now ends in a
  spear route (30.5% in the lab against 6.2%), since no teleport had followed a raw 4 in 12,561 runs.
- **EX Hell Fire** was measured and left as it was: 1.2 a game minute online, 89% hit on a lying opponent. The net's
  own EX Hell Fire stays outside the 2-bar reserve.

## 16. The habit inputs (17-18 December 2026)

Bolt-on part 4 gave the net 35 new inputs, 279 in all: running counts, for this round and this match, of what the
opponent does. They cover jump-ins on the bot's get-ups, what the opponent does after blocking (press, throw, jump
or wait), throws, hit heights, string length and whiff punishes. The new weights started at zero, so the net began
exactly as before. The habit net trained from 17 December; at the wrap-up it was level with its starting point
across 99 opponents and was kept. The online net check accepts 185, 244 or 279 inputs.

## 17. Results over time

Against Practice's Very Hard CPU the bot won 4.8% of virtual rounds on 3 December, 36.8% on 4 December, 50.0% on
5 December, 67.5% on 6 December, 85.2% on 7 December and 87-94% after that. Against the CPU held at level 19 it won
44.4% on the morning of 11 December and 75-89% later that day; on the PC copies 90.3% on 12 December and 92.4% on
15 December (mostly the original practice opponents); on the whole roster on the cluster copies 70.6%, 72.1% and
72.6% on 15, 16 and 17 December. Online, rounds won by day:

| 5 Dec | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 63% | 66% | 50% | 74% | 64% | 80% | 47% | 58% | 57% | 28% | 83% | 72% |

The online numbers did not follow the CPU's. By 17 December the level-19 CPU was mostly a floor: what people beat
the bot with, such as zoning and range play, the CPU does not show. Online records, matches won-lost:

| Date | Record | Notes |
|---|---|---|
| 6 Dec | 18-9 | h6m. |
| 7-8 Dec | h6o 14-10, h6m 8-7, h6m with near-tie mixup 8-8 (games) | The mixup picks at random among moves rated within 0.05 of the best. One Shinnok player took 10 of 12; everyone else 27-9. |
| 8-9 Dec | 27-4 (rounds 59-15) | |
| 9 Dec | h6m 16-13, h6o 12-10 | No verdict; h6o dropped. |
| 10 Dec | with predictive punish and punish routes 10-1, without 9-2 | No verdict (11 of the 40 matches needed). |
| 11-12 Dec | 15-23 (rounds 43-51) | One Raiden (Displacer) player won all 8. |
| 13 Dec | 22-14 | A top Reptile player 8-10: the bot won 7 of the first 9 and lost 8 of the last 9. Kitana 0-4, from EX glaive returns; everyone else 14-0. |
| 14 Dec | 3-10 | One player. |
| 15-16 Dec | h6m 35-4, v2r 32-8 | Two-day hidden A/B, no verdict. |
| 17 Dec, midday | 9-0 (rounds 18-4) | |
| 17 Dec, evening | 7-4 | All four losses to one Jason player. |

## 18. What did not work

- **Stand-in training (h7p):** 15.9 points of rounds behind h6m at level 19 [-20.3, -12.4]; stopped.
- **Training on hidden frames** that imitate rollback (h6a): no change; stopped.
- **Stun pick** (choosing during blockstun so attacks show on the first free frame): +0.59 points at level 19
  [-0.58, +1.73] and -2.85 against the exploiter, which learned to block right after its own string; off.
- **Get-up pick** (choosing with 4 frames of the get-up left): rounds -0.7 [-2.2, +0.8]; off.
- **Far jump-in gate:** jump-ins from 165 units or more had netted -2.13 each, but the rule (no forward jump from
  180) changed 4 picks in 3,723 online decisions.
- **FBC pressure push** (online A/B): +0.20% a game minute [-0.38, +0.79], not shown.
- **Run-in after a blocked spear:** 37 tryouts lost 0.14 bars a pick for 0.01 dealt.
- **Poke rule:** +1.7 points of round share on the copies on 9 December [+0.2, +3.3], but against the Bo' Rai Cho
  exploiter the net fell from +0.165 to -0.013 bars a minute; left out.
- **Save states:** a 119-frame restore from the game's GGPO rollback code worked, but it crashed the game twice.

## 19. Final state (18 December 2026)

At the wrap-up all 140 test scripts ran. The failures were stale expectations; after fixes all passed (the learner
tests need torch and ran on the cluster). The game copies stopped, every PC run since 12 December (12,691 runs,
87,755 files) was confirmed on the cluster, and each learner took in its last data and published once more. Every net was then frozen:

| Net | Training at the freeze |
|---|---|
| v2r, the main net (habit version, 279 inputs) | 3,265,591 updates; 11,978,492 decisions in replay; 18,002,011 taken in |
| x1, Hellfire Scorpion exploiter | 2,735,036 updates on 2,000,000 decisions |
| Bo' Rai Cho (Dragon Breath) partner | 7,027,144 updates on 1,908,809 decisions |
| Reptile (Nimble) partner | 545,144 updates on 154,719 decisions |
| Tremor (Crystalline) partner | 589,340 updates on 149,431 decisions |
| h6m, the old main net | frozen on 16 December |

v2r is the main net online. A last check against a Very Hard Sub-Zero dealt 1.58 and took 0.14 bars a game minute. Two
online coin flips stayed in place: the throw-escape timing (held frame 2 or 3) and the FBC read (4 finishers on a
blocker with it, 3 without, no verdict). Nothing trains any more.

The goal, to beat adain or Gus, was reached. By the wrap-up on 18 December 2026 the bot beat both.

## 20. One fix after the freeze (20 December 2026)

In an online set on 20 December, against an Ethereal Mileena, the bot jumped around at range and missed punishes on
her blocked roll. The recordings showed two faults.

The first was a mistake in the final setup. The value gate estimates
what each kind of pick is worth against people, and replaces a pick when another kind is worth clearly more. Its
model reads the 244 inputs from before the habit inputs, and the final net reads 279. When the sizes did not match,
the code skipped the gate without a warning. The gate was switched on in all 63 recorded online matches from 18 to
20 December and looked at no pick in any of them; on 17 December alone it had looked at 6,970 and changed 941. Jumps
from neutral went from 0.24 a minute online (12 to 17 December) to 0.73 (18 to 20 December). The gate now works with
the final net and prints a warning when it cannot run.

The second was older. Punish timing was wrong or missing for many blocked moves. The block tables were rebuilt from
968,145 recorded blocked hits, and a new table holds which punishes
reach which blocked move at what distance. On the recordings of the online matches
from 18 to 20 December, which the tables were not built from, the share of real openings the bot would punish in
time went from 50% to 74%.

A third change leaves only the long-range forward jump of the jumps from neutral.

The old and the new bot then played 103 fights on game copies against 20 recorded opponents, played back on the
second pad:

| | 18 December | 20 December |
|---|---|---|
| Openings in reach punished (fights with the final code) | 49 of 80 (61%) | 110 of 118 (93%) |
| Jumps from neutral, per game minute | 0.91 | 0.03 |

In net life bars a game minute the new bot was ahead by 0.22 ±0.05, and better against 16 of the 20. That counts
fights with and without the set memory described below. The 28 fights without it, the setup that went live, gave
+0.16 ±0.07.

Over 151 fights with the parts switched on and off, the punish tables were worth +0.23 ±0.07 bars a game minute. The
gate and the jump rule together were worth -0.03 ±0.09: they stopped the jumping and did not change the score. Two
more parts were built and left off because they showed no gain: a memory of one person's answers across a set (-0.01 ±0.07) and a refit of the gate's model on newer matches (-0.04 ±0.09).

The net is still the one frozen on 18 December. When this was written, the bot had not yet played a person
online with the fix.
