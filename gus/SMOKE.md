# The Smoke rules bot, 4 to 9 December 2026

My first bot played Triborg in his Smoke variation (LK-7T2). It was a hand-written fight loop with combo routes timed in Practice, a guard module, and a table of scores per opponent that picked between options and learned which ones paid off. There was no neural network in it. It got good at hurting the CPU and bad at fighting people, and the reasons it went wrong are why the next try was a learned policy.

adain had already started his Hellfire Scorpion bot (Double DQN over macros) on 2 December. I used his memory reader, his virtual pad, and his route syntax, and built my own decision code on top.

## How it worked

The bot read the fight from game memory every frame through adain's reader: positions, life, meter, stamina, what each fighter was doing, the current move, and whether the incoming attack had to be blocked high or low. It pressed buttons on a virtual Xbox pad.

Each time it was free to act, it went down a priority list:

1. Guard: crouch-block by default, stand up for a live overhead, tech throws by move, backdash out of command grabs.
2. Continue a combo that is already running, or follow up when our Trident (spear), Smoke Cloud, or EX teleport lands.
3. Punish a blocked move, using the opponent's block advantage.
4. Otherwise pick a neutral option: walk in, wait, dash, a poke, a combo starter, an approach special.

The punish and neutral choices came from a score table, one per opponent. Each committed choice was scored as damage dealt minus damage taken (in % of a life bar) by the time the fight returned to neutral, with a moving average over about 30 tries. Picks were a softmax over those scores with a bonus for options tried less often, and a little uniform randomness that shrank over time. Version 3 added vortex openers, plus-on-block strings, Trident starters, an EX route swap at 3 bars, and restand loops.

On 7 December, Smoke's routes were also put on top of adain's learner code (Double DQN) for one day. That version is covered at the end.

## What worked

The lab side was solid, and it is the part I would reuse.

- **Frame data.** 18 of 20 block advantages matched the public frame table exactly. Hits landed on the listed startup frame 24 of 24 times. Blocking on the hit frame worked 5 of 5; one frame late was 0 of 5. Switching block height during blockstun worked 14 of 14.
- **Hit-confirm windows.** Every string we measured left at least 18 frames to confirm before the cancel, for example b3,u4 into d,b,4 (0 to 46 frames) and f2,1 into the Trident (0 to 33).
- **Combos.** The best one-bar combo did 40.5% (the game's own counter showed 41%, 4 of 4 tries). The Trident finish landed 30 of 30 from close, mid, and far range (mid-screen). Of 56 timed links between combo pieces, 52 worked on every try.
- **Guard.** Slow attacks (19 frames or more) were blocked 92% of the time, and mid-speed attacks 60 to 77%. What hit it were fast attacks of 8 frames or less.
- **Against the CPU.** Against the Very Hard Smoke mirror it won 552 of 787 knockouts (70%) over 18 runs, and 40 of 45 (89%) after we cooled the exploration down.

![Smoke bot vs the Very Hard Smoke CPU over one day](figures/smoke_vs_veryhard_mirror.png)

- **Across the cast.** A sweep against the Very Hard CPU, about 5 minutes per variation, came out at 53% of the damage overall, from 74% against Quan Chi down to 31% against Sonya. The tables did learn something per character: the second variation of a character averaged 7.5 points better than the first (9 of 11 characters went up, though variations differ and the first one pays for the exploring), and split halves of the scores agreed at r 0.64 over 12 characters.

![Smoke rules bot vs the Very Hard CPU by character](figures/smoke_sweep_by_character.png)

## What failed

### It learned the CPU, not the game

Look at the day chart above again: the bot did not improve over the day. It found what works on the CPU early and then held there. The sweep shows what that was.

![What the score tables settled on](figures/smoke_what_it_picked.png)

Walking in and waiting were 46% of all choices. One string, 1,1,1 into the Trident juggle, was another 21% of all picks and most of the big hits. Against the CPU it scored +7.3% of a life bar per try up close, and every other neutral option was under +1. Pressure after a blocked string was picked 17 times in 8,401 choices, because 1,1,1 is -5 on block and an opener was scored by itself, so plus-on-block starters never got credit for what came after them. When we checked where the bot got hit during 1,1,1, 571 of 638 combos landed in the middle of the string, mostly from crouching jabs that duck the first hit (which is high).

Five minutes per variation was also too short to separate the top options. It was enough to learn the big mistakes (a dash in cost 17% of a bar per try after 4 tries), but wait, walk in, and 1,1,1 all sat within one point of each other.

### Online it blocked and never attacked

On 5 December I put it online, against adain and then in a "beat the bot" lobby where people knew it was a bot. Against adain's Scorpion bot it took 37 of 55 knockouts in 42 minutes, because his bot walked in the way the CPU does. Against people it was "def not ready".

The trace showed why. Its neutral menu depended on distance, with the scores it had learned from the CPU:

| Distance | What it allowed | CPU scores |
|---|---|---|
| under 150 | everything; 1,1,1 was the clear best | +7.3 for 1,1,1, under +1 for the rest |
| 150 to 200 | wait, walk in, two long strings | -3 to -4 |
| over 200 | wait, walk in, Trident | -6 to -11 |

The CPU always walked into range. People poke from 100 to 175 and sit outside 150, so the bot crouch-blocked, and what it did throw got hurt. In one Reptile match, about 60 of the 118 damage it took came from its own 1,1,1, thrown at 130 to 150 and interrupted three times. The fix would have been approach tools and a safe poke for the 150 to 200 range, which it did not have.

### Smoke on Double DQN (7 December)

For one day the Smoke routes ran as macros on adain's learner code, which runs Double DQN: 168 inputs, 61 macros, reward of damage dealt minus taken plus a bonus once a combo passed 40%, against the CPU Hellfire Scorpion. In 49 minutes of evaluation with no exploration it dealt 1.17 life bars a minute and took 0.80, net positive in 39 of 47 windows. With exploration on it was net positive in only 6 of 48, and the curve was flat across the run.

It was never measured against bot v3 on the same opponent and CPU level, and it never counted round or match wins, so it is not a verdict either way. One macro was 18% of its picks and 52% of its damage, the same one-string pattern again.

### Process mistakes

These cost the most time, and every one is easy to repeat:

- **A dummy that never blocks makes fake combos.** A 26% combo and a separate 19% one looked like one 45% combo because the dummy did not block between them.
- **A blocked hit looks like a hit for 1 or 2 frames.** The game shows a hit reaction before blockstun. Counting that as a hit made the first defense scans say 60 to 86% of attacks landed. Tracing one exchange by hand caught it; we now require 3 frames of hit reaction.
- **Attacks on the block-release frame never came out.** Most neutral strings failed silently until we found it.
- **The first big sweep scored 0 damage for 337 episodes.** Jumping into Practice from the title screen's attract mode leaves both life bars pinned. Always check that damage is real before a long run.
- **Never press menu buttons blind.** A timed START, DOWN, DOWN, A reset landed on the main menu, opened the Steam store, and then the Krypt, while I was playing in the same game. After that, every menu press had to follow a check of the exact screen.
- **The sweep never finished** (41 of 96 steps), and the "won N of M rounds" test against Very Hard was never run.

## Why I moved on

On 9 December, after the Smoke bot lost online while adain's bot kept winning, I decided the rules and score tables had been the wrong call. The scores are only as good as the opponent they were learned against, and hand-written priorities cannot find what they were not written to look for. The new rule was to pick the character and the learning method first and build nothing before that. On 10 December the target became beating people online, and I picked Tremor. That attempt is in [TREMOR_PPO_GRU.md](TREMOR_PPO_GRU.md).
