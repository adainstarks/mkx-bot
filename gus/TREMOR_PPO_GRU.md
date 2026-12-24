# Tremor (Crystalline) with PPO and a GRU, 10 to 13 December 2026

This was my second try at a bot, after the Smoke rules bot ([SMOKE.md](SMOKE.md)). It was a learned policy this time: recurrent PPO with a GRU for memory, playing Crystalline Tremor. On the CPU it looked like it was getting somewhere, reaching 58% of the damage against the level 19 CPU across the whole roster. Online against people it went 2-28. The cause turned out to be simple and a little embarrassing: the network had stopped looking at the fight. It played the same short list of moves in every situation, and the score against the CPU went up anyway because the CPU could not stop that list.

The main lesson from this page is to check that a policy reacts to what it sees before trusting any score it gets. The check we use now is at the bottom.

## Why PPO and a GRU

After the Smoke bot, I made a rule for myself: pick the character and the learning method first, then build. The target was to beat people online, in a lobby where everyone was told it was a bot.

I picked Tremor because he has a lot to work with. Crystalline was the variation because his Krystal is an object the bot can see in its inputs, and it adds 33 moves to Tremor's list (Metallic adds 21).

For the method, I went with a second opinion's recommendation of recurrent PPO with a self-play league instead of running a PPO vs DQN pilot first. The reasons written into the model file at the time were that the GRU would be "the memory of the match", that a policy that samples its moves keeps 50/50 guesses mixed, and that the whole network stays under a million weights. adain's Double DQN bot was supposed to come in later as a baseline. In hindsight, skipping that pilot cost us about three days.

## Setup

| Part | What it was |
|---|---|
| Inputs | 625 numbers per decision in the last runs (316 in the first long run). adain's state features (life, meter, positions, what each fighter is doing, one slot per move), plus ours: the 4 nearest hitbox objects, the opponent's last 8 action kinds, 6 habit counters, a memory of how each move turned out, and situation flags (neutral, combo ender, knocked down, stun timers). |
| Moves | 152 macros in the last runs (112 in the first): specials, EX and branches, combo routes, pressure strings, anti-airs, walk, dash, jump, block, wait. Moves that could not be done right then were masked out. |
| Network | Linear(625 to 256) and ReLU, then a GRU with 256 units, then a policy head (152) and a value head (1). The encoder and the GRU were shared by both heads. About 594,000 weights. |
| PPO | Learning rate 2.5e-4 (1.5e-4 in run B3), gamma 0.997, GAE lambda 0.95, clip 0.2, 4 epochs, gradient clip 0.5, entropy 0.01 decaying to 0.003, target KL 0.02. Data came in chunks of 64 decisions, 32 chunks (2,048 decisions) per update in B3. |
| Reward | Damage dealt minus damage taken, times 10, minus small costs for whiffs, repeats, and one opener filling the window. B4 added real rounds (plus or minus 0.25 a round, 0.5 a match). |
| Opponents | At first a league: self-play 35%, scripted 25%, an exploiter 15%, CPU 15%, trap characters 10%. From 11 December, the whole roster (33 characters) on CPU level 19, which is above the menu's Very Hard (level 15). |
| Game | One sped-up game copy at 8 to 12 times real speed (about 460 to 530 fight frames a second). A second copy only added 10% because the CPU was already full. |
| Amount | Run B3: about 400,000 decisions, 203 updates, 27.4 million game frames. |

## What happened

| When | Run | What happened |
|---|---|---|
| 10 Dec, early morning | tests | The stack passed offline checks: a memory toy went from 0.25 to 0.989, a fake fighter learned, 0 masked moves were picked out of 31,873. |
| 10 Dec | A1 | Fresh game copies start with a no-damage flag on, so every reward was 0 until a guard switched it off. Stopped at version 4 (680,000 frames). |
| 10 Dec | A2 | The learner was too gentle (KL about 0.0001 to 0.002, entropy flat). After tuning it beat the scripted bots and the exploiter, but stayed negative against the CPU. |
| 10 Dec, 23:15 | A2 | Against everything except the CPU, 86.6% of its picks were one combo starter, C_f121. |
| 10 Dec, 23:25 | A2 | Held-out test against Very Hard: version 12 won 0 of 30 matches, version 69 won 7 of 29. |
| 11 Dec, morning | A2 | In self-play it spammed Rolling Stone, 99.7% of picks at version 129. Self-play was dropped and training moved to the whole roster at level 19. |
| 11 Dec, 13:35 | B3 | A gradient probe showed the value gradient at 18 against 0.12 for the policy. We split the clipping and moved on. This was the warning, two days early. |
| 11 to 12 Dec | B3 | Damage share against the level 19 CPU climbed from 20% to 58% (version 168), then held. By 12 Dec, 57% of all decisions were some f1,2,1 action and 70% opened with f1,2. Fines on repeated openers did not stop it. Paused at version 203. |
| 13 Dec, morning | v203 | I played it with my Hellfire Scorpion. It won the first set 4-3 in rounds, then I won the second 4-1. "He just spams f121 over and over." |
| 13 Dec, 08:49 to 10:19 | v203 | Beat the Bot lobby (below). Final record 2-28. |
| 13 Dec, 10:42 | v203 | Found the cause: the network was blind. |
| 13 Dec, 10:56 to 12:10 | B4 | A fixed network started reacting (0.009 to 0.109 on the check below) over 23 versions, then we stopped PPO for Double DQN. |

The online games were in a lobby room where I announced the bot in chat and on Discord as a bot in training. It only accepted challenges and never searched for matches. 25 of the 30 matches are in our logs (2 won, 23 lost); a couple of early sessions did not save a fights file, and 2 of the losses were the bot standing still from a bug.

## What worked

- Combo routes. The corner routes matched the published damage exactly (routes starting f1,2 36.1%, b3,2 39.0%, 2,1,d4 37.0%, b1,d4 37.0%), and every one of Crystalline's 33 added moves came out right in the lab.
- The online plumbing: accepting challenges, picking the character, rematches, and going back to the room all worked without anyone touching it.
- Watching clips. I caught combo timing problems from a clip in one look that four automated variants had missed.

## What failed

### It learned to spam, and the CPU let it

Every version of this bot found one thing that worked on its current opponents and did it over and over: C_f121 against the scripted bots, Rolling Stone in self-play, the f1,2 string family against the CPU. Small reward fines did not fix it (one fine moved the opener share from 0.71 to 0.73, the wrong way). A fine cannot teach a move the bot never tries, so in the end we masked openers out by hand, which is a rule, not learning.

### The network was blind

![Run B3's CPU score climbed while its reaction check fell](figures/ppo_score_vs_sees.png)

On 13 December I measured whether v203's choice changes with the situation at all. It did not. It played one list everywhere: J_rc_f121 46%, C_f121 39%, PN_f121 9%, C_f12_ex 4%. Its choice moved about 1% between near, far, knocked down, and on offense. All of the "deciding" came from the legal-move mask. Online, where our safety rules banned half of that list, there was almost nothing left but blocking: attacks were 44% of its picks online against 88% in training.

![What v203 picked and why](figures/ppo_v203_blind.png)

The cause was the network layout and the scale of the targets. The policy and the value head shared the encoder and the GRU, the returns were not normalized, and the value loss had gradients about 150 times larger than the policy's (the 18 against 0.12 from 11 December). The value head pushed the shared GRU into saturation: 86% of its outputs were stuck at +1 or -1. The top move's score had a constant part of 10.8 and a part that depended on the situation of 0.16. A GRU stuck at its limits carries no information, so the policy learned the best fixed list for the average situation.

Version 106 was the least blind of the versions I checked (0.27). After that it got worse while the CPU score held or went up, which is why the score never warned us.

### The CPU score was the wrong target

B3 reached 58% of the damage against the level 19 CPU, which I called decent at the time. One person beat it 4-1 that morning, and people beat it 28 times out of 30. The level 19 CPU kept letting the same f1,2,1 string through, version after version, so a fixed list scored well against it. People noticed the pattern within a match or two.

### The sparring partners were too easy

We built partner bots to stand in for people. Frozen v203 took 72% of the damage from them, while real people held it to 38%. A near-random beginner network still took 61% off them, because they never blocked while walking or waiting. They needed a lot more work before any score against them meant something.

### Process mistakes

- Three days of score checks, entropy tuning, and opener-share tuning never once asked whether the network reacts to the fight.
- I reported the average reward per update as progress once. With a mixed opponent pool, that number mostly shows which opponent came up in that update.
- The top single move share hid the spam, because the spam was split across four macros that all start with the same string. Grouping moves by opener showed it.
- Early on, a training dummy that never blocks made combos look real that were not, and a scorer counted hits on an opponent who was already lying down.

## The fix we tried

![Toy test and run B4](figures/ppo_fix_b4.png)

PolicyNet2 kept the GRU but changed everything around it: normalized inputs, LayerNorm, a direct path from the encoder to the policy that goes around the GRU, a separate value network that reads a detached copy of the memory, and scaled returns. On a toy test (same data, same learner, a made-up rule to follow) the old layout followed the rule 61% of the time with a reaction score of 0.00, and the new one 79% with 0.56. In the real game, run B4 went from 0.009 to 0.109 over 23 versions. Its score against the CPU stayed near 25% in that time, so the fix is only proven up to "it started to look".

## Why we stopped PPO

PPO is on-policy: each fight is used for one update and then thrown away. With one game copy at 8 to 12 times speed, that meant about 400,000 decisions and 203 updates for the whole of run B3. adain's Hellfire Scorpion net (h6m) at the same point had learned from a ring of about 2 million kept decisions with about 9 million updates, plus recorded human play (my own Hellfire games), several game copies, and a GPU cluster. Double DQN reuses every fight hundreds of times, and when the game is the slow part, that matters more than anything else in the setup. On 13 December I switched Tremor to Double DQN, using adain's learner code. That work is in [TREMOR_NOW.md](TREMOR_NOW.md).

## The reaction check

This is the check that would have saved those three days. Run it on any policy before judging a score, and log it every update. Under about 0.10, stop and look.

```python
from collections import Counter, defaultdict

def reaction_score(picks, situations):
    """How much a policy's choice changes with the fight.

    picks:      the policy's top move for each recorded decision, computed with
                EVERY move allowed, so a legal-move mask cannot do the deciding
    situations: a label for each decision, e.g. "near:he_attacks", "far:other",
                "mid:he_hit_or_down"
    Returns 0 when every situation gets the same mix of picks (blind) and
    higher values when the picks change with what is happening.
    """
    n = len(picks)
    overall = Counter(picks)
    groups = defaultdict(list)
    for move, sit in zip(picks, situations):
        groups[sit].append(move)
    score = 0.0
    for moves in groups.values():
        m = len(moves)
        mix = Counter(moves)
        tv = 0.5 * sum(abs(mix[a] / m - overall[a] / n) for a in overall)
        score += (m / n) * tv   # total variation from the overall mix, weighted by group size
    return score
```

We group by range (near, mid, far) crossed with what is happening (he attacks, he is in the air, he is hit or down, we block, other). For scale, on checks like this one: v203 scored about 0.01, adain's Hellfire net h6m 0.357, and the Double DQN Tremor between about 0.19 and 0.29.
