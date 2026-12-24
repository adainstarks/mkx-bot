# Tremor (Crystalline), December 2026

![Tremor](../art/tremor.jpg)

After the PPO attempt ([TREMOR_PPO_GRU.md](TREMOR_PPO_GRU.md)) I stopped building my own learner and put Tremor on adain's engine and learner code. This page is where he stands on the night of 23 December.

## Results against people

| Period | Won | Notes |
|---|---|---|
| 17 December | 7 of 78 | Early version, all against one strong player |
| 19 December to the afternoon of the 21st | 299 of 480 | |
| Night of 21 December to the evening of the 23rd | 206 of 263 | |
| 23 December, late | 16 of 17 | Right after five changes. Too few matches to prove anything, and 13 of them were against Scorpions. |

Matches from the evening of the 21st are not in the table. He never plays ranked or random matchmaking.

## How he works

1. Double DQN with a dueling head, two networks together. It takes 278 numbers about the fight and picks one of 112 moves and combos.
2. Small rules on top can stop a pick, swap it, or fix how a move is typed. Each one can be switched on or off for each copy of the game.
3. Six copies of the game play around the clock. They work in pairs, one with the current best network and one with a challenger, on the same opponents. A challenger only takes over if it does better.

## How I know if a rule helps

There are dozens of rules, and most were added after watching him lose. Until this week I could not say which ones worked.

Now the training copies switch many of the rules off at random for a few minutes at a time, and I compare the fights with and without each one. These four cleared the bar (100 is one life bar):

| Change | Life gained a minute |
|---|---|
| Stops holding back after a blocked move when he can go again | +7.8 |
| Stops using a list of moves that lose life in neutral | +6.2 |
| Times his ground stomp to every knockdown | +5.0 |
| Finishes his strings when they are blocked | +4.9 |

The same test caught one of my own rules costing him 5.5 a minute. It stopped him from repeating a move that had just been blocked. I took it out.

## One bug

From a low block, his armored punch often did not come out. The network picked it and the rules let it through, so it looked fine on paper. Counting what the game actually did showed it came out 13 of 55 times in one rule. The buttons were typed with gaps the game does not accept while down is held. Typed the right way it came out 500 of 514 times on two training copies.

## What is still wrong

- The network knows the computer better than it knows people. Given two moves it rates about the same, 29 of 29 saved networks picked the better one against the computer. Against people it was 10 of 27. The rules do a lot of the work online.
- People figure him out. Since 22 December he wins 93% of first matches and 72% of third and fourth ones.
- Players who stay far away and shoot. He won 5 of 15 against them when I measured it, and 68 of 77 against everyone else.
- One good Tanya beat him 5 times out of 5.

Eleven variations of the network were trained on the same fights and none was clearly better. The next thing to change looks like who he practices against.

## References

DQN (Mnih et al., 2015), Double DQN (van Hasselt et al., 2016), dueling networks (Wang et al., 2016). The learner is adain's implementation.
