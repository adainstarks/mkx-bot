# MKX bot

![Scorpion and Tremor](art/fighters.jpg)

Two bots that play Mortal Kombat X against people. [adain](https://github.com/adainstarks) made Scorpion and [Gus](https://github.com/gusmarcum) made Tremor.

They read the fight 60 times a second and press buttons on a virtual controller. Both learned mostly by playing: against the computer, against other bots, and against people online.

| Bot | Made by | Online matches won | Played |
|---|---|---|---|
| Scorpion (Hellfire) | adain | 67 of 79 | 15 to 16 December |
| Tremor (Crystalline) | Gus | 206 of 263 | 21 to 23 December |

Scorpion is finished. Tremor is still training. On 17 December he won 7 of 78, all against one strong player.

## How it works

A neural network looks at the fight, scores about a hundred moves and combos by how much life each one should gain, and picks one. Rules on top cover what the network is bad at, like punishing a blocked move on the first possible frame.

Several copies of the game train at once, on a PC and on a GPU cluster. Every fight is saved, and the learner replays them to make a better network.

## What we learned

- Many bugs that looked like bad decisions were timing. A press two frames late is a different move or no move at all.
- Beating the hardest computer opponent did not carry over to people the way we expected.
- People adapt. Since 22 December Tremor wins 93% of first matches against someone and 72% of third and fourth ones.
- Short tests fooled us. It takes about 273 matches on each side to prove a 10 point change in win rate, so the old and new versions now play the same opponents at the same time.

## Read more

- [How Hellfire Scorpion was built](docs/HISTORY.md)
- [How Tremor works and where he stands](gus/TREMOR_NOW.md)
- [An earlier Tremor that failed, and why](gus/TREMOR_PPO_GRU.md)
- [Smoke, the first bot on Gus's side](gus/SMOKE.md)

## Where is the code?

The code and the trained networks are private so nobody can take the bots online. Ours never play ranked or random matchmaking. We can walk through the code in an interview.

## Credits

adain built the engine, the learner and Hellfire Scorpion. Gus built Tremor and Smoke, and runs Tremor's training, testing and online matches.

The learning methods are published work: DQN (Mnih et al., 2015), Double DQN (van Hasselt et al., 2016), dueling networks (Wang et al., 2016) and R2D3 (Paine et al., 2019).

The pictures are official Mortal Kombat X art. The game and its characters belong to Warner Bros. and NetherRealm Studios. This is a fan project and is not connected to them.
