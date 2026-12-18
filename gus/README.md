# Gus's side: Smoke, Tremor, and what did not work

The main project in this repo is adain's Hellfire Scorpion bot ([../README.md](../README.md)). This folder is my side of it: two bots of mine that did not work out, why they did not, and where my current Tremor bot stands. I am writing up the failures on purpose. Most of what I learned came from them, and I would rather someone reading this skips the three days I lost on a network that was not looking at the fight.

## The pages

| Page | What it covers | How it ended |
|---|---|---|
| [SMOKE.md](SMOKE.md) | Triborg (Smoke). A systematic rule-based AI that ran off a table: fixed priorities, combo routes timed in Practice, a score table per opponent. 4 to 9 December. | Good against the CPU (70% of knockouts against the Very Hard mirror, 53% of the damage across the cast). Online it blocked and never attacked. |
| [TREMOR_PPO_GRU.md](TREMOR_PPO_GRU.md) | Tremor (Crystalline). Recurrent PPO with a GRU, my own learner. 10 to 13 December. | 58% of the damage against the level 19 CPU, 2-28 online. The network ignored its inputs and played one list of moves everywhere. |
| [TREMOR_NOW.md](TREMOR_NOW.md) | Tremor on adain's code, learning with Double DQN, trained on game copies on a GPU cluster with a brain gate. 13 December to now. | Still running. 43.9% of rounds against level 19 after the first cluster night, up from 31.5%. Still under even. |

## What I would tell someone starting a fighting game bot

1. **Check that the policy reacts to the fight before you trust any score.** Group recorded decisions by situation and see whether the choice changes. My PPO net scored 58% against the CPU while its choice moved about 1% between near, far, knocked down, and on offense. The check is at the bottom of [TREMOR_PPO_GRU.md](TREMOR_PPO_GRU.md).
2. **The CPU is not the target.** Both of my bots found something the CPU could not stop and repeated it. People noticed in a match or two. Score against the CPU says very little about people.
3. **Reuse your data.** When the game is the slow part, an on-policy learner that throws away each fight after one update cannot keep up with one that replays every fight hundreds of times.
4. **Watch your own measurements.** A dummy that never blocks makes fake combos, a blocked hit looks like a hit for a frame or two, and a game copy can start with damage turned off. Trace one exchange by hand before trusting a scan.
5. **Pick the method before building.** I spent a week on a rules bot before deciding a learned policy was the goal.

## What is not in this folder, and why

The point of this folder is to show how it was done and what we learned, not to hand anyone a bot to take online. So it has no trained networks, no runner or launcher scripts, no online hand-over tool, no game speed or memory hooks, and no cluster setup. Code appears only as short excerpts that explain an idea, like the reaction check. The charts were made from our own logs.

Online, the bots only played adain, or people in lobbies where I posted that it was a bot. They never played ranked or searched for strangers in matchmaking. No player names appear here.

## References

None of the learning methods here are ours. adain and I wrote game-specific code around them.

- DQN: Mnih et al., "Human-level control through deep reinforcement learning", Nature, 2015.
- Double DQN: van Hasselt, Guez and Silver, "Deep Reinforcement Learning with Double Q-learning", AAAI, 2016.
- Dueling networks: Wang et al., "Dueling Network Architectures for Deep Reinforcement Learning", ICML, 2016.
- PPO: Schulman et al., "Proximal Policy Optimization Algorithms", 2017.
- GAE: Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation", ICLR, 2016.
- GRU: Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation", EMNLP, 2014.
