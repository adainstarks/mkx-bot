# Where Tremor is now (as of 18 December 2026, morning)

After the PPO attempt ([TREMOR_PPO_GRU.md](TREMOR_PPO_GRU.md)), I stopped building my own learner and put Tremor on adain's stack: his fighter loop, his general rules (the ones that are not Scorpion-specific), and his learner code, which runs Double DQN. What we add is the Tremor part: 112 macros (specials, EX moves, combo routes, anti-airs, pressure strings, run cancels), a Krystal Punch direction rule, and reach limits. The network sees 278 inputs. Training is still running in another session while I write this, so treat every number here as a snapshot.

Short version: it reacts to the fight now, it is getting better against the level 19 CPU night by night, and it is still under even against both the CPU and people.

## How it trains

- **Learner.** Double DQN as adain implemented it in this repo: dueling head, n-step returns, LayerNorm, the minimum of two networks for the target, and a replay buffer of 2 million decisions. Every fight is replayed many times, which is the whole reason we switched.
- **Game copies.** Practice-mode copies of the game against the level 19 CPU across the whole roster (I asked that it never be narrowed to a few characters). On 17 December this was one copy on my PC at 8 times speed. Since that night the copies run on a GPU cluster: 8 copies on one node reach 35 to 42 times real time in total, and a 9th added nothing because the CPUs were already full. The learner does about 144 updates a second and sees 27 to 37 new decisions a second, so data, not updates, is the scarce part.
- **Population.** Besides the main learner, four more learners run on other GPU nodes with different recipes (learning rate 3e-4 or 1e-4, how often to update per new decision, whether online fights are mixed in, a filter for stale moves).
- **Brain gate.** The copies run in pairs: one plays the current kept brain, the other a candidate, against the same opponents at the same time. Every 30 minutes the gate compares damage dealt minus taken per game minute across the pairs, keeps the best candidate whose 90% interval is above zero, and drops one whose interval is below zero or that has run 2 hours without a verdict. This is what made the overnight progress possible: snapshots of one learner vary a lot from hour to hour, and the gate picks the good ones.
- **Reaction check.** The check from the PPO page. On the PC, a watcher stopped the run if it read under 0.10 twice after 100,000 updates. The DQN Tremor measured between about 0.19 and 0.29 there; adain's Hellfire net scores 0.357.

## Results

### Against the CPU

![The brain gate's keeps overnight, 18 December](figures/tremor_now_gate_1218.png)

The first night on my PC (17 December) the damage share against level 19 sat flat around 33%. On the cluster on the night of 18 December, the gate kept a new brain five times. In a paired test over the same 30 minutes, the starting brain won 31.5% of rounds with 32.2% of the damage, and the fifth kept brain won 43.9% with 45.5%. The paired difference was 0.74 life bars a game minute in the new brain's favor (90% interval 0.64 to 0.85, 24 pairs). That is the best Tremor has ever done. It is also still under even, and adain's Hellfire Scorpion wins about 95% of rounds against the same CPU.

Two cautions. The rounds are counted from Practice-mode life refills, so they are an estimate. And the gate's windows were short (19 to 25 pairs), so a brain that wins its window by a little can look better than it is: the fifth brain won 47.5% as a candidate and 43.9% in its next window as the kept brain.

### Against people

On 17 December, before the cluster, the PC brain played 78 matches in a lobby room where I posted that it was a bot. The record was 7-69, all against a Jax (42 matches) or a Liu Kang (36). No cluster-era brain has played people yet.

![Tremor online on 17 December, what went wrong](figures/tremor_online_1217_diagnosis.png)

This diagnosis was useful because it said the opposite of what I expected. Tremor's hits did more damage than theirs (10.1% against 8.5% a hit), so combos were not the problem. It lost because it got hit 60% more often: 75% of the damage it took came while it had chosen to attack, mostly normals and specials started at mid range into a faster button, and buttons pressed right after blocking. Blocking itself cost only 1.3% of its damage taken.

## What is still wrong

- **The CPU is a bad teacher for pressure.** The level 19 CPU starts an attack 1 frame after Tremor's special in 58% of cases and never continues after a blocked hit, so pressure that works on people does not pay against it, and the bot learns not to use it.
- **Short gate windows** can flatter a new brain (above).
- **No online test since 17 December.** Every brain from the cluster is CPU-tested only.
- **Unfinished pieces:** some cancel windows measured in the lab caused a regression on the real copy and are switched off until they are measured again with the real input delay; Rock Drop aim and the Goro escape are not done.
- **Infrastructure:** one node can run game copies, copies have died from a file-handle leak and from dropped connections, and the main learner cannot change its settings without ending its job.

## Why adain is so far ahead

Both projects are about two weeks old. His Hellfire net h6m had about 9.1 million updates on about 2 million of its own decisions by 12 December, plus 10,806 decisions from my own recorded Hellfire play mixed into every batch. He ran three copies at up to 22 times speed, the copies pulled each new network automatically, and he A/B tested his changes. Over one day his h6m went from 87.5% to 95% of rounds against level 19. We spent our first week on a rules bot and three days on a PPO network that was not looking at the fight, so most of the gap is time and data, not the character. adain has since wrapped up his side with his final networks frozen on 18 December.

## Next

- Pick how Tremor learns pressure: a scripted layer built from block advantage, learning from people in private lobbies the way adain's value gate does, or learning from my own recorded Tremor play.
- Harder opponents than level 19: adain's sparring partners, including his Tremor (Crystalline) partner built from people's online play.
- Back online in private lobbies once a new brain clearly beats the old one on the same CPU test.
- Fix the file-handle leak in code instead of raising the limit, and re-measure the cancel windows at the real input delay.
