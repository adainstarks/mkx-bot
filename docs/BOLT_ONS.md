# Bolt-ons: improvements to the v2r network and its learner

From 16 December 2026 v2r, the memory network ([BRAIN_V2.md](BRAIN_V2.md)), is the only network. The learner of
h6m, the earlier main network, was stopped and its last weights frozen; every training copy plays v2r, and v2r's
learner learns from all of their fights. Instead of training a second network to compete with it, improvements
("parts") are added to v2r one at a time. This document lists the parts considered, the measured problem each one
targets, the evidence for it from published work, and what happened to the parts that were built.

None of the papers below tested on MKX: their numbers say what a part did elsewhere, not what it will do here. A
part stays on only if it does not lose in the project's own tests.

Notation: "he" is the opponent. "Net a minute" is damage dealt minus damage taken, in life bars per game minute.
"±" is one standard error; brackets are confidence intervals. A hidden online A/B test plays each online match with one of two
versions, and which version played stays hidden until the test is read.

## Outcome

| Part | What | Flag (`mkx/r2d3.py` unless noted) | Outcome |
|---|---|---|---|
| 1 | Train the memory the way it plays | none | The free test found no problem; the fixes were not built |
| 2 | Pull toward a frozen v2r instead of h6m | `--distill <saved v2r file>` | On; held over the whole roster |
| 3 | Self-prediction side head | `--aux-weight 0.1 --aux-ramp 20000` | On; no measurable gain or loss |
| 4 | The opponent's habits as inputs | `--habits` | On; the final net has 279 inputs |
| 5 | Faster play | one math-library thread; `train.py --fused-net on` | One thread on the training copies; the fused net built, off |
| 6 | Values as histograms (HL-Gauss) | `--hl-bins N` | Built and tested, never turned on |
| 7 | Residual blocks and weight decay | `--res-blocks N`, `--weight-decay W` | Built and tested, never turned on |
| 8 | A learned vector per matchup (FiLM) | `--matchup-film D` | Built and tested, never turned on |
| 9-10, stage 4 | Resets, better returns, search, a transformer, a delay model | none | Not built |

The finished net, `weights/hellfire_v2r/final_1218.npz`, is v2r with parts 2, 3 and 4: 3,265,591 updates, with
11,978,492 decisions on its tape at the end.

## v2r before the parts

- **Network.** Two nets side by side (an ensemble); play uses their average. Each net:
  - 2 input layers of 512 (LayerNorm, ReLU);
  - a GRU memory of 512;
  - the input layers' output and the memory's output joined, then a 512 layer;
  - one value for each of the 78 moves (a dueling head).
  - 5.1M weights in all, 2.5M a net.
- **Training (R2D3).**
  - Stretches of 60 decisions from recorded fights. The memory starts empty 20 decisions before the 40 it learns
    from.
  - 5-step returns of damage dealt minus taken; Huber loss.
  - The target averages the next state's move values, weighted by the softmax picks (τ 0.02), and takes the
    minimum of two slow-moving target nets.
  - A margin loss on the human recordings.
  - A permanent 0.2 pull toward a frozen h6m from 12 December (BRAIN_V2.md).
  - Each recorded decision is learned from up to 512 times (`--reuse 512`). New data arrives at about 55 decisions
    a second.
- **Play cost** (measured 16 December on the PC with three copies running, numpy):
  - 6.1-6.5 ms a decision;
  - the same forward pass twice as wide: 16-19 ms;
  - 2048 wide with a 1024 memory: 35 ms.
  - One online frame is 16.7 ms.
  - Part 5 later found that the 6.1-6.5 ms likely included math-library threads competing with each other.

## The problems measured

1. **Its memory hurts on new fights.** The test: 15 online fights it never trained on (15 December, 1,834
   decisions), scored by how well its values matched what happened next (correlation r).

   | Memory | r |
   |---|---|
   | its own memory | +0.309 |
   | an empty memory | +0.377 |
   | h6m (no memory) | +0.198 |

   On fights it trained on, its memory knows the fight: +0.780 with its own memory, +0.038 with another fight's.
   So it memorises fights. It also plays differently from how it trains:
   - in training, the memory starts empty at most 20 decisions back;
   - in play, the memory runs from the start of the run, about 120 decisions in an online fight.
2. **It drifts to rare moves without the pull toward an older net.** This was v2, the same design before the
   retrain, on 12 December. Once the pull toward h6m was gone, the spear went from 0.23 to 0.57 a game minute, f1
   from 0.25 to 0.45, and rounds won against h6m at level 19 fell from 91.0% to 77.5%. The fix was the permanent
   0.2 pull toward a frozen h6m. That pull also keeps v2r near what h6m knew on 12 December.
3. **Frame data and move types are already inputs.** The inputs carry the opponent's move: its start-up, active
   and recovery frames, advantage, damage and hit height, and how far into the move he is. They also carry the
   state of the bot's own move (`mkx/features.py`, the extra block). The net does not make full use of them.
4. **The play budget is nearly full.** At 6.1-6.5 ms a decision, a twice-as-wide net (16-19 ms) would take longer
   than one online frame.
5. **Opponents.** The CPU never adapts, while people learn the bot within a match.

## How parts go on without a second network

- **Stage 1 parts bolt straight onto v2r.** Its learner restarts from its own weights with the part on, and the
  play net's shape does not change, or new inputs start at zero weight.
- **Stage 2 parts grow v2r.** New blocks start out doing nothing:
  - a zero-initialised residual block, or Net2Net widening (Chen et al., ICLR 2016);
  - or plasticity injection (Nikishin et al., NeurIPS 2023): the old net is frozen and a new part learns a
    correction on top of it, so the output does not change at the moment it goes on.

  So the grown net starts as v2r and keeps training on v2r's learner: no second learner, one net playing.
- **Before each part, v2r's weights are saved.** That frozen copy is what the part is judged against:
  - held-out fights (value r);
  - level 19, by opponent: training copies split into two arms, one playing the saved net and one the training
    net, against the same opponents;
  - the exploiters;
  - then a hidden online A/B test.

  Judged on the trend over hours to a day. A part that loses comes off: the learner restarts from the saved
  weights.
- **Play code first.** A part that changes the weights file's layout (parts 6, 7 and 8) needs the matching
  `mkx/policy.py` on every machine that plays before a learner publishes such a file. `mkx/policy.py` refuses any
  per-net key it does not know, so a newer file stops the load instead of playing without its parts.

## Stage 1: bolt straight onto v2r

### 1. Train the memory the way it plays (problem 1)

The plan:

- **A free test first** (no training): score play with the memory restarted at each round start, or every 20, 40
  or 60 decisions, on held-out fights.
  - If restarts beat both "carried all fight" and "empty": the mismatch between training and play is the cause.
  - If even short memories lose to an empty one: it is memorisation.
- **Fix A, cheap: restart the memory at each round start, in play and in training.** Online, a round is roughly 50
  decisions (about 120 a fight, 2-3 rounds), close to training's 60-decision stretches. What carries across rounds
  would then come from part 4's habit counts, which cannot memorise a fight.
- **Fix B, R2D2's: store the memory state in the recordings** (every 20th decision is enough) and start training
  stretches from it, with a warm-up. R2D2 (Kapturowski et al., ICLR 2019), the recipe R2D3 is built on, found that
  starting from an empty memory makes stale-memory errors much worse, and that a stored state with a warm-up
  worked best.
- **For memorisation:** the memory's dropout (0.3) or weight decay, judged on held-out fights.

**Result (16 December).** v2r and h6m were frozen, and the value of the move played was compared with the
discounted return that followed, on fights recorded after the freeze. v2r's memory was carried all run, restarted
at each round start (a life refill; a training-copy run has about 11-12), every 20, 40 or 60 decisions, 20 or 40
decisions back, or empty:

| Fights | v2r, own memory (r) | Restarts, minus own | Empty memory, minus own | h6m (r) |
|---|---|---|---|---|
| CPU at level 19 (40 fights, the bot played by v2r) | +0.330 | within ±0.009 | -0.021 [-0.060, +0.016] | +0.410 |
| The Bo' Rai Cho exploiter (40 fights, the bot played by h6m) | +0.409 | -0.003 to -0.008 | -0.017 [-0.035, -0.002] | +0.142 |
| Online (12 fights an arm) | every r between -0.01 and +0.15, nothing apart | | | |

Restarts never beat the memory carried all run, and an empty memory was slightly worse, so neither the mismatch
nor memorisation showed on new fights. Fixes A and B were not built. Which net's values follow the fight better
depends on the opponent: h6m against the level-19 CPU, v2r by far against the exploiter.

### 2. Conservative values instead of the pull toward h6m (problem 2)

- **What it is.** A loss term pushes down the values of moves the recorded data rarely shows in a spot and props
  up the move that was taken. In CQL (conservative Q-learning) it is the log-sum-exp of the allowed moves' values
  minus the taken move's value. With that on, the pull toward h6m comes off and v2r is truly one net.
- **Simplest first step.** Point the pull at a frozen v2r snapshot instead of 12 December's h6m. It still holds
  rare moves down, but toward a better net.
- **Evidence.** Problem 2 is the textbook error of learning values from recorded play: moves the data barely covers
  get guessed too high and nothing corrects them (BCQ, Fujimoto et al. 2019; CQL, Kumar et al. 2020). The replay is
  mostly the bot's own past play, so this applies.
- **Risk.** Too strong a penalty and it only copies its past self. Its weight would be set by the trend against
  the saved v2r.

**Built: the first step** (the CQL penalty itself was not built). The learner's teacher also loads an r2d3 file
and runs it over the same stretches as the learner (`tools/test_1216_teacher.py`: its values equal the bot's play
values from the file within 3e-6). The learner restarted from a saved v2r, which is also the teacher, with the same
0.2 floor.

**Result: kept.**

- About 22,000 updates after the restart (2,120,641 in all), the pull's loss toward the saved v2r was 0.22 (toward
  h6m it had been 1.10), and the training net's top pick agreed with the saved v2r's 79% of the time (with h6m's,
  52%).
- Over a whole turn of the roster (all 100 opponents met by both arms): the training net +1.171 net a minute, the
  saved v2r +1.070; saved minus training -0.101 ± 0.021; the training net better on 66 of 100 opponents.
- Value test on fights no net had trained on: the part-2 net's values followed the returns better than the saved
  v2r's by r +0.039 [+0.012, +0.072] on the training net's fights, +0.026 [-0.007, +0.049] on the saved net's and
  +0.042 [+0.020, +0.062] on other copies' fights. h6m's values still followed the returns best (r +0.40 to +0.42,
  against the part-2 net's +0.27 to +0.32).

### 3. Learn the game's physics on the side: self-prediction heads (problem 3)

- **What it is.** Training-only heads that predict, from the state and the bot's move, what comes next: the next
  few states (in the net's own inner representation), the damage, and the kind and hit height of the opponent's
  next move. They push the shared layers to model frame data and move types (problem 3). Play is unchanged: the
  heads are dropped from the play net.
- **Evidence.**
  - MR.Q (Fujimoto et al., ICLR 2025): adding model-based representation losses to a model-free value learner was
    competitive with the best specialised methods on four benchmarks with one set of settings, with fewer weights,
    and trained much faster than general model-based methods.
  - BBF (Schwarzer et al., ICML 2023): self-prediction, bigger nets and resets reached human level on Atari 100k
    (IQM 1.045).
  - MKX is close to deterministic, with exact frame data, so this should be learnable.
- **Cost.** Learner time only. Its weight ramps up from zero.

**Built.** `--aux-weight W --aux-ramp N`: a side head that predicts the next decision's state from the value
head's input and the move taken: the target nets' encoding of that state, 127 of its inputs, and the two life
changes. Its weight ramps up over N updates; it is not exported. `tools/test_1216_aux.py`: the same Q values and
exported arrays with and without it; on 6 runs its errors fell from 0.19 to 0.03 and from 0.75 to 0.13 in 400
updates.

**Result: kept, with no measurable effect.** It ran at weight 0.1, ramped over 20,000 updates, against the saved net
it started from:

| Copies | Training net | Saved net | Saved minus training | Saved better on |
|---|---|---|---|---|
| Data copies (100 opponents) | +1.168 | +1.196 | +0.028 ± 0.020 | 58 of 100 |
| Judging copies (99 opponents) | +1.198 | +1.199 | +0.001 ± 0.015 | 54 of 99 |

The rule, written before the test: the part comes off only if the saved net is at least 2 standard errors ahead on
the data copies and not behind on the judging copies. It was 1.4 and 0.07 standard errors ahead, so part 3 stayed
on.

### 4. The opponent's habits this round and match as inputs

- **What it is.** Running counts, this round and this match, of:
  - his jump-ins on the bot's get-ups;
  - what he does after blocking (press, throw, jump or wait);
  - his throws, his strings' length and their hit heights;
  - whether he punishes the bot's whiffs.

  Hand-built counts cannot memorise a fight, so they carry over to new people. The new inputs start at zero
  weight, so v2r plays exactly as before until it learns to use them.
- **Evidence.**
  - DRON (He et al., ICML 2016) gave a Q-network features of the opponent's behaviour and beat plain DQN against
    opponents with different styles.
  - Problem 1: the learned memory does not carry over to new fights.

**Built.** `--habits` with `HabitTracker` in `mkx/features.py`: 35 inputs after the extra block (17 for this
round, 17 for this match, and the round number), 279 inputs in all. The tracker counts each frame with the bot's
reaction delay on its own queue, so play and the learner count the same frames. A round starts where a life bar
refills. A `--init` file without the habit inputs is widened with zero weights on them; a 244-input teacher sees
its 244. `tools/test_1216_habits.py`: 20 checks.

A habit net is 35 inputs wider. A running copy does not swap in a net of another input width mid-fight; it takes it
from the next fight, reading the input layout from the net's width (`mkx.features.layout_of`). The online
launcher's net check accepts 185, 244 or 279 inputs (`mkx.ab.bot_fits`).

**Result: kept.** On the judging copies (99 opponents met by both arms), against the net it started from: the
training net +1.230 net a minute against +1.220 (saved minus training -0.009 ± 0.025, saved better on 44); on a
later window +1.263 against +1.227 (-0.036 ± 0.028, saved better on 42). The finished net is the habit version.

## Stage 2: more engine (part 5 first, because of play cost)

### 5. A faster forward pass at play time

- **What it is.**
  - Play with one net distilled from the pair (half the cost; the pair stays in training).
  - And/or a compiled runtime (ONNX Runtime, int8) instead of numpy.
  - Checked on recorded fights: the picks must match.
- **Train big, play small.** Faynt (October 2026, Melee) distilled its 75M net into the 10M one it plays with.

**Built:**

- **One math-library thread.** numpy's OpenBLAS splits each of the net's matrix-vector products over every core
  by default. With three bots and their games sharing the CPU, the threads wait on each other:

  | Where | Setting | One bot alone | Three bots at once |
  |---|---|---|---|
  | Cluster node, 4 cores | default threads | 0.99 ms | 162 ms (for two of them) |
  | Cluster node, 4 cores | one thread | 1.25 ms | 1.4-1.7 ms |
  | PC, quiet | default threads | 1.50 ms (fused 1.32) | 5.35 ms |
  | PC, quiet | one thread | 2.20 ms | 4.88 ms |

  A second PC measurement, with three copies and their bots running, gave the opposite order for three at once
  (default 6.8-7.1 ms, one thread 7.9 ms): the gap is within the load's noise. So `train.py` sets one thread
  (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` default to 1) before numpy loads, except under
  `--takeover` (`tools/takeover.py`: the bot playing online in the owner's own game, one bot alone), where the
  default threads are faster. A value set in the environment beforehand wins. The 6.1-6.5 ms measured on 16
  December likely included this contention.
- **The fused net** (`train.py --fused-net on`, `FusedRecurrentQPolicy` in `mkx/policy.py`). The ensemble's two
  nets run together: their first layers as one product (they read the same input) and every later layer as one
  stacked product, so a decision takes half the numpy calls. The same values to float32 rounding, the same picks
  on 6,612 recorded decisions, 0.84 ms a decision alone on a cluster node (against 0.99). Off by default.
  `tools/test_1217_fused.py`: 9 checks.
- The distilled single play net and the compiled runtime were not built.

### 6. Values as a histogram, not one number (HL-Gauss)

- **What it is.** Each move's value becomes a histogram over the return range (for example 51 bins on -15..+15),
  trained with cross-entropy against a smoothed target. Picks still use the average.
- **Evidence.**
  - Farebrother et al., ICML 2024 oral ("Stop Regressing"):
    - beat the usual regression loss on about three quarters of 60 Atari games;
    - about 30% better when nets were scaled up with mixtures of experts;
    - 1.8-2.1x in multi-game Atari;
    - kept improving where regression got worse.
  - BRC (NeurIPS 2025) builds its many-task value nets on the same loss.
  - Caveat: informal notes on the paper say the gain did not show with deterministic dynamics. Returns here are
    noisy because the opponent's choices vary.
- **A possible mode switch.** With a histogram the bot could play safe when ahead (moves with less downside) and
  take risks when behind (risk-sensitive picks, as in IQN, Dabney et al. 2018).
- **Cost.** 51 bins add about 2M weights a net (on top of 2.5M), so play would be up to about 80% slower: hence
  part 5 first, or fewer bins.

**Built.** `--hl-bins N` (0, the default, keeps one number a move) and `--hl-sigma` (0.75 bin, the paper's
value). Each move's value is a histogram of N bins on [-15, +15] (`--q-max`), in the dueling form in logit space,
trained with cross-entropy against the HL-Gauss histogram of the clamped TD target. Q is the histogram's mean, so
the picks, the pull, the demonstration margin and the target values use it unchanged.

Instead of the planned head-only fit, a scalar `--init` file's heads are converted into histogram heads with the
same values: logits (c_b / σ²) Q_a - c_b² / (2σ²), a normal around each value at the bin centres c_b, which is
still linear in the layer below. Checked on the saved v2r: the same best move on 300 of 300 recorded decisions,
pick probabilities within 0.0005 (total variation, τ 0.02), values within 7e-5 where every value is inside ±13
(0.09% are outside, down to -16.7). `tools/test_1217_hl.py`.

Play cost a decision (cluster node, one thread):

| Value head | Plain | Fused |
|---|---|---|
| one number a move | 1.34 ms | 1.18 ms |
| 21 bins | 1.97 ms | 1.76 ms |
| 31 bins | 2.25 ms | 2.06 ms |
| 51 bins | 2.73 ms | 2.49 ms |

### 7. Residual blocks with normalization, then width

- **What it is.** Residual MLP blocks (LayerNorm first, a skip path around each) plus weight decay, or SimbaV2's
  normalization. Then wider, as play speed allows, grown from v2r as above. v2r has LayerNorm already, but no skip
  paths and no weight decay.
- **Evidence.**
  - BRO (Nauman et al., NeurIPS 2024 spotlight): scaling a regularized value net beat raising the replay ratio.
    Their 26M net at replay ratio 5 beat a 0.55M net at replay ratio 15 in about the same time.
  - SimbaV2 (Lee et al., ICML 2025): kept improving with size, without periodic resets.
- **Caveat.** Obando-Ceron et al. (ICML 2024): in RL, more weights often make results worse. BRO and SimbaV2 credit
  normalization and regularization for making size pay.

**Built.**

- `--res-blocks N`: residual blocks between the join and the value head, z + W2 relu(W1 LN(z) + b1) + b2
  (LayerNorm first, as in BRO). W2 and b2 start at zero, so a net grown from v2r's file gives its values exactly
  until training moves it.
- `--weight-decay W`: AdamW's decoupled weight decay on every weight matrix except the memory's (decay there would
  shorten the memory), and not on biases or LayerNorms.
- `tools/test_1217_res.py`: 26 checks. A net grown at learning rate 0 plays exactly as the plain file; with 2
  blocks and decay 0.01 the blocks learn, and numpy matches torch within 1.4e-6.
- Play cost (PC, one thread, three copies running): 2 blocks of 512 take a decision from 4.3-4.5 ms (fused 3.9)
  to 5.7 ms.

### 8. A learned vector for every matchup

- **What it is.** A learned vector for each of the 100 opponent variations that adjusts every layer (FiLM,
  feature-wise linear modulation: a learned scale and shift for each unit), instead of a one-hot at the input
  only. Optionally, a soft mixture of experts in the last layer.
- **Evidence.**
  - BRC (NeurIPS 2025): big value nets with learned task embeddings learned 280+ tasks with less interference.
  - Soft MoE (Obando-Ceron et al., ICML 2024): value nets improved steadily with more experts. A follow-up found
    that much of that comes from how the layer splits its input, and one bigger expert can match it.
  - Shukai (Naruto Mobile, ICML 2024): one model for a roster of 400+ characters.
  - Faynt: one checkpoint for all 26 Melee characters.
- **Where it would show.** The hardest matchups in the whole-roster side-by-side test at level 19, by rounds won:

  | Opponent | Rounds won |
  |---|---|
  | Kung Jin (Bojutsu) | 15% |
  | Shinnok (Necromancer) | 28% |
  | Jax (Pumped Up) | 35% |

**Built.** `--matchup-film D` (needs `--extra-features`): a learned vector D wide for each opponent slot (his
character and variation from the extra block's one-hots: 34 x 5 = 170 slots, about 101 in use), and from it a
scale and a shift for each LayerNorm output, the two input layers' and the join's: y (1 + γ) + β (FiLM, Perez et
al. 2018). The maps start at zero, so a net grown from v2r's file plays exactly as v2r until it learns. The play
side works out the scales and shifts once per opponent. `tools/test_1217_film.py`: 39 checks. Play cost (PC, one
thread, three copies running, 32-wide vectors): plain 4.49 to 4.56 ms a decision, fused 3.72 to 4.06 ms.

## Stage 3: tuning (not built)

### 9. Scheduled resets (plasticity)

- **What it is.** v2r learns from each decision up to 512 times, for days, which is where overfitting and lost
  learning ability come from. Every so often, reset the last layers, or inject plasticity (as in stage 2).
- **Evidence.**
  - Nikishin et al. 2022 ("The Primacy Bias"): resets helped consistently, and allowed higher replay ratios and
    longer returns where plain agents overfit.
  - BBF uses resets.
  - Newer work says resets alone are not a cure.
- **Priority.** Lower once part 7's normalization is in.

### 10. Better returns

- **What it is.** The returns add up 5 decisions of whatever was played (older nets, the rules, the softmax) as if
  the current net had chosen them, and stop only at moves missing from the move list. Two alternatives:
  - Peng's Q(λ) mixes return lengths instead of one fixed 5.
  - Retrace weights each step by how likely the current net was to play it. That needs each decision's play
    probability, which runs record since brain v2 (`prob`).
- **Evidence.** Kozuno et al. (ICML 2021) found Peng's Q(λ) often beats the cautious return methods.

## Stage 4: big changes (not built)

- **Look-ahead at pick time.** MuZero-style search over the bot's moves and the opponent's replies, with a learned
  model. It needs part 3's model and a play budget the bot does not have.
- **A transformer pretrained on people's play.**
  - Faynt (October 2026): a 10M transformer for all 26 Melee characters, pretrained on about 840,000 human replays,
    then RL. It won 240 of 244 games against 14 earlier bots (they played with 21-24 frames of delay; it had none),
    at 5.2 ms a decision on a T4.
  - This project has nothing near that many recordings of people.
  - POPGym (Morad et al., ICLR 2023) found the GRU the best general-purpose memory in RL; older recurrent nets beat
    linear transformers and newer memory models there. The memory's trouble here is carrying over, not size.
- **Decide earlier with a delay model.**
  - Firoiu et al. 2018 ("At Human Speed"): a learned model of the game made up for the agent's reaction delay in
    Melee, and the agent held up against professionals.
  - The stun pick (deciding during blockstun) was built and switched off because it lost to the exploiter
    (BRAIN_V2.md). A predictor could make an early pick smarter.

## Not a part, but the biggest lever: who it trains against

- **A league.** AlphaStar-style: v2r, its own past snapshots and the exploiters, each matched by how often it beats
  the bot. Shukai's league training reported 22% better sample efficiency. Not built.
- **People-like sparring partners.** A player-2 net started from people's logged online presses. Built: the Bo' Rai
  Cho, Reptile and Tremor partners ([PARTNERS.md](PARTNERS.md)). The online opponents agreed to their inputs being
  used for training; only keyed hashes identify them.
- **Per-opponent profiles.** A learned vector for each regular opponent, keyed by the hash in `online_who`, after
  part 4. Not built.

## Build order

1. Part 1's free test (memory restarts on held-out fights).
2. Stage 1 on v2r, one part at a time, each judged against the saved v2r: part 2's first step, part 1's fix
   (skipped after the free test), part 3, part 4.
3. Part 5.
4. Stage 2, grown on v2r the same way: part 6, then 7, then 8.
5. Stage 3 as tuning; stage 4 later.

Each part went on alone, after the one before it held. Parts 2, 3 and 4 went on in that order and stayed; part 5's
thread setting went on; parts 6, 7 and 8 were built and tested but not turned on before the project ended on 18
December 2026.

Part 3 costs learner time only. Parts 6, 7 and 8 also cost play time (measured above), and play speed on the PC
is the limit: hence part 5 before stage 2.

## Sources

- R2D2: Kapturowski et al., ICLR 2019, openreview.net/forum?id=r1lyTjAqYX
- HL-Gauss: Farebrother et al., ICML 2024, arxiv.org/abs/2403.03950
- BRC: Nauman et al., NeurIPS 2025, arxiv.org/abs/2505.23150
- BRO: Nauman et al., NeurIPS 2024, arxiv.org/abs/2405.16158
- SimbaV2: Lee et al., ICML 2025, arxiv.org/abs/2502.15280
- Soft MoE in deep RL: Obando-Ceron et al., ICML 2024, arxiv.org/abs/2402.08609; follow-up arxiv.org/abs/2410.01930
- MR.Q: Fujimoto et al., ICLR 2025, arxiv.org/abs/2501.16142
- BBF: Schwarzer et al., ICML 2023, arxiv.org/abs/2305.19452
- Primacy bias: Nikishin et al., ICML 2022, arxiv.org/abs/2205.07802
- Plasticity injection: Nikishin et al., NeurIPS 2023, arxiv.org/abs/2305.15555
- Net2Net: Chen, Goodfellow and Shlens, ICLR 2016, arxiv.org/abs/1511.05641
- Peng's Q(λ): Kozuno et al., ICML 2021, arxiv.org/abs/2103.00107
- POPGym: Morad et al., ICLR 2023, arxiv.org/abs/2303.01859
- At Human Speed: Firoiu et al., 2018, arxiv.org/abs/1810.07286
- Shukai (Naruto Mobile): ICML 2024, arxiv.org/abs/2406.01103
- Faynt (Melee): Janati et al., October 2026, arxiv.org/abs/2610.02144
- FiLM: Perez et al., 2018
- CQL: Kumar et al., NeurIPS 2020
- BCQ: Fujimoto et al., ICML 2019
- DRON: He et al., ICML 2016
- IQN: Dabney et al., ICML 2018
