# Brain v2: the recurrent network (R2D3)

Brain v2 is the network design the finished bot plays with. It was built on 12 December 2026 to replace h6m,
the main network until then, which had no memory of the fight. The design had three goals:

- **Memory.** Carry what the fight has shown so far from one decision to the next.
- **Carry everything over.** Start from what h6m already knew, and train on every decision recorded since the
  input fixes of 5 December 2026 ([INPUTS.md](INPUTS.md)).
- **Wider.** Enough capacity for all of that data.

The learner is `mkx/r2d3.py`. Later additions to the network and its learner are in [BOLT_ONS.md](BOLT_ONS.md).

## Terms

- **DQN (deep Q-network):** a network that estimates, for each move the bot can pick, the reward still to come if
  it picks that move (the move's *Q value*). Here the reward is damage dealt minus damage taken.
- **Replay buffer:** the store of recorded decisions that the learner samples its training batches from. Here it
  is one store of rows, the *tape*.
- **GRU (gated recurrent unit):** a small recurrent layer. It keeps a state vector and updates it at every step,
  so the network can use what happened earlier in the fight.
- **R2D3 (Recurrent Replay Distributed DQN from Demonstrations, Paine et al. 2019):** a DQN with a recurrent
  memory, trained on stretches of recorded play instead of single decisions, with human demonstrations mixed into
  every batch. It builds on R2D2 (Kapturowski et al. 2019).
- **Ensemble:** several networks trained side by side. The bot plays their average.
- **Frame advantage:** after a move connects or is blocked, +N means a player can act N frames before the other;
  -N means N frames after.
- **A/B test:** two versions of the bot compared on the same kind of fights. Online, each match is played by one
  version taken from a shuffled schedule, and which version played is hidden until the test is read.

Numbers in brackets are confidence intervals; for the side-by-side tests they are 95% bootstrap intervals, with
runs resampled within each opponent. "Points" are percentage points.

## Names

| Name | What it is |
|---|---|
| h6m | The main network before brain v2: no memory, 2 layers of 256, about 0.3M weights, trained on the newest 2M decisions (about 3 days of play). It always takes its top-scoring move. Its last weights were frozen on 16 December 2026: `weights/hellfire_h6m/final_1216.npz`. |
| v2 | The first brain v2 network. Its memory learned its training fights by heart (below). |
| v2r | v2 retrained so that its memory recalls less of the fights it trained on. It replaced v2 as the challenger on 12 December and became the only network on 16 December 2026. The finished bot plays `weights/hellfire_v2r/final_1218.npz`. |

## Why: what the online fights showed

Brain v2 followed the online matches of the night of 11-12 December 2026. A review of those fights made six
claims about the bot's play. Each was re-counted from the recorded runs:

| Claim | Review's figure | Re-count |
|---|---|---|
| The bot's attacks into a free-standing person get stuffed (hit out of their start-up) | 24.1%; people's attacks into the bot 2.7% | 26-28% against 3-4% that night; 27-28% against 5-10% over all online fights since 5 December. Against the level-19 CPU it is even (35% against 22-32%), so the training copies never taught this |
| Damage the bot took while committed to a move | 82% (55% in start-up, 25% in recovery) | 83% (55%, 25%) that night; 76% over all online fights |
| After blocking a move that leaves the person plus, the bot attacks within 30 frames | 48% | 48%. People facing the bot's plus moves attack 38%. When the person is at 0 to -6, the bot attacks 55-61%, people 71% |
| How soon the bot's first attack comes after it is free | about 6 frames | exactly 6 frames half the time (a built-in 3 frames plus 3 frames of online input delay); people start within 5 frames 31% of the time, the bot 1% |
| The bot attacks after being -7 or worse | 61% | **does not hold**: 32% with measured frame data (the review used the game files' advantage values for normal moves) |
| Walking back at mid range in free moments | about 2% online, 26-33% on the copies | 2-3% online at 150-300 units, 16-33% on the level-19 copies |

## The design

### Network

Each of the two nets in the ensemble:

```
inputs (244) -> 2 layers of 512 (linear, LayerNorm, ReLU) -> GRU memory (512)
             -> [layer output, memory output] joined -> 512 layer (linear, LayerNorm, ReLU)
             -> dueling head: one value for each of the 78 moves
```

The join lets the present state reach the head directly while the memory carries the fight so far. A *dueling*
head estimates one value for the state and one advantage per move, and adds them. The two nets have 5.1M weights
in all; h6m has 0.3M.

### Memory

- The memory starts empty at the start of every recorded run, in play as in training. In play it keeps its state
  when newer weights are loaded mid-fight.
- The learner trains on stretches of 60 recorded decisions. The first 20 only warm the memory up; the last 40 are
  learned from (`--burn 20 --learn 40`). So what the memory keeps is learned from what actually happened earlier
  in real fights.

### Probability picks

The bot draws its move among the allowed ones with probabilities softmax(Q / τ), with temperature τ = 0.02, so
the same situation does not always get the same answer. The learner values that same behaviour: a state is worth
the average over the draw, not the best move's value (expected SARSA: the online nets' softmax chooses, the
target nets' minimum values, as in Double DQN). τ = 0 is h6m's learner exactly.

The temperature was chosen on h6m's values over 31,000 recorded decisions (online and level 19):

| τ | Best move picked | Moves really in play | Q given up per decision |
|---|---|---|---|
| 0.01 | 87-91% | 1.4 | 0.0015 |
| **0.02** | 75-81% | about 2 | 0.006-0.007 |
| 0.05 | 51-56% | 5 (too loose) | 0.032 |

τ is stored in the weights file; `train.py --soft-tau` overrides it for tests. A file without it (h6m's) picks the
best move. Runs record each pick's probability (`prob`).

### Training data

- **One tape of every decision since the input fixes.** At the start that was 4.21M usable decisions (4.13M from
  the training copies, 63,740 from online matches, 10,810 from a recording of Gus playing) in a 12M-row store
  (`--capacity`). The observation is stored once (float16) and each row's n-step return is computed in advance.
  h6m's replay kept only the newest 2M decisions, so 5-8 December had already dropped out of it. New fights join
  as the copies record them.
- **The mix in each batch:**
  - 10% from online fights, which are 1.9% of the data (`--online-frac`);
  - 5% from Gus's recorded play as demonstrations (h6m used 25%; the R2D3 paper found small shares work best),
    with a large-margin loss: the demonstrated move must score at least 0.8 above the others (`--margin`);
  - once the first pass over the backlog is done, 25% from the newest hour (`--recent-frac`);
  - the rest from everything.
- **Update budget.** One update is 64 stretches of 40 learning decisions, 2,560 in all. `--reuse N` sets how many
  times each decision is learned from on average, so the learner makes N / 2,560 updates per new decision.
- **Unchanged from h6m:** the 244 inputs, the 78 moves, every rule and reflex, the reward (damage dealt minus
  taken, scaled by 10), the discount (0.996 a frame, about 4 s), the move masks and the 5-step returns. So the
  side-by-side test against h6m measured the brain alone.

### Starting from h6m

- The learner first fits h6m's values on the recorded decisions for 20,000 updates (`--distill-only`). Then that
  pull fades over 100,000 updates (`--distill-fade`) while the usual DQN loss (the temporal-difference error) takes
  over.
- **The pull never fades below 0.2** (`--distill-floor 0.2`). With no floor, v2's picks drifted to moves that are
  rare in the recorded data, because nothing else holds their values, and each of those moves gets punished:

  | Per game minute | h6m | v2 before the drift | v2 with the pull gone |
  |---|---|---|---|
  | Spear | 0.08 | 0.23 | 0.57 |
  | f1 | at most 0.02 | 0.25 | 0.45 |
  | Jumps | | 0% | 1% |

  In the side-by-side test v2 fell to 77.5% of rounds against h6m's 99.1% on the same copies (nets from about
  516,000 updates; before the drift it was 91.0% against 88.8%). The learner restarted from its newest net
  (612,700 updates) with the floor and kept its update count (`--start-updates`), so its schedule went on where it
  was. Its first nets after that were level with h6m again (92.5% against 92.2% of rounds), and the rare picks fell
  back (spear 0.55 to 0.11 a minute).

### Memorisation, and v2r

v2's memory learned the recorded fights by heart. The test: the correlation r between the value of the move
played and the discounted return that followed.

- In fights it trained on, v2 with its own memory reached r = 0.85. In fights recorded after the net, 0.33: below
  h6m's 0.48 and little above an empty memory's 0.29.
- Giving v2 another fight's memory changed its best move on about 80% of decisions.
- With each decision used about 1,024 times, a 512-unit memory can tell recorded fights apart after 20 decisions
  of warm-up.

**v2r** is the retrain against that:

- each decision used about 128 times (`--reuse 128`);
- online fights at 5% of each batch;
- dropout 0.3 on the memory's output in training (`--core-dropout 0.3`), so the head cannot lean on the memory's
  fine detail;
- the 0.2 pull toward h6m from the start.

It was judged on fights recorded after its nets were frozen, before it played. It replaced v2 because on those
fights its value followed what came next better, and another fight's memory changed its best move less often.
Its memory still did not beat an empty one on new fights.

### Learner speed

With `--reuse 128` the budget allows one update per 20 new decisions. v2r made about 1.5 updates a second and
slept the rest of the time; its first pass over the backlog ran at about 49 a second. It used about 3% of its GPU,
which read 0% busy. h6m's learner made about 100 updates a second of 256 decisions each, about 6 times as many
decisions a second.

On 14 December 2026 v2r restarted with `--reuse 512 --no-catchup --start-updates -1`: four times the updates per
new decision, no second pass over the old fights, and the update count and pull schedule taken from its weights
file. The memorisation check was repeated on held-out online fights: own-memory r 0.309 at 512 against 0.283
before, and another fight's memory left the best move unchanged 36% of the time against 35%. Memorisation did not
come back, so 512 stayed.

## Evaluation

A new net was judged in two steps, and was to replace h6m only by winning both:

1. Side by side with h6m on two training copies with the CPU held at level 19, judged by the trend over hours to
   a day rather than a short window.
2. A hidden online A/B test against h6m, with every lost round analysed.

Results:

- **v2 against h6m** (level 19): over the whole test v2 stayed behind on damage share, -1.7 points [-2.6, -0.9];
  rounds won -1.2 [-2.9, +0.4].
- **v2r against h6m** ran the same way, first with online's 2-frame release gap (frames without block before an
  attack press) and three opponents the bot had not practised against, then on the whole roster.
- From 16 December 2026 v2r was the only network: h6m's learner was stopped and every copy played v2r
  ([BOLT_ONS.md](BOLT_ONS.md)).

## Limits of the design, and the follow-up work

- **Reaction.** The bot decides only after it is free, and its attack shows 6 frames later: the press goes in 3
  frames after the decision and the game shows it 3 frames after that (online input delay). People buffer their
  press during blockstun. The reflexes already press early, and they land 91-96%.
  - Follow-up: the *stun pick* (`train.py --stun-pick`), a pick made 10 frames before the bot is free, so its
    attack shows on the first free frame + 1. A coin flip per situation decided whether it was used.
  - Result: off. At level 19 it gained nothing (+0.59 points net per coin [-0.58, +1.73]). Against the exploiter
    ([PARTNERS.md](PARTNERS.md)) it lost, and lost more as the exploiter learned to block right after its own
    blocked string (-2.85 points [-4.23, -1.41] in the second half). Online, people attacked again after a blocked
    string 63% of the time, so an early press would have to be chosen per opponent.
- **Who it practises against.** 51% of v2's data is the level-15 CPU (Practice's Very Hard) and 1.9% is people.
  The CPU does not counter-poke or space, and on the copies the bot walks back ten times as often as online.
  Follow-up: opponents that adapt ([PARTNERS.md](PARTNERS.md)), more fights against people, and the whole roster
  at level 19.
- **Its own get-up.** The bot's first pick after a knockdown is made on its first free frame, so its press lands 3
  frames later (rise + 4). Meaty attacks (timed to hit on the first frame after the get-up) land before that.
  - A guard works if it is held from 3 or more frames before the get-up ends: then 2 of 31 meaty attacks hit
    online and 0 of 105 on the copies (standing guard), 1-4% against a crouching guard. Held only 1-2 frames
    before, 64-97% hit.
  - Only the wake-up guard (`--wake-guard`, on by default) holds block during the get-up, and it starts on the
    opponent's attack. A jump-in's air attack shows 6 frames before contact (the jump 37 frames before), so the
    guard's hold starts 1-2 frames before the end: too late.
  - People land 44% of their jump-ins on the bot's get-up. The level-19 CPU and the exploiter never jump in there.
  - Follow-up: the *get-up pick* (`train.py --wake-pick 4`, `Env._wake_pick_go`, `tools/test_wake_pick.py`). The
    env asks the net for its first pick after a knockdown with 4 frames of the get-up left (the get-up always lasts
    9 frames). A guard pick is held from then on. Any other pick is pressed with 2 frames left, as before, so
    attacks land where they did. No rule picks anything there: the net already sees the get-up (action kind 0x62
    and the frames into it), where the opponent is and whether he is in the air.
  - Result: no effect on the copies (14 December 2026, 173 and 174 runs): rounds -0.7 points [-2.2, +0.8], damage
    share -0.7 [-1.6, +0.3]. It stays off.
- **What was not logged.** People's own button presses and who each online opponent was. Now every frame row ends
  with what each player is pressing (columns 27 and 28), and online runs record a keyed hash of who played each
  side (`online_who` in the run's `meta.json`), never a name.

## Files

- `mkx/r2d3.py` (learner and network) and `mkx/r2d3_data.py` (the tape). Example from the module's docstring:

  ```
  python -m mkx.r2d3 --runs data/runs,data/human_runs --out weights/hellfire_v2/latest.npz \
      --character char_scorpion_a --variation Hellfire --extra-features --masked-targets \
      --since 1205_0902 --online-since 1205_0902 --online-frac 0.1 --skip-clones \
      --distill weights/hellfire_h6m/latest.npz
  ```

- `tools/test_r2d3.py`: 28 checks. numpy matches torch, the targets match the older learner's on recorded runs,
  the learner runs end to end, and the bot picks only allowed moves on recorded fights.
- Play side: `mkx/policy.py` `RecurrentQPolicy` (`QPolicy.load` returns it for an r2d3 weights file) and
  `mkx/bots.py` `PolicyBot._soft` (the probability pick).
- On the cluster the learner runs as `hamilton/learner.sbatch` with `MODULE=mkx.r2d3`; its distillation teacher
  was a frozen copy of h6m. `tools/hamilton_sync.py --name hellfire_v2r --pull-only` brings the newest weights
  back to the PC.
