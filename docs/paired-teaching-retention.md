# Paired teaching, critic handoff and retention

All four authorized steps and the independent audit are complete.
The paired workbook fixed missing training-pair coverage, and a frozen-feature
critic fit substantially reduced value error. Reliable tactical transfer and
an improvement against greedy opponents were not established.

## Questions and controls

The previous tiny-workbook experiment showed that the unchanged model could
memorize all 35 examples but failed to change its answer reliably when an
award context changed. Only one of six available matched training pairs was
fully taught. Actor-only teaching also changed predictions from the shared
critic even though the critic's own output weights stayed fixed.

This study tests four things in order: complete paired-example coverage,
transfer to fresh boards, critic-only recalibration with the move chooser
frozen, and retention during bounded PPO followed by fresh full games.
It keeps the existing two-layer width-128 network, observation schema 2,
action schema 1, set-valued tactical teaching loss, engine and terminal-win
reward. No larger architecture or human-video labels are introduced.

The original u350 checkpoint remains unchanged. Its SHA256 is
67a0ad501d00b5031e3e53f3f87383f96a21b1224ce812907bf6f29d8c1de8a2.
The frozen image is
sha256:c7cde0b9af63db3a985bf572faa61b0b0192599f3341ab0c131d4bb2e1de23bb.

## Step 1: a matched paired workbook

The control is the old 35-example selection on seven boards. The paired
selection includes both sides of all six exact-mask, disjoint-winning-answer
pairs. It retains 27 control rows and replaces eight. Both still have seven
examples for each response: settlement, city, road, Knight and Road Building.
All eight positive/tie scenario types remain covered.

Selection is deterministic: include the required pair members, retain existing
control rows wherever response quotas allow, then fill from source-row order.
It uses labels and source metadata, never model scores. All seven learner roles
are still represented, although the pair requirement changes their row counts.
The original board layouts, public-information boundaries and engine-proved
winning targets are reused without alteration.

Both cases load identical original weights with fresh Adam and shuffle state.
Each gets exactly 2048 full-workbook updates at learning rate 0.0001, epsilon
0.00001, clipping 0.5 and batch limit 128. Thirty-five rows fit in one batch,
so a pass is one update. The same local shuffle seed is used in both cases.
There are no duplicated rows, extra paired examples or additional training
steps in the paired arm. The endpoint at 2048 is primary.

Scores and complete model/Adam/shuffle states are retained at steps
0, 32, 128, 256, 512, 1024 and 2048. Development curves describe behavior;
they never select a checkpoint or change the recipe.

## Step 2: transfer beyond the taught boards

The new development set contains 14 fresh board layouts, two for each
three/four-player learner role. Seeds 4200000001 through 4200000014 are
separate from the seven teaching boards and the previously inspected seven
development boards. There are 154 constructed positions: 112 winning or
opposite-answer questions and 42 unscored nonterminal controls.

Each of eight scored scenarios has 14 questions. Thirteen exact-mask,
opposite-answer pairs are available. The existing gate requires at least
90% in each of the five primary subjects and three tie traps. A good city
score cannot compensate for a failed award comparison.

The generator checked 4756 typed-engine branches and compared targets with
the public-information teacher. These are deliberately constructed puzzles,
not samples from natural complete games. Development scores measure tactical
transfer; they are not game win rates. The older reserved examination is
not accessed.

## Step 3: repair the value estimate without changing moves

The paired actor plays a fixed 56-game training corpus and 28 separate
validation games against greedy and random opponents. Both player counts
and all seats are covered against both opponents. The actor is fixed for
this collection. The training and validation seed families are 4220000000
and 4221000000, with explicit cohort offsets.

Each retained learner decision receives its actual final game result:
one if that learner won, zero otherwise. Capped games are excluded from this
fit instead of assigned invented losses or critic bootstrap targets.
Undiscounted terminal outcomes match the unchanged training objective.
Rows from one game stay in one split; their correlation is not treated as
independent evidence.

Shared hidden features are cached once. A 129-parameter linear value head
(128 weights plus bias) is then fitted without gradients through the actor
or trunk. Its values are copied into only the final row of the existing
fused output matrix and bias. Every other parameter remains bit-identical,
including the conditional discard head.

The primary method is a direct float64 ridge solve: mean squared error plus
0.001 times squared weights, with an unpenalized bias, then float32 storage.
A 256-step Adam fit is a predeclared diagnostic alternative, using the
existing stale value head as its start, learning rate 0.001, epsilon 0.00001,
minibatches of 256 and clipping 0.5. A constant training-outcome mean provides
a baseline. Validation does not choose which method proceeds to PPO:
ridge was declared primary beforehand.

This is value-error recalibration, not a guarantee of calibrated probabilities.
The critic remains an unconstrained scalar. Predictions outside zero to one
are possible, and lower error alone does not establish stronger play.

## Step 4: ordinary preservation, PPO retention and full games

Four arms start from the identical paired actor: stale critic, ridge critic,
stale critic plus replay, and ridge critic plus replay. The factorial structure
separates the critic change from replay, rather than changing both together.

Two paired practice/shuffle replicates are run. These are different PPO
practice streams from one taught actor, not independent original training
runs. Each arm receives 14 eight-game cohorts: every three/four-player
learner seat against both greedy and random opponents once per replicate.
There are 112 cohorts and 896 actual practice games in total.

PPO uses the existing configuration with gamma one and GAE lambda one,
fresh Adam/counters and final-checkpoint reporting. No reward shaping,
entropy change, critic-gradient shielding or architectural change is added.
The replay coefficient is the existing 0.1; each minibatch samples 16 tactical
and 16 ordinary lessons from the fixed 35 paired plus 280 natural ordinary
training examples. Complete discard likelihoods are preserved.

Another 560 ordinary examples from separate natural validation games are
never replayed. Their teacher loss, non-discard teacher agreement, agreement
with the original actor and flat-policy KL are descriptive preservation checks.
They test change relative to known behavior, not whether every old teacher
action is strategically optimal. Exact joint teacher loss includes discards;
flat agreement and KL exclude their conditional action decoder.

The final game panel evaluates 11 policies: original, control-taught,
paired-taught and eight final PPO models. Each gets the same eight fresh board
seeds, both player counts, every seat and random/greedy opponents: 112 roles
per model, 1232 total. Seeds 4230000000 through 4230000007 never enter teaching,
critic fitting or PPO practice. Real wins, completed losses, caps and own VP
are reported separately.

Four planned critic/replay contrasts are paired by whole board seed. Each
board cluster contains both practice replicates when pooled. Ordinary 95%
and 98.75% intervals are reported; the latter adjusts four planned contrasts
within an opponent panel. Replicate-level results remain visible. Only eight
board clusters and rare greedy wins cannot provide a strong general strength
claim, even when a zero-event bootstrap interval collapses.

The transfer gate is a diagnostic boundary. The fixed downstream arms run
even if it fails, so they can expose handoff or forgetting problems. A failed
gate never authorizes extra fitting, parameter tuning, promotion or longer
training. All experimental checkpoints and raw results are retained.

## Execution and verification

The separate-seed smoke run completed in 73.93 seconds. Ninety-four relevant
existing/new tests passed, followed by six final experiment-invariant checks.
The final recipe differs from the retained smoke recipe only by added
critic-row seed/seat provenance for the independent audit.

## Teaching results

Both models first reached a recorded 35/35 at update 256 and remained perfect
through update 2048. The paired model fully answered all six training pairs;
the control fully answered one. This establishes local learnability of the
contrasts, not a general award-rule solution.

| Endpoint | Control | Paired |
|---|---:|---:|
| Taught examples | 35/35 | 35/35 |
| Mean winning probability on taught examples | 99.91% | 99.97% |
| All winning questions on familiar boards | 39/56 | 41/56 |
| Complete familiar-board contrast pairs | 1/6 | 6/6 |
| Winning questions on new boards | 49/112 | 52/112 |
| Complete new-board contrast pairs | 0/13 | 1/13 |

The same 14-board development population is used for both arms. The extra
three correct questions are a small diagnostic difference. They do not
establish reliable transfer or stronger game play. Both fail the per-subject
gate. The paired quota also changes the number of rows from each source board:
response balance is matched, while exact per-board row balance is not.

| New-board scenario | Control | Paired |
|---|---:|---:|
| Winning settlement | 5/14 | 7/14 |
| Winning city | 14/14 | 14/14 |
| Winning road | 2/14 | 0/14 |
| Winning Knight/Largest Army | 10/14 | 13/14 |
| Winning Road Building plan | 6/14 | 5/14 |
| Road tie: use the winning Knight | 5/14 | 7/14 |
| Army tie: use the winning road | 4/14 | 2/14 |
| Road Building tie: use the winning Knight | 3/14 | 4/14 |

The remaining road weakness is especially important: pair coverage corrected
the taught cases but did not teach reliable placement of new winning roads.
The paired model's high city and army scores cannot conceal those failures.

The original actor's ordinary validation loss was 3.489. Pure teaching raised
it to 5.498 for the control and 5.760 for the paired model. Yet ordinary
teacher argmax agreement rose from 23.6% to 27.0% and 26.2%. These measure
different things: a few more teacher moves can rank first while confidence
in other teacher moves becomes much worse. Agreement with the original
actor fell to 52.1% and 53.6%. Neither changed behavior nor disagreement
with a heuristic teacher alone proves strategic deterioration.

## Critic results

The actual training corpus contains 8752 retained decisions from 56 completed
games: 17/28 wins against random and 0/28 against greedy. Validation has 3935
decisions from 28 completed games: 12/14 against random and 0/14 against greedy.
There are no caps in either corpus.

| Value estimator | Training MSE | Validation MSE |
|---|---:|---:|
| Stale shared-network critic | 10.0315 | 10.5395 |
| Constant training-outcome mean | 0.2301 | 0.3003 |
| Frozen-feature ridge head | 0.0661 | 0.2017 |
| Frozen-feature 256-step Adam head | 0.0967 | 0.1693 |

The stale critic's mean prediction on validation decisions was 3.7745.
Ridge reduced it to 0.5400; Adam produced 0.5882, compared with a decision-row
target mean of 0.6076. That target mean is not a game win rate: long games
contribute more decision rows, so the game counts above are the win rates.

Both fits preserve actor logits, hidden features and all non-value parameters
exactly. Ridge's stronger training fit did not give the lowest validation
error; the bounded Adam alternative did better on this one corpus. Its
limited optimization may regularize the fit differently, but this is a
hypothesis rather than an isolated explanation or replicated method ranking.
Ridge remains the declared PPO condition. We did not switch methods after
seeing validation.

Neither estimator becomes a perfectly calibrated probability model. Validation
ridge values still range from -1.0898 to 2.1261, and Adam from -0.5723 to
2.1349. The clean conclusion is reduced prediction error with preserved move
outputs, not solved value learning.

Ridge fitting took 0.261 seconds and the 256 Adam updates 0.486 seconds.
These exclude the game collection, hidden-feature preparation and scoring.
Both fit only 129 parameters. The main efficiency gain is avoiding a full
network backward pass and reusing detached features, not a claim that a GPU
would speed up complete Catan training.

## PPO retention results

Each number below is the fixed final checkpoint. The two practice replicates
use the same teaching actor and development questions; their counts should
not be mistaken for independent additional development boards.

| Arm | Taught correct, r0/r1 | New-board correct, r0/r1 | Complete new-board pairs, r0/r1 | Ordinary loss, r0/r1 |
|---|---:|---:|---:|---:|
| Stale critic, PPO | 35/35, 34/35 | 55/112, 54/112 | 1/13, 0/13 | 5.307, 5.147 |
| Ridge critic, PPO | 35/35, 35/35 | 59/112, 60/112 | 1/13, 1/13 | 5.444, 5.759 |
| Stale critic, PPO plus replay | 35/35, 35/35 | 56/112, 56/112 | 1/13, 0/13 | 2.772, 2.769 |
| Ridge critic, PPO plus replay | 35/35, 35/35 | 54/112, 53/112 | 1/13, 1/13 | 2.945, 3.051 |

The tiny taught set is mostly retained even without either intervention.
One stale-critic replicate loses one taught answer and one complete training
pair. Ridge and replay each avoid that particular loss, but two practice
replicates and a 35-question workbook are insufficient to establish a general
anti-forgetting guarantee.

Replay has a clear effect on the measured ordinary teacher loss: all four
replay endpoints are below both the paired-taught loss of 5.760 and the
original actor's 3.489. Ordinary teacher top-choice agreement remains roughly
24% to 28% across endpoints. Better teacher likelihood is therefore a real
confidence change, not a claim of broadly correct ordinary strategy.

Ridge-only PPO has the best aggregate tactical development counts in these
two streams. Adding replay to ridge reduces those counts to 54 and 53.
Recalibration and replay cannot simply be assumed to add their benefits.
Every arm still fails the scenario gate, and none solves more than one of
13 complete new-board pairs.

The practice totals are 896 completed games, 474088 physical engine actions,
135093 retained learner decisions and 2309 PPO minibatch optimizer steps.
The bot wins 318/448 random-opponent games and 0/448 greedy-opponent games.
Each arm gets 56 greedy and 56 random practice games per replicate.

With the unchanged terminal reward, the greedy cohorts supply no positive
terminal-win examples. They still supply zero-outcome value information and
can produce finite policy updates through estimated advantages; this is not
a claim that all gradients vanish. It does explain why extra practice alone
has little direct evidence about which new behavior actually wins.

## Fresh full-game results

Every table entry has 56 games against the named opponent. All 1232 games
finish through an actual winner, with zero action caps. Own VP is a separate
diagnostic and never substitutes for a real win.

| Model | Random wins | Greedy wins | Mean own VP across both opponents |
|---|---:|---:|---:|
| Original | 42/56 | 0/56 | 6.286 |
| Control-taught | 48/56 | 0/56 | 6.446 |
| Paired-taught | 43/56 | 1/56 | 6.375 |
| r0 stale critic | 41/56 | 0/56 | 6.259 |
| r0 ridge critic | 43/56 | 0/56 | 6.286 |
| r0 stale plus replay | 43/56 | 0/56 | 6.214 |
| r0 ridge plus replay | 37/56 | 0/56 | 6.080 |
| r1 stale critic | 41/56 | 0/56 | 6.268 |
| r1 ridge critic | 44/56 | 0/56 | 6.375 |
| r1 stale plus replay | 44/56 | 0/56 | 6.170 |
| r1 ridge plus replay | 42/56 | 0/56 | 6.161 |

Pooled across the two practice replicates, random wins are 82/112 stale,
87/112 ridge, 87/112 stale plus replay, and 79/112 ridge plus replay.
Every PPO arm is 0/112 against greedy. The paired-taught actor's single
greedy win is inconclusive; its absence after PPO does not establish a causal
regression from one event.

The headline strength conclusion is that this pilot establishes no
improvement against greedy. Low critic error and high taught-set accuracy
are useful checks, but neither is a substitute for held-out complete games.

## How uncertain are the differences?

The paired workbook's three extra correct development questions are a
2.68 percentage-point difference. Resampling the 14 complete board groups
gives a 95% interval of -6.25 to +11.61 points. The data support complete
training-pair coverage; they do not establish a general transfer improvement.

The table below uses pooled practice replicates and whole-board clustering.
Changes are in percentage points of actual random-opponent game wins.
All intervals include zero.

| Planned comparison | Change | 95% interval | Adjusted 98.75% interval |
|---|---:|---:|---:|
| Ridge versus stale critic | +4.46 | [-8.93, +16.07] | [-11.61, +19.64] |
| Replay versus no replay, stale critic | +4.46 | [-9.82, +16.96] | [-13.39, +19.64] |
| Replay versus no replay, ridge critic | -7.14 | [-16.07, +1.79] | [-18.75, +3.57] |
| Ridge versus stale critic, both with replay | -7.14 | [-15.18, +1.79] | [-16.96, +3.57] |

Greedy comparisons observe no wins in either PPO condition. Their bootstrap
intervals collapse to zero because the sampled board groups contain no
positive events. That is not evidence that the true methods are equivalent
or that larger differences are impossible.

A separate read-only secondary check compares the three starting policies.
Control teaching versus original is +10.71 points against random, with a
95% interval of [-3.57, +23.21]; paired teaching versus original is +1.79,
with [-14.29, +16.07]. Paired versus control is -8.93,
with [-26.79, +7.14]. These also fail to establish an improvement.
The paired actor's one greedy win gives a boundary-touching [0, +5.36]
secondary bootstrap interval; one event is not a dependable strength result.

All comparisons are conditional on this small board panel and one pretrained
starting actor. Shared board seeds fix initial layouts; changed moves also
change subsequent game/chance trajectories. Neither seats nor the two
practice replicates are treated as independent new board samples.

## Decisions that show what improved and what did not

Six bounded examples were reconstructed after policies had already chosen
their moves. Policies received only their original observations and legal
masks; fixture recipes were used afterwards for explanation.

On seed 4200000002, three players, seat one, the Road Building tie question
starts at eight VP. The control plays Road Building and stays at eight
immediately. The paired actor plays a Knight, takes Largest Army, and wins
at ten. Its winning-action probability is about 67.6%, versus 32.4% for the
control. This is a concrete successful change, not universal transfer.

On seed 4200000003, three players, seat two, a settlement at vertex 19 wins
from nine VP. The paired actor selects that settlement with about 99.6%
winning probability; the control instead builds road 63 and remains at nine.

On seed 4200000001, three players, seat zero, roads 25, 39 or 41 win through
Longest Road from eight VP. The paired actor chooses road 70 instead, stays
at eight, and assigns the actual winning set only about 0.0027% probability.
The control also misses the winning roads. Knowing that a road is attractive
is not enough: its location and resulting trail must be correct.

On that board's Longest Road tie question, the paired actor builds a city at
vertex 49 and reaches nine, while the verified Knight would win at ten.
This illustrates incomplete award comparison rather than an illegal action.

Pairing can also make an individual answer worse. On the same board's free-road
winning question, the control selects road 58, which has a proved winning
continuation. The paired actor chooses road 49 outside the proved target set.
Its winning-set probability is still about 42.2%, but the wrong action ranks
first. A change in confidence and a change in argmax are different outcomes.

These labels describe sufficient immediate or bounded two-free-road wins.
They do not prove that a different first action loses the eventual full game;
some positions permit further actions in the same turn or longer plans.

## What the model issues now mean

First, the learning machinery can fit the tested conditional examples.
Every taught pair is learned when both members are present. A completely
broken gradient path or an inability to represent these six local contrasts
is inconsistent with this result. That does not prove unlimited capacity
or that the network has discovered a reusable rule.

Second, coverage across locations and award contexts remains inadequate.
Seven teaching boards, tiny response quotas and constructed eight/nine-VP
endings provide narrow evidence about a large state space. The flat
location-specific road outputs may make this data-hungry, but this experiment
does not isolate architecture as the cause. Increasing architecture complexity
is not justified by the current evidence.

Third, actor-only teaching really can leave an unsuitable critic attached
to changed shared features. The stale head's large error and the exact
actor-preserving repair demonstrate a concrete handoff issue. Repairing it
does not automatically repair the actor's tactical choices or establish
that critic drift caused all earlier losses.

Fourth, pure tactical teaching changes ordinary behavior. Replay can recover
teacher likelihood, but that did not establish stronger games here. Its
interaction with recalibration is not uniformly beneficial. A heuristic
teacher and the original actor are useful references, not proofs that every
one of their preferences is optimal.

Finally, greedy practice supplied no successful learner trajectories in
448 attempts. Longer practice at the same distribution is therefore a weak
substitute for better examples of successful decisions and plans. We have
not isolated opening quality in this study, changed rewards, or used the
professional replay collection. Those remain separate questions.

## What I would keep and what I would change next

Keep the paired-coverage audit and separate-board scenario gates. They reveal
failures that a perfect 35/35 score conceals. Keep the frozen-feature value-fit
experiment as a cheap optional handoff check: it changes 129 parameters,
preserves the move chooser exactly and adds no inference operation.
Keep ordinary-loss and real-game measurements alongside tactical accuracy.

Do not promote these tiny-workbook checkpoints or make the tested ridge-plus-
replay combination the default. Do not switch to Adam as a claimed strength
improvement merely because it had lower value validation error in one corpus.
Both fitting methods are useful candidates for a later controlled handoff
test; neither is an established cure for greedy performance.

The next proposed experiment is a broader paired curriculum with ordinary
lessons included from the start, beginning again from the preserved original.
Use many more fresh training boards, varied road layouts and award ownership/
tie contexts. Audit pair inclusion and response/role coverage before fitting;
do not assume an arbitrary fixed quota can cover every required pair.
Reuse the existing numeric lessons and weighted loss rather than adding a
new network or a new reward.

Reserve fresh whole boards for validation and a later untouched final check.
These 14 development boards and eight game seeds have now been inspected and
must not become repeatedly reused selection tests. Require strong performance
in every road/award trap category and complete opposite-answer pairs, alongside
ordinary preservation, before a longer PPO commitment.

Successful natural-game decisions from a checked stronger teacher, and
reviewed professional examples when available, can complement the synthetic
rules workbook. Winning games should not label every move as optimal, and
human observations must still pass legal-state and information-boundary checks.
The aim is to show the bot more successful alternatives, especially where its
current practice yields only losses.

Once transfer passes, repeat the small actor-preserving critic handoff and
bounded retention comparison. Then spend the larger evaluation budget on
fresh fixed-opponent games. These are proposals, not additional runs started
after this study.

## Verification, efficiency and cleanup

The main recipe finished in 503.00 seconds, about eight minutes 23 seconds.
It used one Torch CPU thread, a four-core container limit and four GiB memory,
with networking disabled and no host package installation. The finite work
finished sooner than the initial 15–30-minute estimate; no allowance was
extended and no favorable checkpoint was selected.

PPO collection accounted for about 153.00 seconds and updates 71.63 seconds.
The largest measured rollout array payload was 14348736 bytes, about 13.68 MiB;
this excludes Python/game/RNG objects, model/Adam state and the saved critic
corpus. Different arms produce different trajectories, so their timing
differences are not isolated implementation speed comparisons.

Prepared immutable geometry, existing numeric observations, learner-only
rollout storage, bounded eight-game batches and the existing sparse discard
format remain unchanged. Detached hidden features avoid repeated full-network
backpropagation in critic fitting. All new diagnostic work is offline; no
extra target search, logging or dataset handling enters normal inference,
the engine or collector.

The independent audit passed:

- All 4096 teaching updates reproduced exactly, with two explicit restores
  at update 1024, including Adam and local shuffle state.
- All 194 retained model/trainer/anchor states are hashed. PPO schemas,
  original identities, configs, counters and finite parameters reconcile.
- All 256 diagnostic critic Adam steps reproduce exactly. Ridge coefficients
  match an independently formulated augmented least-squares solution.
- Actor outputs and hidden features remain exact on all 12687 critic rows.
  Critic labels reconcile with real game seeds, learner seats and winners.
- Independent scalar inference reconciles 5082 train/development predictions.
- A separate zero-update scalar check verifies another 6545 ordinary/taught
  endpoint rows across all 11 policies, including 26 complete sequential
  discard likelihoods per model, phase weights, teacher agreement and KL.
- All 154 fresh constructed positions reconstruct with invariants and
  4756 typed-engine branch checks.
- Eight first PPO cohorts and updates reproduce exactly, including model,
  Adam, shuffle and replay-sampler states.
- All 1232 final roles, wins/losses/caps and own VP reconcile. A bounded
  154-role subset replays with every engine invariant and exact final
  engine/policy RNG fingerprints.
- Pooled and per-replicate whole-board comparisons are independently checked.

These replays are verification-only recomputation of the fixed recipes, not
extra candidate training or hyperparameter selection. No new candidate
checkpoints are saved by the audit.

Ninety-four targeted tests passed, followed by six final experiment tests.
The application and helpers pass lint, formatting and compilation checks;
the learning-container build is checked separately. The frozen application
had passed the 1174-test full suite previously; that full suite was not
rerun for this offline-only study.

All 70 application Python files remain unchanged. Original checkpoints,
the old workbooks, natural datasets and reserved examination are preserved.
Only offline reproducibility recipes, raw artifacts and documentation were
added. Owned exited experiment/audit containers are removed after logs and
metadata are saved; every trained checkpoint and raw result is retained.
No model is promoted, and the existing game dashboard is unchanged.
The two verified empty writer-lock files are also removed. Training and
auditing have exited; neither requires the computer to stay awake now.

## Artifact map

Paths are relative to output/paired-retention-20261017:

- protocol.json and launcher.json: frozen settings, hashes and owned runtime.
- data/selection.json and data/manifest.json: exact paired/ordinary source
  rows, fresh development provenance and immutable numeric inputs.
- run/control and run/paired: teaching curves, seven states each and final
  taught PPO-compatible checkpoints.
- run/critic-*.npz, run/critic-scores.json and run/ridge.pt: actual game targets,
  detached features, method results and primary value-only checkpoint.
- run/r0 and run/r1: all PPO/replay states, raw cohort metrics and retention.
- run/evaluation-*.json and run/comparison.json: all individual final game
  roles and fixed-endpoint comparisons.
- audit.json, decision-examples.json and secondary-game-comparisons.json:
  independent checks, concrete choices and secondary starting-policy intervals.
- secondary-metrics-verification.json: independent ordinary/taught endpoint
  likelihoods, including complete discards; zero optimizer updates.
- summary-tables.json: full-precision report tables.
- preservation.json, final-checks.json, cleanup.json and completion.json:
  final boundaries and verification receipts.
- experiment.py, test_experiment.py, audit.py and secondary.py: isolated
  reproducibility/checking code. The separate smoke recipe/protocol are kept
  to explain the provenance-only instrumentation revision.

## Plain-language explanation

We changed the workbook so it showed both sides of six tricky situations:
when the road wins, and when a similar-looking position needs the Knight.
The bot learned all six pairs on its practice boards. On new boards it still
usually failed to adapt, especially when the correct road location changed.

We also repaired its score-estimating component without changing its moves.
That repair worked at estimating results more accurately. Short practice and
lesson replay kept most taught answers and helped one everyday-decision
measurement, but did not make the bot reliably beat greedy.

The next useful investment is broader, varied teaching mixed with ordinary
play, with new boards checking whether it learned the idea. More memorization
of the same workbook, a larger network or a longer training timer would not
yet address the failure these tests actually exposed.
