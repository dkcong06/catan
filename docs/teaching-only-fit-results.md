# Teaching-only fit: results and what they mean

## Main result

Both the existing bot and a fresh network learned all 35 taught examples.
They were first recorded at 35/35 correct at update 256 and remained perfect
through the fixed final update 2048. At the endpoint they assigned, on average,
99.91% and 99.98% probability to verified winning moves.

Transfer remains weak. On the 56 winning questions across seven separate
boards, the original-start model answered 24 correctly and the fresh-start
model answered 23. Both chose the same action for both members of all six
matched opposite-answer development pairs. The network can fit these examples;
reliable use of road and army award rules in changed contexts is still missing.

No complete games or PPO updates were run. These results do not establish an
improvement against greedy opponents. The original saved bot is preserved,
and neither new checkpoint was promoted.

## The question we tested

The previous broader experiment reached only about 46% accuracy on its own
new tactical teaching examples. That left several possibilities: the network
could be unable to learn the examples under the current procedure, its old
weights could make new lessons difficult, or the broader teaching mixture and
budget could be inadequate.

This experiment asked the smaller question first: can the unchanged network
learn a tiny, verified workbook to completion? Then we checked changed positions.
The workbook contains 35 distinct observations, five response types with seven
examples each, all three/four-player learner seats, and eight positive/award-tie
scenario types. It also supplies 21 untaught winning questions on the same
boards and 77 separate-board checks, including 21 unscored nonterminal controls.

## Exact choices and why

We compared two starting points. The original case loads only the network
weights from u350, SHA256
67a0ad501d00b5031e3e53f3f87383f96a21b1224ce812907bf6f29d8c1de8a2.
The fresh case uses seed 4190000000 in the same ActorCritic constructor.
Both have two width-128 ReLU layers, 244,955 parameters, observation schema 2
and action schema 1. One fresh initialization is a diagnostic control, not a
replicated architecture comparison.

Both receive fresh Adam state, learning rate 0.0001, epsilon 0.00001,
fused CPU Adam and global gradient clipping at 0.5. The minibatch limit is 128,
so all 35 rows fit in one batch. Each pass therefore makes exactly one update.
We used the same local shuffle seed, 4190000001. Full-batch shuffling changes
row order rather than which examples are selected; it is not an independent
training replicate.

Every row is tactical and has weight one. The existing loss increases the
combined probability of any proved winning first action. This matters when
several roads all win: learning one valid choice should not be punished for
disagreeing with a single arbitrarily chosen expert label. The original loss,
optimizer implementation and action masks were reused unchanged.

Both cases ran exactly 2048 teaching updates. The final checkpoint was primary;
we did not stop when a favorable development score appeared or select a
different checkpoint. Curves were recorded at 0, 1, 4, 16, 32, 64, 128,
256, 512, 1024 and 2048. Checkpoints were retained at 0, 32, 128, 512,
1024 and 2048: twelve complete model/Adam/shuffle states.

The 100% taught-set argmax gate was declared before fitting. Confidence was
reported separately because a barely preferred correct move and an almost
certain correct move are different learning outcomes. Transfer data were
scored at baseline and at the fixed endpoint only. We did not search
hyperparameters, score the large reserved examination, change rewards, add
ordinary examples, collect gameplay or start PPO.

This all-positive workbook deliberately isolates fitting. Normal Catan play
also needs ordinary decisions, and pure workbook teaching is not proposed as
a replacement for the full training distribution.

## Results in counts

| Measure | Original start | Fresh start |
|---|---:|---:|
| Taught examples before teaching | 14/35 | 2/35 |
| Taught examples at update 128 | 28/35 | 33/35 |
| Taught examples at update 256 | 35/35 | 35/35 |
| Taught examples at update 2048 | 35/35 | 35/35 |
| Final mean probability of a winning taught move | 99.91% | 99.98% |
| Untaught winning questions on familiar boards | 4/21 | 3/21 |
| All winning questions on familiar boards, including taught rows | 39/56 | 38/56 |
| Winning questions on separate boards | 24/56 | 23/56 |

Update 256 is the first *recorded* perfect point, not a claim that the first
correct crossing occurred at exactly that update. There are no saved scores
for every individual update between the declared milestones.

The original-start training loss fell from 4.13024 to 0.0008955; the fresh-start
loss fell from 1.78747 to 0.0002157. The fresh model began with fewer correct
top choices but a lower loss. Accuracy measures which action ranks first;
loss also penalizes confidence in wrong answers. The original can therefore
have better initial accuracy while being much more confident on its mistakes.

The original's separate-board winning count improved from 16/56 to 24/56;
the fresh model improved from 5/56 to 23/56. There is some transfer, but it
falls well short of reliable tactical execution.

The untaught familiar-board subset is deliberately difficult: it contains
only road/Knight responses and alternate award contexts. It has no settlement,
city or Road Building response examples. Its percentages should not be
compared directly with a different subject mixture as a test of familiarity.
The full 56-question familiar and separate-board sets do share all eight
scenario types, seven questions each.

## The separate-board subjects

| Scenario | Original correct | Fresh correct |
|---|---:|---:|
| Winning settlement | 5/7 | 3/7 |
| Winning city | 7/7 | 7/7 |
| Winning road | 1/7 | 1/7 |
| Winning Knight/Largest Army | 5/7 | 5/7 |
| Winning Road Building plan | 5/7 | 5/7 |
| Road tie: take the winning Knight instead | 1/7 | 0/7 |
| Army tie: take the winning road instead | 0/7 | 2/7 |
| Road Building tie: take the winning Knight instead | 0/7 | 0/7 |

Neither case passed the existing development subject gate. The five-primary-
scenario macro scores are 65.7% and 60.0%, but those exclude the three trap
types. The broader eight-scenario totals are only 42.9% and 41.1%. We report
both definitions explicitly so a better aggregate cannot hide award-tie
failures. These small seven-board scores are not directly comparable with
the previous experiment's different development population.

The 21 nonterminal controls on each board split are unscored. Taking an award
at seven points and reaching nine is not automatically a mistake. An empty
short-win target also does not rule out a longer winning plan.

## What paired questions revealed

A matched pair has the same legal action mask and disjoint winning targets.
Both cannot be answered correctly by always selecting the same action.
The surrounding award context must affect the choice.

The full source workbook has six such pairs on its training boards, but the
35-row taught selection includes both members of only one pair. This is a
coverage limitation of the tiny workbook: it was designed first to test
learnability with five equal response buckets, not exhaustive pair coverage.
Including all eight scenario names did not ensure both sides of each
specific counterexample were taught.

On the training-board pairs, both final models answered one pair completely
correctly. The original picked identical actions for five of six pairs and
the fresh model for four. On the six separate-board pairs, each picked the
same action on both members of every pair and completed zero pairs correctly.

This is evidence of weak conditional transfer. It does not prove the network
cannot represent the rule: it learned the taught pair. It also does not prove
that more paired teaching will solve the problem. That is the next controlled
data experiment to run.

## Concrete decisions after teaching

Four bounded development mistakes were reconstructed from saved predictions.
The policies had already made their choices; privileged fixture recipes were
used only afterwards to explain them.

On board seed 4180000001, three players, seat zero, the actor has eight points
and can win through a Longest Road award. Road edges 49, 50, 53 or 55 are each
verified winning choices. The original-start bot instead builds a settlement
at vertex 32 and reaches nine points. The fresh bot chooses road edge 48,
which leaves it at eight. Recognizing that a road might be useful is not enough;
the location and the resulting trail length matter.

On seed 4180000002, three players, seat one, a Knight gives the army award and
wins from eight points. The original picks a city at vertex 38 and reaches
nine; the fresh model picks road edge 62 and stays at eight.

In the Road Building tie question on seed 4180000001, both bots play the
Road Building card even though the verified short win is the Knight. The
original gives the winning action set about 1.36% probability and the fresh
model about 0.12%.

These are missed sufficient short wins, not demonstrations that the chosen
alternative necessarily loses the complete game. The original could, for
example, still build something else later in the turn. The target answers
are bounded immediate/free-road wins rather than a complete strategic search.

## What the optimization diagnostics show

There is no sign of a completely broken training path in this experiment.
Both models reached perfect fit, all trained parameter groups advanced
exactly 2048 Adam steps, and gradients were finite and nonzero when learning
began. The initial raw gradient norms were 8.435 and 1.037, above the existing
0.5 clipping threshold; final norms were 0.00439 and 0.00174 as loss became
small. A small gradient after a near-perfect fit is expected and does not
by itself indicate a vanishing-gradient failure.

The original had 85 first-layer neurons inactive on all 35 initial inputs;
the fresh model had 17. At the end those counts were 87 and 32. These are
input-set-specific activation measurements, not counts of globally dead
neurons. The original still fit all questions using its active features.
This evidence does not justify changing ReLU, width or depth on its own.

The old initialization also did not block small-workbook learning: both
cases achieved the recorded perfect point at 256. Different initial losses
and earlier curve shapes remain real, but this one fresh seed is insufficient
to rank initialization methods generally.

## A confirmed actor–critic handoff risk

Only the actor's teaching loss was optimized. We verified that the value-head
weights and bias stayed bit-identical, and the unused discard decoder also
stayed unchanged. Nevertheless, the shared hidden layers moved.

The mean absolute change in value predictions on the 35 taught inputs was
1.3754 for the original and 1.7336 for the fresh model. The original's mean
value moved from 0.865 to 2.173; the fresh mean moved from 0.011 to -0.699.
These are unconstrained critic estimates, not calibrated win probabilities.
Values outside zero to one are not, by themselves, a coding error.

The practical issue is that actor-only teaching can leave the old critic
attached to a substantially changed representation. Returning straight to
joint PPO while assuming its estimates are still suitable is risky. This
test confirms coupling; it does not prove that this caused the earlier
forgetting or losses, because no PPO retention experiment was run here.

## What is confirmed, and what remains a hypothesis

Confirmed here: the current network/loss can fit the tiny verified workbook;
both initializations transfer poorly on award contrasts; most paired source
questions were not jointly taught; road-location errors persist; actor-only
updates substantially change critic predictions through shared features.

Plausible explanations requiring further tests: sparse coverage encourages
dependence on incidental board context; the flat location-specific action
outputs make relational generalization data-hungry; additional paired
examples may teach the award comparisons more reliably; critic recalibration
may improve a later PPO handoff.

This run does not prove that a larger network is needed, that extra updates
would fix the broader dataset, or that the critic drift explains all past
forgetting. Relative to the previous experiment, dataset size, ordinary-data
mixing, minibatch composition and update count all changed. We cannot assign
the historical improvement to just one of them.

## Recommended next work, in order

1. Build a paired teaching version that includes both sides of award changes.
   Keep the model, loss and optimization recipe fixed, preserve balanced
   response coverage, and audit pair coverage before fitting. Where feasible,
   use a matched small row budget. Judge success by correctly changing the
   chosen move when the winning award changes, not by city accuracy alone.
2. Check transfer on separate boards and per award-trap type. If complete
   training-pair mastery still fails to transfer, increase varied board and
   public-award examples before blaming capacity. New untouched development
   boards are needed for later selection after this set has been examined.
3. Once transfer is reliable, test critic-only recalibration with the actor
   and shared features frozen. Verify actor outputs remain unchanged during
   that phase, then compare subsequent retention.
4. Restore ordinary-decision preservation checks and bounded PPO practice.
   Only then measure fresh full-game strength against fixed greedy opponents,
   all seats and both player counts, separating true wins, losses and caps.

These are proposed future experiments. No additional curriculum, critic fit,
PPO training or game evaluation was launched after the authorized comparison.
More complete games and a larger architecture would currently make it harder
to isolate the demonstrated transfer problem.

## Verification, efficiency and cleanup

The frozen container image was
sha256:c7cde0b9af63db3a985bf572faa61b0b0192599f3341ab0c131d4bb2e1de23bb.
It had already passed the 1174-test full suite in the workbook task. This run
reran 19 relevant trainer/workbook tests, plus a no-update data/gradient
preflight. All experiment helpers passed container lint/format checks.

The independent audit checked twelve checkpoint hashes, exact initial
weights, optimizer settings/counters, unchanged value/discard head parameters,
all recorded learning-curve scores, category metrics and final predictions.
It independently evaluated 1078 scalar observations using float64 probability
and loss arithmetic after the model forward pass.
A further read-only reconciliation checked all 308 baseline action rows and
their initial category/transfer scores; baseline-verification.json records
that check with zero optimizer steps.

It also reproduced all 4096 teaching updates exactly, rebuilding both trainers
at step 1024 from their saved Adam/shuffle states and reaching the identical
final tensors. This was verification-only recomputation of the frozen recipe;
it saved no additional candidate models and did not change the training
allowance or choose new settings. The four decision explanations and paired
coverage inspection performed no updates.

The main run took 24.21 seconds. Timed teaching calls totaled 10.45 seconds for
the original and 7.04 seconds for the fresh case; the remaining time includes
loading, scoring, diagnostics and checkpoint I/O. Cases ran sequentially in one
process, so these are descriptive timings, not an isolated speed comparison.
Torch used one CPU thread; the network-isolated container was limited to four
CPU cores and four GiB. No GPU or host package installation was needed.

All application code, reward rules, geometry/IDs, ports, red-token setup and
engine behavior stayed unchanged. Only task-owned offline recipes, artifacts
and documentation were added. There is no extra diagnostic work in the RL
collection or inference paths. Original weights and all input workbook files
are retained read-only during execution, then independently hash-checked.
Owned exited check containers are removed after saving logs and metadata;
raw models, intermediate states and results are preserved.

## Artifact map

All paths below are relative to output/teaching-fit-20261017:

- protocol.json and launcher.json: frozen choices, hashes and owned runtime.
- run/original and run/fresh: curves, six states each, baseline/final scores
  and individual action predictions.
- run/comparison.json and summary-tables.json: exact endpoint and learning totals.
- audit.json and decision-examples.json: independent verification and concrete
  mistakes, with winning alternatives.
- baseline-verification.json: independent initial-score and action reconciliation.
- pair-coverage.json: which matched pairs were actually taught and whether
  final choices distinguished them.
- preservation.json, final-checks.json, cleanup.json and completion.json:
  final boundaries and evidence.
- experiment.py, audit.py and coverage.py: offline reproducibility recipes.

## Plain-language explanation

We gave two versions of the bot the same short workbook. One already knew how
to play; the other started with random weights. Both learned every taught
answer, so the training machinery can work.

Then we changed the questions. A road award might now belong to someone else,
or a card might only tie an opponent instead of winning. Both bots often
continued making the same choice. They learned the examples much more
reliably than they learned how the award rule should change their decisions.

The next useful lesson is therefore a pair: here is a position where the road
wins; here is almost the same position where the Knight wins. Teach both,
then ask the same kind of question on a new board. Before returning to game
practice, also check the bot's score-estimation component, because teaching
the move-chooser changed the features that component relies on.
