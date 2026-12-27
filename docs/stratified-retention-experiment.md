# Short stratified teaching and retention experiment

## Question and boundary

This experiment asks whether broader, balanced tactical lessons teach the
existing bot to recognize immediate winning decisions, and whether that
knowledge survives a small amount of PPO practice. It does not change the
network, observations, reward, teacher, game rules, or PPO implementation.
The reserved tactical examination remains unscored. Development results below
are diagnostic, not an unseen final examination or a model-selection result.

The recipe is frozen in output/stratified-retention-20261017/protocol.json.
All application modules come from checked image
sha256:1856959e8d34ad19f9307c9babe6d94495b056ee930780b8f49a8d7976014132.
The offline runner and audit recipes live only in this experiment's output
folder; no additional production training machinery is introduced.

## Matched comparison

Both teaching conditions start from identical original u350 network weights,
with a fresh actor-teaching Adam optimizer. This directly tests continuing to
teach the existing bot. Two paired local shuffle seeds test sensitivity to
example order; they are not two independent original training runs.

Each condition has 560 rows: 280 tactical and the exact same 280 ordinary
decisions drawn without replacement from the existing natural training corpus.
Sparse discard labels are carried over with their row indices remapped.
The original full discard likelihood and phase weighting remain intact.

The natural control samples 280 tactical rows with replacement from the
previous 63 naturally encountered winning decisions. Repetition is deliberate:
it matches teaching-row and optimization budgets without inventing additional
natural wins. The stratified condition uses all 280 unique new supplementary
training rows, with equal settlement, city, road, Knight and Road Building
response buckets. This compares complete data packages; it cannot separately
identify effects of diversity, construction, or category balance.

Both conditions receive 32 fixed passes with minibatches of 128, or exactly
160 Adam steps per replicate, at learning rate 0.0001. Existing set-valued
winning-action likelihood credits every proved winning first action.
Ordinary labels remain teacher imitation, not claims of strategic optimality.
There are 640 actor-teaching steps across the four taught models.

This is not a rerun of the earlier fresh-initialization pilot: it starts from
the original trained weights, uses 160 rather than 528 teaching steps per
model, and measures a broader development workbook. Historical aggregate
accuracies from the narrower examination cannot be compared directly.

Each taught model then forks into ordinary PPO and PPO with the existing
0.1-strength replay anchor. Replay samples 16 tactical and 16 ordinary rows
per learner minibatch in both curricula. The taught model is also retained as
an unpracticed reference. PPO starts with a new Adam state, lambda one and the
unchanged remaining defaults, including shared critic gradients and entropy
coefficient zero. A teaching-only change to shared features can alter critic
predictions despite preserving the value-head parameters; this experiment
does not solve or hide that known handoff limitation.

Every practiced arm receives seven cohorts of eight complete or explicitly
capped games: 448 newly collected training games across eight arms. The first
seven scheduled cohorts cover all seven three/four-player seat roles once.
This short prefix does not cover every opponent-slot/seat combination of the
full 28-cohort schedule. Matched arms use the same board seeds, role schedule,
policy RNG seed and optimizer shuffle seeds. Divergent decisions can still
produce divergent subsequent games.

## Measurements and interpretation

Teaching curves are recorded at passes 0, 1, 4, 16 and 32; retention is measured
at updates 0, 1, 3 and 7. The same 28 development boards supply all eleven
constructed categories. The gate requires at least 90 percent correct in each
of five primary and three award-tie contrast categories. Fixed continuation
below this gate was declared in advance solely to diagnose retention; failing
it does not authorize extra passes or a favorable checkpoint selection.

The three nonterminal controls have no strategic correctness label. Their
action probabilities remain descriptive. A rejected short winning plan may
still allow a slower win; this examination measures bounded sufficient
winning decisions, not every optimal continuation. Constructed positions are
engine-valid but do not establish natural-game frequency or full-history
reachability. They often contain several private victory-point cards.

The old natural validation set provides a secondary ordinary-decision
agreement check. A 280-row ordinary training subset is a deliberately small
background sample, not full preservation of the original ordinary distribution.
Agreement with a teacher is also not game strength.

The final model in each arm is checked on four fresh boards per replicate,
both player counts, all candidate seats, against random and greedy opponents:
672 evaluation roles. Real winners, completed losses and action caps are
reported separately. Only eight fresh board clusters underlie a pooled
curriculum comparison. Rare wins in this sample cannot establish stronger
play. Legacy evaluation does not provide candidate victory-point totals, so
no VP improvement is inferred from these records.

Training board seeds begin at 4110000000, final-game seeds at 4120000000;
replicate strides and other seeds are recorded in the protocol and its
hash-bound experiment recipe. They are separate from the earlier natural
data, the 4010000000/4020000000/4030000000
curriculum splits, and the separate plumbing smoke seeds. No development or
reserved examination row enters an optimizer.

## Results

Completed October 16, 2026, Eastern time (October 17 UTC). The frozen main
comparison took 771.22 seconds, or 12 minutes 51 seconds. The separate smoke
took 68.33 seconds. The independent audit exited successfully after 201.91
seconds. No training allowance was extended and no model is promoted.

These percentages average the two paired shuffle seeds on the same 28
development boards. They do not represent 56 independent boards.

| Final condition | Primary macro accuracy | Natural validation ordinary flat-action agreement | Own tactical training-set accuracy |
|---|---:|---:|---:|
| Old natural lessons, taught only | 44.3% | 30.1% | 82.1% |
| Old natural lessons, PPO | 43.9% | 28.2% | 82.7% |
| Old natural lessons, PPO + replay | 45.0% | 31.9% | 98.9% |
| New stratified lessons, taught only | 46.4% | 31.3% | 46.1% |
| New stratified lessons, PPO | 46.8% | 30.1% | 43.2% |
| New stratified lessons, PPO + replay | 48.9% | 31.1% | 56.8% |

The original starting model's primary macro accuracy was 44.3%.
The old and new own-training-set columns refer to different questions and
cannot serve as a common quality ranking. They diagnose fitting: the old
repeated questions become almost perfectly memorized under replay, while the
new, harder questions are still poorly learned. The control draw covered
62 of the 63 available natural tactical rows.

| Development subject | Old taught | New taught | Old PPO | New PPO | Old replay | New replay |
|---|---:|---:|---:|---:|---:|---:|
| Winning settlement | 42.9% | 50.0% | 39.3% | 46.4% | 44.6% | 51.8% |
| Winning city | 96.4% | 92.9% | 96.4% | 98.2% | 94.6% | 98.2% |
| Winning road | 3.6% | 3.6% | 3.6% | 5.4% | 3.6% | 1.8% |
| Winning Knight | 64.3% | 64.3% | 64.3% | 64.3% | 64.3% | 71.4% |
| Winning Road Building plan | 14.3% | 21.4% | 16.1% | 19.6% | 17.9% | 21.4% |
| Road-tie trap: take winning Knight | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 14.3% |
| Army-tie trap: take winning road | 3.6% | 14.3% | 0.0% | 8.9% | 0.0% | 12.5% |
| Road Building trap: take winning Knight | 0.0% | 3.6% | 0.0% | 0.0% | 0.0% | 25.0% |

**Every taught and practiced model failed the per-subject teaching gate.**
An improving aggregate must not conceal the persistent road weakness.
The new taught models achieved only 46.4% and 45.7% on their own tactical
training rows. This places a bottleneck before PPO retention: the requested
lessons were not reliably acquired in the fixed teaching budget.

The new-minus-old primary macro differences were +2.14 percentage points
after teaching, +2.86 after PPO, and +3.93 after replay. Exploratory paired
whole-development-board 95% bootstrap intervals were respectively
[-0.71, 5.00], [0.00, 5.71], and [0.71, 7.50] points. They average paired
shuffle outcomes within each board before resampling the 28 boards. These
are unadjusted development diagnostics across several comparisons, not
confirmatory final-examination results or evidence of stronger game play.

The following are actual fresh-game wins/losses, pooled across the two
paired shuffle seeds. Each opponent column contains 56 roles per condition.
**All 672 games completed; there were zero action caps.**

| Condition | Greedy W/L | Random W/L |
|---|---:|---:|
| Old taught | 0 / 56 | 35 / 21 |
| Old PPO | 0 / 56 | 34 / 22 |
| Old replay | 0 / 56 | 36 / 20 |
| New taught | 0 / 56 | 30 / 26 |
| New PPO | 1 / 55 | 37 / 19 |
| New replay | 0 / 56 | 34 / 22 |

The one greedy win in new PPO occurred in replicate zero, three players,
seat zero, board seed 4120000002. Its +1.79-point
paired difference has a descriptive eight-board-cluster interval of
[0.00, 5.36] points and does not establish improvement. All-zero greedy
bootstrap contrasts for the other stages collapse to [0, 0]; that is a
limitation of resampling zero events, not proof of equal underlying strength.

Against random opponents the new-minus-old differences were -8.93 points
after teaching, +5.36 after PPO and -3.57 after replay. Their exploratory
intervals were [-19.64, -1.79], [-7.14, 23.21] and [-32.14, 25.00].
The taught condition's lower random-opponent score is a possible tradeoff
that requires checking, not a result to discard because a workbook score
improved. Later practice gives no consistent strength ordering.

Per-replicate macro accuracies, taught/PPO/replay, were:

- Old r0: 44.29 / 44.29 / 45.71%; old r1: 44.29 / 43.57 / 44.29%.
- New r0: 46.43 / 47.14 / 47.14%; new r1: 46.43 / 46.43 / 50.71%.

Raw per-subject probabilities, controls, learning curves, final roles and
checkpoints remain under run/. Full-precision pooled tables are in
summary-tables.json and stratum-table.json; verification and paired
intervals are in audit.json.

## What this supports next

Keep the broader curriculum and the separate per-subject gate. The former
narrower score missed severe road and award-tie weaknesses. Keep replay
available: it can fit the repeated old material and modestly helps several
new subjects. Neither the new trained weights nor this exact teaching
recipe is ready for promotion.

The next bounded experiment should be teaching-only: first ask whether the
unchanged model can fit a small balanced subset of its own verified lessons,
recording training loss, winning-action probability and accuracy separately
for every response type. Predeclare a finite step budget and inspect
optimization/gradient and legal-target behavior if a tiny set remains hard
to fit. Then test broader-board generalization and ordinary-play retention.
Only after reliable acquisition should critic handoff and longer PPO
retention receive more compute. This is a proposed next task, not an
additional run performed here.

The present result does not prove that the model lacks capacity, that longer
teaching would fail, or that the curriculum is ineffective. It distinguishes
an observed acquisition problem from a pure forgetting explanation. Since
this problem already occurs during supervised teaching, PPO's sparse reward
alone cannot explain that part of the failure. More complicated networks or
reward shaping would not isolate it.

## Verification, efficiency and rejected alternatives

The existing tactical, curriculum and PPO regression gates passed 110 tests.
A separate one-pass, one-cohort plumbing smoke comparison completed all six
conditions before the main run. Its outcomes are excluded from the experiment.
All original inputs are mounted read-only and checked by content hash.

The audit independently computed scalar masked action probabilities, checked
all checkpoint schemas and counters, teaching Adam/shuffle state, all role
and seed accounting, true win/loss/cap totals and paired whole-board
comparisons. It also reproduced the first full PPO cohort and update in
every practiced arm, including exact model, Adam, shuffle and replay-sampler
state, and replayed a bounded whole-board evaluation subset with invariants.
Verification re-executes fixed computations only; it does not add training
allowances or generate candidate models.

Audit totals: 92 distinct checkpoint/state hashes, 56 committed cohort metrics,
448 training games, 58,672 learner decision rows, 672 final roles,
eight exact first-cohort updates and 168 exact evaluation-role replays.
The latter checks include actual role records, full model/Adam/shuffle and
replay-sampler states; no new candidate checkpoint is saved by the audit.
All 69 application Python source hashes matched the frozen protocol. A
fresh container build, application lint, 108-file formatting check, compile
check and both offline-recipe checks passed. The 110 focused tests were
rerun; the unchanged frozen application had already passed its full suite
in the preceding curriculum task. Viewer code was unchanged.

Numeric lessons are loaded once, scoring uses the existing batch-256 path,
and collection keeps learner-seat rows only. One CPU Torch thread preserves
the previously tested deterministic small-model execution. Four CPU cores
and four GiB bound the network-isolated container; this is not a GPU workload.
No proof search, snapshots or diagnostics are added to production hot paths.

Across the actual run, collection and PPO-update times were approximately
96 and 39 seconds respectively; total main wall time was much larger because
it also includes teaching, grading, checkpoint I/O and the full-game
invariant-checked evaluations. Per-arm costs and actual optimizer-step
counts are retained in audit.json. Replay updates do additional work; these
arm times are descriptive and do not isolate replay overhead because game
lengths, minibatch counts and KL stopping can differ. There is no claimed
RL throughput gain from this experiment and no reason here to add GPU
infrastructure.

Equal pass counts on the original 4159 rows and new 280 rows were rejected
because they would compare different optimization budgets. Training on
constructed puzzles alone was rejected because it drops ordinary play.
Network changes, new rewards, critic-handoff changes and hyperparameter
search were excluded to keep this comparison interpretable. A new multi-hour
run and automatic model promotion were also excluded.

## Simple explanation

We give two copies of the same bot equally long lessons. One repeats the old
winning examples; the other sees the new workbook with roads, armies and
tricky award ties. Both also see the same examples of ordinary play.

Then each bot practices in two ways: normal games, or games with occasional
workbook reminders. We check whether the lessons were learned and remembered,
and whether normal decisions got worse. The game sample is a small check for
obvious problems, not proof that either bot beats strong players.

The new workbook produced a small score increase, but the bot still misses
most winning road moves and has not mastered many examples it was taught.
The practice reminders helped a little; they cannot preserve a lesson that
was never learned reliably. The next useful question is whether the existing
bot can thoroughly learn a small workbook before we give it more games or
a more complicated brain.
