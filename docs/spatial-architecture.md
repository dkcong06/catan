# Spatial action heads and independent actor/critic features

Status: implementation and all planned training/evaluation have completed under
the user's explicit deadline extension to October 17, 2026, 3 p.m. local
Eastern time (19:00 UTC). Independent auditing passed. No new model
has been promoted.

The user requested both action-specific heads and separate actor/critic
features, with transfer and ordinary-decision checks before longer game
training. The intended comparison budget was about three hours. The original
reporting target was October 17, 2026, 9–10 a.m. local Eastern time (EDT).
After interruption, the user explicitly extended the deadline to 3 p.m.
The execution history below preserves that distinction.

## Execution history

### Interruption and authorized continuation

The first worker committed 14 complete cases and 142 of 512 passes for the
third graph-head seed. Its next recorded boundary was after its absolute
deadline, so it stopped rather than extending the experiment. The original
9–10 a.m. reporting target was missed. Recorded active work was 3,224.393
seconds; wall-clock elapsed time was much larger. This is consistent with a
suspension or interruption, but the exact cause is unconfirmed.

The user then explicitly requested continuation until 3 p.m. Eastern.
The old protocol, state, launcher, logs and partial model/Adam/shuffle cursor
are preserved under the experiment's expired-deadline directory. A
deadline-amendment receipt links the original and amended protocol hashes.
The resumed worker uses the same frozen image, unchanged experiment recipe,
data, initializations, shuffles, final-test seeds and pass counts.
The original 10,800-second total active-work allowance and already charged
3,224.393 seconds are retained. The wall-clock deadline is now 19:00 UTC.
This is an explicit human-authorized continuation, not an unreported restart
or a fresh training allowance.

## Why this changes more than the earlier graph experiment

The original actor takes a long list of board features and produces 254
action scores. Each road location has its own final output weights. Learning
that a road at one edge completes an award therefore does not directly reuse
the same output rule at a different edge.

The previous graph prototype processed board connections, then flattened
its embeddings into another location-specific output matrix. That was a
useful encoder comparison, but did not test shared candidate scoring.

The new spatial heads apply the same learned function to every candidate
road, settlement, city or robber tile, using that location's features and
game context. The graph-and-heads design also pools its global board context
without depending on node numbering. Relabeling the graph and its relations
must relabel candidate scores consistently and preserve the value prediction.
Actual engine IDs remain unchanged.

This tests a credible explanation for poor transfer; it does not assume that
architecture is the only problem or promise better game wins.

## What is implemented

The opt-in SpatialActorCritic uses model schema 5, the unchanged 1505-float
observation schema 2, and the existing 254-action catalog. Existing models
and checkpoints remain readable. New checkpoints explicitly store which
architecture produced them and validate their fixed relation buffers.

Four variants separate two design choices:

- dense_flat: dense actor and dense critic, with independent learned features.
- dense_heads: dense global features plus shared local candidate scorers,
  again with an independent critic.
- graph_flat: graph features with an ordered, location-specific flat readout.
- graph_heads: graph features, pooled global context and shared spatial scorers.

The graph uses fixed tile–vertex and vertex–edge relations, local public
features, and six simultaneous residual message rounds. Messages in a round
read the previous round, avoiding order-dependent partial updates. Actor and
critic have different learned projections, message layers and context layers.
Only fixed geometry relations are shared.

The dense-heads variant receives fixed one-hop neighborhood features for
its local scorers. Its dense global context still depends on board ordering;
it is not claimed fully permutation-equivariant. The graph-flat variant is
also intentionally ordered. The full equivariance claim applies to graph_heads.

Roads, settlements, cities and robber locations have separate shared scoring
heads. Bank trades, turn actions, victim choices and development-card choices
retain small global heads. Complete discards retain the existing conditional
five-resource decoder and joint likelihood.

All legal scores enter one globally normalized action distribution. These
are multiple specialized heads, not a two-stage action-type/parameter policy.
Keeping one joint distribution preserves the existing PPO probability ratio
and avoids introducing a decoder change at the same time.

Independent features remove direct actor/critic representation interference.
Existing PPO still clips the combined gradient norm, so optimizer scaling can
couple their update magnitudes; feature separation does not imply completely
independent optimization.

## Efficiency choices and checks

The first layer of each spatial scorer is factored into a location term and
a game-context term. The context is computed once per batch row rather than
copied into every candidate. An independent concatenation-based equation
checks matching outputs and gradients.

Actor-only teaching explicitly skips the unused critic tower. Value-only
evaluation skips the actor and action heads. The old shared models retain
their fused forward and unchanged default results. Full policy collection
still computes the real actor probabilities and critic values.

Geometry tables are constructed once per model and reused. Dense-flat models
do not carry unused graph buffers. No dynamic graph objects, graph-library
dependency, state cache, hidden opponent information or engine change is added.

The controlled study includes a fresh current-size shared model and a larger
shared model, alongside the four new variants. The larger shared control and
four new designs target the same parameter count, within 0.2%; their feature
widths differ to achieve that. This is an architectural allocation comparison,
not a claim that widths and every individual tensor are identical.

## Teaching and validation design

Fresh constructed data cover 56 training boards, 28 development boards and
28 final examination boards, with whole-layout separation and every learner
seat for both player counts. All eight positive/tie questions from each
training board are included: 448 tactical examples. This guarantees that
every available matched pair is taught.

Another 448 ordinary examples are mixed into teaching from the beginning.
Ordinary development and final checks each use 560 examples from separate
newly generated whole-game groups. Sixteen natural games are generated per
split. Labels are legal corrected-teacher decisions, not claims of expert
optimality. Zero-win synthetic controls remain unscored and are never negative
strategic labels.

The resulting 896-row teaching mixture, its local shuffle recipe and targets
are common to all designs. Three independent initialization seeds were used.
Parameter matching, data exposure, elapsed costs, category scores and paired
whole-board outcomes are all reported separately.

The fixed teacher recipe uses Adam with learning rate 0.0001, epsilon 0.00001,
fused updates, minibatches of 128, one local reshuffle per pass and gradient
norm clipping at 0.5. Seven minibatches cover each full 896-row pass.
Tactical and ordinary examples have equal total loss weight; ordinary examples
are also balanced by phase. No extra entropy or intermediate-VP reward was
added. Teacher targets accept any verified winning move, rather than forcing
one arbitrary winning-action label.

| Purpose | Seed family |
| --- | --- |
| Synthetic train / development / reserved examination | 4280000000–4280000055 / 4281000000–4281000027 / 4282000000–4282000027 |
| Natural teacher games, 16 per split | 4285000000–4285000015 / 4285100000–4285100015 / 4285200000–4285200015 |
| Final complete games | 4283000000–4283000007, all seats/player counts/opponents |
| Primary initializations / shuffles | 4262000000–4262000002 / 4262000100–4262000102 |
| Training-only cost profile, model / shuffle | 4261000000 / 4261000001 |
| Smoke initialization / games | 4289500000 / 4289501000 |

All primary models within one replicate receive the same shuffled row order.
Replicate order is normal, reversed, then rotated, reducing a simple
architecture-versus-run-order confound. Profile and smoke weights are discarded.
These controls do not guarantee that this one learning rate or six-round,
24-channel graph is optimal for every architecture; they make this finite
comparison inspectable without tuning on final results.

A training-only timing profile fixes the common pass allowance using a
predeclared cost rule. Profile weights are discarded. Development/final scores
do not choose a larger allowance, and the reserved final data are not scored
until the recipe and candidate-selection rules are frozen.

Longer game training requires reliable transfer in every scored scenario,
complete matched-pair performance and acceptable ordinary behavior. A perfect
training-set score alone cannot pass that gate.

## Cleanup and documentation boundaries

### Timing decisions fixed before primary scoring

An isolated training-only profile selected 512 complete passes per design and
replicate: 3,584 optimizer steps per case and 64,512 across the 18 cases.
The predeclared rule chose the largest listed allowance predicted to fit within
110 minutes, leaving 70 minutes for evaluation and overhead. Predicted teaching
time was 3,611 seconds. This is an estimate, not a completed-run measurement.

| Design | Hidden width | Parameters | Median seconds per teaching pass |
| --- | ---: | ---: | ---: |
| Original shared features, small | 128 | 244,955 | 0.0860 |
| Original shared features, matched | 226 | 454,283 | 0.1311 |
| Independent dense, flat outputs | 128 | 454,235 | 0.0841 |
| Independent dense, spatial heads | 129 | 454,124 | 0.2457 |
| Independent graph, flat outputs | 53 | 454,892 | 0.8223 |
| Independent graph, spatial heads | 301 | 453,798 | 0.9817 |

The profile includes complete actor-teaching passes with backward propagation,
Adam and shuffling. It does not measure gameplay throughput or GPU performance.
The five larger designs are within 0.2% of the reference parameter count.

A fixed-neighbor gather alternative produced matching losses and gradients but
made graph-flat passes 20.4% slower and graph-head passes 16.2% slower than small
dense incidence-matrix products. Dense products are retained. The discarded
prototype stays outside application imports as a reproducibility benchmark.

The spatial scorer factors its first layer into one global-context projection
and one projection per local candidate. Its outputs and gradients match the
concatenated formulation; it avoids copying and re-projecting global context
at every road or building site. This is a structural work reduction; no
unsupported end-to-end speed percentage is assigned to it.

Evaluation can explicitly request actor-only inference. It then records missing
critic values and a distinct policy tag, so these records cannot accidentally
enter PPO. Normal training retains real critic predictions. Regression checks
compare actions, joint discard probabilities and policy/game random streams.

Legacy readers, baseline models and comparison entry points remain in use
for saved checkpoints and controls, so they are not deleted merely because
the new design exists. Cleanup removes demonstrated dead work or verified
task-created temporary helpers after their evidence is saved.

The engine, legal-action rules, resource privacy, red-token separation, ports,
manual discards and immutable geometry ID ordering remain unchanged.

## Measured inference and memory costs

These are seven-repeat medians in the same frozen CPU image, float32 and one
Torch thread, measured sequentially after training and auditing. Each design
uses its replicate-zero final checkpoint and the same training observations.
Times are milliseconds per complete network call at the stated batch size.

| Design | Actor, batch 1 | Actor, batch 8 | Actor, batch 128 | Actor + critic, batch 8 | Peak process MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared small | 0.13 | 0.25 | 1.72 | 0.27 | 333.57 |
| Shared matched | 0.17 | 0.40 | 3.39 | 0.42 | 335.68 |
| Dense flat | 0.12 | 0.30 | 1.67 | 0.55 | 335.50 |
| Dense heads | 0.83 | 1.41 | 12.38 | 1.77 | 342.64 |
| Graph flat | 2.17 | 4.57 | 44.03 | 9.39 | 345.90 |
| Graph heads | 2.70 | 5.18 | 43.58 | 10.30 | 347.07 |

For graph heads, skipping the unused critic reduced this batch-eight forward
from 10.30 to 5.18 ms. At batch 128, its actor cost was about 0.340 ms per row,
versus 2.70 ms for a one-row call. Batching amortizes substantial overhead,
but this does not establish an optimal collector batch size.

The five matched networks have approximately 1.73–1.74 MiB of parameter
storage, versus 0.93 MiB for the small shared model. Fixed geometry/code buffers
are 45,044 bytes for spatial/graph variants and 260 bytes for dense-flat/shared
variants. The whole-process RSS figures include Python/Torch imports,
checkpoint construction and inference scratch; they are not activation-only,
training-peak memory or GPU VRAM measurements.

These timings exclude observation encoding, legal masks, softmax/action
sampling, conditional discards, environment steps and backward propagation.
The earlier teaching-pass table measures a different workload. Graph heads
cost roughly 11.7 times the dense-flat teaching-pass time in that isolated
profile, so the transfer benefit has a real compute price.
No GPU, compiler, worker-count or end-to-end collector tuning result is claimed.
## Completed and independently verified comparison

All eighteen final models completed the same 512 teaching passes and 3,584
optimizer updates: 64,512 teaching updates in total. The primary job completed
2,128 complete-game evaluation roles, 1,221,792 engine actions, 601 actual
candidate wins and 1,527 actual candidate losses, with zero action cutoffs.
Recorded primary work, including collection, checkpointing, scoring and final
games, was 4,576.176 seconds (76.27 minutes), excluding independent auditing.
It is not a measure of uninterrupted wall-clock duration across the suspension.

The following tables are generated from retained raw files. Independent
checkpoint, data, likelihood, resume, game-accounting and statistical checks
passed; their scope is detailed in the verification section.

| Fresh design | Taught questions correct / 1,344 | Reserved winning questions correct / 672 | Complete reserved contrast pairs / 84 | Ordinary loss |
| --- | ---: | ---: | ---: | ---: |
| Shared features, small | 1,344 | 418 (62.20%) | 33 | 5.035 |
| Shared features, parameter matched | 1,344 | 429 (63.84%) | 36 | 5.131 |
| Independent dense, flat outputs | 1,344 | 420 (62.50%) | 31 | 5.047 |
| Independent dense, spatial heads | 1,132 | 459 (68.30%) | 27 | 2.268 |
| Independent graph, flat outputs | 1,078 | 357 (53.13%) | 16 | 4.839 |
| Independent graph, spatial heads | 1,297 | 632 (94.05%) | 75 | 2.359 |

Each replicate saw the same 448 tactical teaching rows and 448 ordinary rows.
The repeated final questions are on the same 28 reserved boards for every
replicate; they are not 84 independently sampled board layouts. Whole-board
statistics must keep those correlations together.

This is a substantial difference in transfer on the constructed test. Dense
models could memorize every taught winning question while missing many new
ones. A graph encoder with an ordered flat output also struggled. The graph
encoder combined with reusable local scorers transferred much better. The
experiment supports that combined design on this task; it does not show that
every dense network is incapable of learning Catan or that graph encoding alone
solves the problem.

The graph-head final counts were 216/224, 204/224 and 212/224 across the three
seeds. Their complete contrast-pair counts were 26/28, 23/28 and 26/28.
Those pairs deliberately require different decisions in similar situations.
Solving both is more informative than selecting a familiar action everywhere.
The old trained reference scored 57/224 with zero complete contrast pairs.
That gives practical context, but its training history differs; the fresh
parameter-matched designs are the appropriate architecture controls.

### What still goes wrong

| Reserved scenario | Independent dense flat / 84 | Graph heads / 84 |
| --- | ---: | ---: |
| Winning settlement | 21 | 84 |
| Winning city | 69 | 84 |
| Winning Longest Road move | 12 | 67 |
| Winning Largest Army move | 84 | 83 |
| Winning Road Building sequence | 52 | 70 |
| Longest Road tie contrast | 84 | 80 |
| Largest Army tie contrast | 25 | 80 |
| Road Building tie contrast | 73 | 84 |

The graph-head model still missed 17 of 84 Longest Road wins and 14 of 84
Road Building wins. Six local message rounds and a pooled global summary are
learned approximations; they do not execute the exact edge-trail rule.
This is a plausible remaining representation/learning limitation, not a proven
causal explanation for each mistake. Reconstructed decisions are needed to
separate topology errors, award/tie reasoning and learning confidence.

No design passed the predeclared development gate in all three replicates.
The gate required at least 90% in every scenario and at least 90% complete
contrast pairs, plus ordinary-decision checks. A high overall average could
not compensate for a weak road category. Consequently no candidate was
selected, no conditional PPO practice ran, no critic calibration was applied,
and no new model became the project default. These are deliberate gate results,
not missing PPO updates hidden in the reported teaching counters.

### Ordinary choices and preservation

Ordinary final checks use 560 separate natural-game teacher examples, including
21 complete discard vectors. Their loss includes all five conditional resource
choices for a discard. Lower loss means more probability on the complete
teacher decision; exact flat-action agreement measures a different property.

Graph heads had mean ordinary loss 2.359 and about 48% flat agreement. The
existing trained reference had loss 3.550 and about 23% agreement with this
teacher. These comparisons measure teacher agreement, not strategic optimality.
The teacher is a corrected heuristic, not professional Catan play.

The new networks start fresh, so this is not a demonstration that an original
trained policy's exact behavior survived migration. The ordinary gate is a
behavior-quality reference check. Separate actor/critic features did preserve
their initially fixed critic tensors and predictions during actor-only
teaching; that narrower property is checked directly.

### Complete games

| Fresh design | Greedy wins / 168 | Random wins / 168 |
| --- | ---: | ---: |
| Shared features, small | 1 | 83 |
| Shared features, parameter matched | 0 | 71 |
| Independent dense, flat outputs | 0 | 78 |
| Independent dense, spatial heads | 1 | 86 |
| Independent graph, flat outputs | 1 | 88 |
| Independent graph, spatial heads | 5 | 139 |

The old trained reference won 0/56 against greedy and 48/56 against random.
It has a different training history and is a practical reference, not a fresh
architecture control. Graph-head greedy wins were 1, 3 and 1 by replicate;
random wins were 41, 49 and 49. Five greedy wins are rare events on only eight
evaluation board seeds. They do not establish robust playing strength.
Mean own VP against greedy was about 3.90 for graph heads and 3.96 for the
old reference, so the rare wins do not imply a clear average economic gain.

Graph heads' 139/168 random wins are a useful contrast with fresh dense flat's
78/168, while the trained original remains strong against random. Winning the
constructed questions does not teach the entire economic path from setup to
ten VP. Initial placement, production, trading, development-card timing and
multi-turn planning remain important unproven skills.

Final games use every seat in both three- and four-player Catan against each
fixed reference opponent. Scores reported as candidate VP are the candidate's
own final score, not the winner's score and not a replacement reward. All
engine rewards and saved PPO configurations retain the terminal-win objective.
Supervised teaching uses winning-set likelihood, rather than additional
intermediate rewards.

### Paired statistical comparisons

The primary contrasts are independent dense versus parameter-matched shared,
dense heads versus dense flat, graph flat versus dense flat, graph heads versus
graph flat, and graph heads versus dense heads. The statistics resample whole
boards, keeping all questions, seats and trained-replicate results for a board
together. There are 28 independent examination layouts for tactical comparisons
and eight for full-game comparisons.

The audit uses 20,000 bootstrap draws with a fixed local generator, reports
each replicate and the average across replicates, and gives 95% intervals
plus 99% intervals for the five predeclared primary contrasts. That adjustment
is for the five contrasts within an endpoint; it is not a universal correction
over every table, category, opponent and secondary reference comparison.
Original-policy comparisons are secondary.

These intervals condition on the three trained models. They do not estimate
all possible training seeds. Rare wins and only eight game-board clusters
also make the strength intervals fragile: an interval collapsing to zero
when both models had zero wins does not prove equal underlying ability.
The verified tactical contrasts, in percentage points, are:

| Candidate minus control | Difference | 95% interval | Adjusted 99% interval |
| --- | ---: | ---: | ---: |
| Dense flat minus matched shared | −1.34 | [−2.98, +0.30] | [−3.42, +0.89] |
| Dense heads minus dense flat | +5.80 | [+2.08, +9.67] | [+0.89, +11.01] |
| Graph flat minus dense flat | −9.38 | [−12.95, −5.80] | [−13.99, −4.61] |
| Graph heads minus graph flat | +40.92 | [+36.61, +45.24] | [+35.27, +46.58] |
| Graph heads minus dense heads | +25.74 | [+21.58, +29.91] | [+20.39, +31.25] |

Thus the combined graph-and-head design has a clear transfer advantage on
this reserved constructed benchmark under the fixed recipe. Separation alone
has no established tactical advantage over the matched shared control here.

The corresponding game win-rate contrasts show why that conclusion must
remain separate from strong-opponent performance:

| Candidate minus control | Greedy difference; adjusted 99% interval, pp | Random difference; adjusted 99% interval, pp |
| --- | ---: | ---: |
| Dense flat minus matched shared | 0.00; [0.00, 0.00] | +4.17; [−8.93, +17.86] |
| Dense heads minus dense flat | +0.60; [0.00, +2.38] | +4.76; [−26.79, +36.31] |
| Graph flat minus dense flat | +0.60; [0.00, +2.38] | +5.95; [−23.21, +33.93] |
| Graph heads minus graph flat | +2.38; [+0.60, +4.17] | +30.36; [+22.02, +38.69] |
| Graph heads minus dense heads | +2.38; [−1.19, +5.95] | +31.55; [+17.26, +46.43] |

Some greedy bootstrap contrasts have positive lower bounds, including graph
heads versus graph flat. That conditional signal must not be hidden. However,
there are only five graph-head wins, eight board clusters, and the
graph-head/dense-head interval includes zero. This is a possible gain to
replicate, not reliable evidence that the stronger-opponent problem is solved.

Graph heads versus dense heads against random is much clearer in this sample:
the 95% interval is [+20.24, +42.86] pp. Against the old trained reference,
graph heads' random difference is −2.98 pp, with a secondary 95% interval
[−17.86, +11.31]. That does not establish equivalence to the old model.
Against greedy, the graph-head/dense-head own-VP difference is −0.012 VP,
95% interval [−0.363, +0.333], so rare wins do not imply a clear average
economic improvement.

## Interpretation limits and next steps

Parameter matching changes hidden widths and allocation between actor and
critic. Graph heads also change the graph readout from ordered flattening to
pooled context. Thus the graph-flat/graph-head comparison includes multiple
coordinated design choices; it does not isolate a single final layer.
The small shared control gives an additional width reference.

There is no critic loss during this comparison's teaching stage. It verifies
feature isolation and transfer, not whether separation prevents critic
interference during PPO. Combined PPO gradient-norm clipping also remains
shared. Full RL training would need separately validated value calibration and
retention checks before a longer run.

The constructed factory covers a deliberately narrow family of winning and
tie situations. Unscored seven-to-nine controls do not label every other
decision as strategically wrong. Twenty-eight examination layouts and three
initializations are useful evidence, not coverage of all Catan strategies.
There is no professional-play dataset, human matchup, self-play league,
negotiated-trade system, search planner or GPU optimization added here.

The next useful steps are to keep graph heads as the opt-in research direction,
inspect its remaining road/award mistakes with the existing game viewer, and
expand varied paired lessons and natural ordinary play. Then repeat the
untouched-board gate and a larger fixed-opponent benchmark. Only after those
checks pass should actor-frozen critic calibration and a short retention-tested
PPO run proceed. More layers or a longer blind training run are not supported
as the immediate answer.

## Plain-language explanation

The old style could learn that a particular numbered road was a good answer
on a training board. That did not mean it recognized the same useful road
pattern somewhere else. The new graph reads which places connect, and one
shared road scorer applies the same learned rule at every road location.

That change helped it answer new winning-move questions much more often.
Keeping the value predictor separate also stops these teaching lessons from
changing that predictor's learned features. The code skips that predictor when
the task only asks for a move.

The bot still makes road mistakes, and recognizing an immediate win is only
one part of playing a full game well. We have a promising, tested architecture
direction rather than a finished strong Catan player. The strict gate correctly
kept the new model from automatically replacing the existing one.

## Verification, cleanup and reproducibility

The final learning image passed all 1,209 Python tests, including 35 new spatial
cases. They check the four variants, gradient separation, exact checkpoint/PPO
continuation, joint discard likelihood, default CPU/float32 ownership, legacy
compatibility, actor/value-only paths and full graph-head relabeling behavior.
The factored head equation has an independent output/gradient equivalence test.
The engine/collector still import without Torch.

The independent completed audit verified:

- All 162 initial, milestone, final and cursor checkpoint files, schemas,
  finite weights/moments, stored recipes, counters and model identities.
  Fresh PPO wrappers intentionally have zero PPO updates; the separately saved
  teaching states retain the actual Adam/shuffle history.
- 4,032 exact teaching replay updates across the eighteen models, plus 798
  exact replay updates from the archived interrupted 142-pass state to the
  retained 256-pass state. Model weights, Adam and local shuffle RNG match
  bit for bit. No new candidate training was added by these audit replays.
- Regeneration of 462 constructed positions, 48 complete natural teacher games,
  all 3,135 stored natural-source rows and their episode fingerprints.
  A separate full check confirms 168 distinct actual board layouts/seeds across
  synthetic teaching/development/examination, ordinary games and final games.
- Independent development and final ordinary likelihood accounting for
  21,280 row evaluations, including 969 complete discard vectors, across
  eighteen new models and the reference.
- All 2,128 final roles, 1,221,792 actions, true winners/losses, zero caps and
  candidate VP; checkpoint-bound evaluation cursors; per-replicate and pooled
  whole-board statistics. Thirty-two matched roles were replayed with
  per-action engine invariants, identical final complete state and engine/all
  policy RNG fingerprints, and unchanged model/global Torch RNG.

The game check establishes exact replay fingerprints and invariant-valid paths;
it is not a claim that an independent scalar sampler checked every action.
One additional eight-role smoke repeat validated the corrected game factory.

Verifier issues were corrected without modifying the frozen application or
experiment recipe: sparse discard layers do not receive Adam updates in every
minibatch, the constructed training factory requires 28-board cycles, and the
plain CatanEnv is used directly rather than an economic factory's observer
method. Failed verifier logs are retained; the final complete audit passed.

All 112 frozen Python source files still match the image, as do all three
tracked prior artifacts, including the original checkpoint. The source change is six
existing learning modules plus learning/spatial.py and tests/test_spatial.py.
Engine and rl sources are unchanged. Lint, 112-file formatting and compilation
pass; Git whitespace checking passes with pre-existing LF/CRLF notices only.

Temporary verification/cost/report helpers are archived with verified entry
hashes before removal from the output directory. The experiment recipe,
every trained checkpoint, the expired-deadline snapshot, raw datasets,
scores, logs and the frozen image are retained. Older architecture readers
are still required to open earlier checkpoints, so they remain. No audit
or dashboard code is added to the normal RL action/update path.

Primary artifacts:

- [Protocol](../output/spatial-architecture-20261017/protocol.json) and
  [experiment recipe](../output/spatial-architecture-20261017/experiment.py).
- [Raw comparison](../output/spatial-architecture-20261017/run/comparison.json)
  and [summary tables](../output/spatial-architecture-20261017/summary-tables.json).
- [Independent audit](../output/spatial-architecture-20261017/audit.json),
  [layout separation](../output/spatial-architecture-20261017/layout-separation.json)
  and [source preservation](../output/spatial-architecture-20261017/preservation.json).
- [Measured costs](../output/spatial-architecture-20261017/performance-summary.json)
  and [deadline amendment](../output/spatial-architecture-20261017/deadline-amendment.json).
- [Verification recipes archive](../output/spatial-architecture-20261017/verification-recipes.zip)
  and [cleanup receipt](../output/spatial-architecture-20261017/cleanup.json).
