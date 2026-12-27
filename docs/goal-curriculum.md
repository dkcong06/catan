# Goal-consistent teaching and ordinary development comparison

Status: comparison and independent verification complete; results and limits are documented below.

## What this experiment changes

The previous inspection found that a rejected first move could still lead to a
win later in the same turn. It also found missing successor lessons and a large
difference between late-game tactical teaching and ordinary resource-to-building
play. This experiment keeps the model architecture fixed while testing those
teaching choices.

1. **Measure the goal.** Play a complete candidate turn from each controlled
   position. Record a real engine win, ending the turn without winning, and a
   32-action diagnostic cap separately. Record actions to a win. Policies see
   the ordinary observation and their own resource hand; privileged fixtures
   and certificate witnesses are never policy inputs.
2. **Teach connected decisions.** A new positive-certificate format includes
   legal paid/free road alternatives and visited winning successor states.
   Search is restricted to deterministic builds/cards, three actions and 4,096
   branches per root. Every positive has a replayable witness. This is not an
   exhaustive strategic classification: trades, longer routes and chance can
   make an unlisted choice successful.
3. **Broaden ordinary development.** Keep complete natural-game provenance and
   select a fixed number of ordinary rows from 64 fresh games instead of 16.
   Spread selected MAIN decisions across teacher action families and own-score
   bands; retain other phases and complete five-resource discard labels.
   Separately test giving MAIN 60% of ordinary loss mass.
4. **Compare before more PPO.** Three paired initialization/shuffle seeds,
   graph-head candidate and dense-head controls, equal row/pass/update budgets,
   fresh development/final boards and final checkpoints as primary results.

## Planned controlled arms

| Arm | Architecture | Tactical rows | Ordinary rows | Ordinary weighting |
|---|---|---|---|---|
| graph_legacy | graph_heads | old positive scope; repeated root control | 16-game source | equal phase mass |
| graph_connected | graph_heads | expanded roots + connected successors | same 16-game selection | equal phase mass |
| graph_broader | graph_heads | same connected set | 64-game source, controlled coverage | equal phase mass |
| graph_main | graph_heads | same connected set | same broader selection | MAIN 60%, other phases share 40% |
| dense_legacy | dense_heads | same legacy control | same 16-game selection | equal phase mass |
| dense_main | dense_heads | same connected set | same broader selection | MAIN 60%, other phases share 40% |

Each mixture has 768 tactical and 768 ordinary rows. The legacy control repeats
320 of its 448 root questions to match the new set's row/update budget; the
connected set keeps all 448 roots and replaces those repetitions with 320 unique
successor decisions. This compares a teaching recipe, not the isolated effect of
a label expansion independent of successor coverage.

Tactical/ordinary loss mass remains 50/50. Legacy ordinary weighting gives each
observed phase equal mass. The opt-in MAIN treatment changes only that allocation;
the same broader data, initialization, shuffle, model, optimizer and update count
are retained. Remaining phases retain positive mass and are checked separately.

## Runtime and fairness

The follow-up has a 150-minute ceiling beginning 2026-10-18T02:13:22Z, with compute
stopping by 04:23:22Z and a reporting/audit target of 04:43:22Z. The provisional
finite allowance is 128 passes, 128-row minibatches, learning rate 0.0001, Adam
epsilon 0.00001 and gradient clipping 0.5. A training-only isolated profile must
confirm that allowance fits before protocol freeze and any development/final
scores are inspected. There is no automatic extension, promotion or tuning from
the final exam.

Graph_heads width 301 and dense_heads width 129 preserve the earlier parameter
matched controls. Their feature allocation differs; cross-architecture results
do not isolate one architectural mechanism. All learning is actor-only imitation;
the independent critic must remain bitwise unchanged. Teaching checkpoints retain
actual Adam moments, shuffle RNG and pass/update counters. Standard model-reader
checkpoints deliberately have zero PPO updates; that is not the teaching counter.

## Reserved information and endpoints

Train: 56 constructed board groups and 64 complete source games. Development:
seven constructed board groups and 16 separate ordinary games. Final: 14
constructed board groups, 16 separate ordinary games and 16 complete-game board
seeds, with every 3/4-player candidate seat against random and greedy opponents.
Actual initial board layouts are checked against the earlier exposed 168 spatial
layouts and 64 road-benchmark layouts and against one another.

Primary planned contrasts are the three adjacent graph curriculum changes on
complete-turn success. Bootstrap whole boards, keeping all roles and stochastic
trials from a board together and pairing all three fitted seeds. Report 95% and
Bonferroni-adjusted 98.3333% intervals across these three contrasts. Report each
replicate as well; three fitted seeds do not establish a population distribution
over all possible training seeds. Dense controls and game win/VP results are
secondary descriptive outcomes, with honest rare-win uncertainty.

For prospective PPO eligibility, every development category in every replicate
must achieve at least 90% argmax and 85% stochastic complete-turn wins. Every
ordinary phase's mean joint negative log likelihood must remain within 20% plus
0.05 nats of its matched legacy control, and discard joint NLL may rise by at most
0.1 nats. All three replicates must pass. This teaching-only comparison does not
silently launch PPO even if an arm qualifies: qualification is a documented
handoff decision, with actor-frozen critic calibration required before later PPO.

## Engineering and cleanup boundaries

The branch search, full-turn inspection and dataset construction live in optional
offline scripts. They add no work to normal engine steps, encoding, collectors
or neural inference. No geometry, legal actions, observations, hidden-information
rules, reward, network capacity or default loss weighting changes.

Cleanup preserves all historical readers, raw results and trained weights.
Only verified task-created temporary helpers/caches/locks and exited owned
containers may be removed after their recipes/logs/receipts are retained.

## Preflight and implementation evidence

The final frozen application image is
sha256:1951f18c487b45c55463037a2b58033d113cc09fcdb8178cdabe2ffe64907449.
All 1,218 Python tests passed in 384.08 seconds; lint, formatting of 117 Python
files, compilation and Git whitespace checks passed. Focused tests include the
previous alternative paid-road win, explicit turn-end versus cap semantics,
roll-seven and full manual discards, complete sparse discard concatenation,
positive-witness reconstruction and invalid-weight rejection before mutation.
An exact-resume smoke check reproduced model tensors, Adam moments and local
shuffle state. The original checkpoint hash remains unchanged.

The independent pre-training data check replayed 13,235 witness actions for all
768 selected positive teaching rows. It checked 126 legacy witness-prefix
occurrences and independently enumerated complete bounded targets on twelve
root questions. The final selection includes 144 mandatory unique witness
successors, with the remaining 176 successor slots filled by deterministic hash
priority. A preliminary selection without mandatory closure was retained as
superseded preflight data; no models were fitted to it.

The training source tree contains 302,851 visited branches, 3,372 additional
positive root actions and 20,974 distinct candidate successor observations. The
320 selected successors cover a bounded subset; this is not complete training
coverage of every alternative route. Each retained positive has an executable
witness. Broadening labels is an existence proof, not evidence that an untrained
policy already knows the continuation.

The isolated training-only profile measured 1.7277 seconds per graph pass and
0.4287 seconds per dense pass, at 1,536 rows and twelve optimizer minibatches per
pass. Parameter counts remain 453,798 and 454,124 respectively. These are actor
teaching measurements, not PPO or complete-game throughput. The fixed allowance
remains 128 passes: 1,536 updates per candidate and 27,648 across eighteen fits.
Runtime also includes transactional checkpoint writes and development/final
inspection, so isolated pass timings are not the full experiment duration.

## Results: what improved, what did not

All eighteen candidates completed their prescribed 128 teaching passes. All
final checkpoints were evaluated; no candidate was chosen from a favorable
intermediate checkpoint. There were 27,648 candidate teaching updates,
4,032 complete-game roles and 10,080 final constructed-turn trials. The games
contained 2,284,108 engine actions, 1,176 candidate wins and 2,856 losses.
There were no complete-game or final-turn action caps.

These are fresh, matched teaching fits. They are not additional PPO updates to
the older graph bot or the original u350 model. The new allowance is shorter
than the earlier 512-pass architecture experiment; compare the matched arms
here, rather than treating absolute scores across those experiments as a
learning curve.

### Complete-turn goal performance

The stochastic column uses four policy trials per question: 1,344 trials per
arm, pooled over three fitted seeds. The argmax column uses one deterministic
trial per question: 336 per arm. Questions are deliberately constructed
eight/nine-point opportunities, not randomly sampled complete-game positions.

| Curriculum | Stochastic actual wins | Argmax actual wins | Mean actions on stochastic wins |
|---|---:|---:|---:|
| Graph legacy | 1,187/1,344 = 88.32% | 325/336 = 96.73% | 1.418 |
| Graph connected | 1,329/1,344 = 98.88% | 334/336 = 99.40% | 1.894 |
| Graph broader | 1,333/1,344 = 99.18% | 334/336 = 99.40% | 1.842 |
| Graph MAIN-heavy | 1,333/1,344 = 99.18% | 335/336 = 99.70% | 1.830 |
| Dense legacy | 1,108/1,344 = 82.44% | 293/336 = 87.20% | 1.619 |
| Dense revised | 1,342/1,344 = 99.85% | 336/336 = 100.00% | 1.914 |

The primary graph contrasts use 20,000 whole-board bootstrap draws. Keep every
role, category and policy trial from a board together, and pair the same three
fitted seeds. The adjusted intervals cover the three predeclared turn contrasts.

| Graph change | Change in stochastic goal wins | 95% interval, percentage points | Adjusted 98.3333% interval |
|---|---:|---:|---:|
| Connected minus legacy | +10.57 percentage points | +8.48 to +12.87 | +8.04 to +13.32 |
| Broader minus connected | +0.30 percentage points | -0.15 to +0.74 | -0.22 to +0.82 |
| MAIN-heavy minus broader | 0.00 percentage points | -0.67 to +0.67 | -0.82 to +0.89 |

The first change improves this particular goal test consistently across all
three fitted seeds. The later changes add no clear goal advantage. The dense
revised control also improves strongly, by 17.41 percentage points over its
legacy control, although it combines all curriculum changes and cannot
attribute that effect to one of them. The revised graph and dense controls do
not establish a useful architecture advantage on this goal test.

The confidence intervals describe board variation conditional on these three
fitted seeds and this constructed test distribution. They do not establish
general playing strength or uncertainty over every possible training seed.

### Actual complete games

Each arm played 336 roles against greedy and another 336 against random. Those
roles come from sixteen boards, all three/four-player candidate seats and all
three fitted seeds. Candidate victory points are the candidate's actual final
score; they are not reward shaping, a substitute winner, or peak score.

| Curriculum | Greedy wins | Mean final VP vs greedy | Random wins |
|---|---:|---:|---:|
| Graph legacy | 3/336 = 0.89% | 3.22 | 204/336 = 60.71% |
| Graph connected | 3/336 = 0.89% | 3.35 | 210/336 = 62.50% |
| Graph broader | 1/336 = 0.30% | 3.22 | 196/336 = 58.33% |
| Graph MAIN-heavy | 0/336 | 3.08 | 172/336 = 51.19% |
| Dense legacy | 4/336 = 1.19% | 3.47 | 210/336 = 62.50% |
| Dense revised | 1/336 = 0.30% | 3.21 | 172/336 = 51.19% |

There is no demonstrated improvement against greedy. Connected versus legacy
has exactly the same pooled greedy-win count, with a secondary paired 95%
interval for the difference of -1.49 to +1.79 percentage points. Its random-win
change is +1.79 percentage points, with interval -3.27 to +7.14: inconclusive.

MAIN-heavy versus broader loses 7.14 percentage points against random, with a
secondary 95% interval of -13.10 to -1.49. The dense revised versus dense legacy
change is -11.31 percentage points against random, with interval -19.94 to
-2.08. These secondary intervals are descriptive and are not the multiplicity-
adjusted primary family. They are a reason not to adopt the setting, not proof
that every future MAIN-weighting choice will be harmful.

More importantly, almost-perfect finishes at eight points coexist with average
greedy-game final scores near three points. The experiment improves conversion
of already-funded opportunities without teaching the resource acquisition and
development required to reach them.

### Ordinary imitation can improve without playing strength

On the separate ordinary final split, lower mean joint negative log likelihood
means assigning more probability to the existing teacher's complete choice.
It does not mean the choice is strategically optimal.

| Graph curriculum | MAIN mean NLL | Complete discard mean joint NLL |
|---|---:|---:|
| Legacy | 1.36 | 3.10 |
| Connected | 1.28 | 3.07 |
| Broader | 1.18 | 2.57 |
| MAIN-heavy | 1.16 | 2.50 |

The broader dataset contains 73 city labels rather than eleven, 83 settlement
labels rather than sixty, and 45 complete discard labels rather than 29.
Its MAIN row count rises from 399 to 512. Thus the intended coverage change
happened, and several teacher-likelihood measurements improved, while game
results did not.

The labels still come from the existing public heuristic, not top-player
replays or a stronger strategic oracle. Increasing their variety does not
automatically supply better long-term goals. The coverage selector also changes
the state/action/score mix. This comparison cannot isolate number of source
games from every other aspect of that selection.

## The most important qualification: valid alternative wins can hide weak road skill

The goal evaluator correctly accepts a different winning route. However,
accepting valid alternatives must not be confused with proving the originally
intended skill.

In the development questions, graph-connected matches the old immediate/free-road
first-action certificate on only 63/168 argmax questions, yet wins 167/168 whole
turns. There are 104 successful turns after an old certificate mismatch. This
is not 104 strategic failures; it demonstrates why first-action agreement was
the wrong overall goal measure.

The final action traces also show what the model learned instead. In the road
categories, graph-connected wins 658 stochastic trials: 398 use two building
actions, 204 finish with a knight, and only 56 finish with a road. The legacy
graph control's corresponding road-category wins include 229 road finishes and
only seven wins using two buildings. These categories include award contrasts,
so a knight finish can be exactly right; the counts alone cannot classify
every route as good or bad.

A concrete development example starts at eight points. The legacy model buys
two roads that do not extend its road length, plays a knight without gaining
the award, moves the robber, steals, builds a city, buys a development card and
ends at nine. The connected model instead builds settlements at vertices 44
and 32, reaching ten in two actions. That is a legitimate successful correction,
but it does not demonstrate better Longest Road reasoning.

A counterexample also remains. On another development Road Building position,
the legacy model takes roads 69, 66 and 55 and wins at ten. The connected model
takes roads 69, 42 and 66, then a city and ends at nine. Connected teaching is
not a universal improvement on every question.

On the 1,181 stochastic trials where both legacy and connected graph models
win, connected uses about 0.386 more actions on average. This paired descriptive
cost avoids comparing only different sets of successful trials. The goal
improvement is real on this test, but it is not a shortest-plan improvement.

### Separate exploratory road-resource diagnostic

After the frozen comparison and its main audit were finished, the trace pattern
motivated a small diagnostic on seven additional board seeds, covering every
three/four-player seat. It is explicitly post-hoc and does not change any
primary result, gate, training setting or selected checkpoint.

For Longest Road and Road Building questions, the candidate is funded with two
wood and two brick, and no sheep, wheat or ore. Funding is balanced through the
bank and engine invariants are checked. An engine-certified winning road route
still exists. Every normal legal action remains available; the evaluator does
not install a road-only action mask. Removing the alternative building resources
helps distinguish road conversion from the richer fixture's two-building escape.

| Curriculum | Stochastic road-resource wins | Argmax wins |
|---|---:|---:|
| Graph legacy | 140/168 = 83.33% | 39/42 |
| Graph connected | 118/168 = 70.24% | 30/42 |
| Graph broader | 110/168 = 65.48% | 27/42 |
| Graph MAIN-heavy | 105/168 = 62.50% | 34/42 |
| Dense legacy | 115/168 = 68.45% | 26/42 |
| Dense revised | 100/168 = 59.52% | 30/42 |

No diagnostic trials hit the action cap. This small synthetic intervention is
not a natural-game estimate or a confirmatory experiment. It nevertheless
shows why the richer goal score is insufficient evidence of road mastery:
the revised fixed policies perform worse on these matched resource-constrained
questions. A broader goal curriculum should supplement protected skill-specific
practice, not silently replace it.

## Why no PPO or model promotion followed

The development rule was frozen before final results were inspected. Every
category in every fitted seed needed at least 90% argmax and 85% stochastic
turn wins, alongside ordinary/discard preservation. No arm qualified across
all three seeds.

| Arm | Seeds passing the turn goal | Seeds passing every gate |
|---|---:|---:|
| Graph legacy | 0/3 | 0/3 |
| Graph connected | 2/3 | 2/3 |
| Graph broader | 1/3 | 1/3 |
| Graph MAIN-heavy | 3/3 | 2/3 |
| Dense legacy | 0/3 | 0/3 |
| Dense revised | 3/3 | 1/3 |

Some failures are narrow, and should not be overstated. Seven development
questions per category mean that six argmax wins is 85.7%, below the 90% rule.
That one miss rejects graph-connected replicate two and two graph-broader
replicates, despite good aggregate scores.

Graph MAIN-heavy replicate two has robber-move NLL 2.3619 versus baseline 1.9211:
the allowed limit is approximately 2.3554, so it narrowly misses the frozen
preservation bound. Dense revised replicates one and two increase development
discard NLL by approximately 0.149 and 0.140 nats, exceeding the 0.1-nat bound.
Their pooled final discard NLL can still improve on a different split; pooled
improvement and a per-replicate development failure are not contradictory.

I did not relax these thresholds after seeing the results, promote a favorable
seed, or launch extra PPO to rescue a failed arm. The later road-resource
diagnostic gives another reason for caution. All candidates' critics remain
bitwise unchanged from initialization; actor-frozen critic calibration is still
required before a later PPO handoff.

## Implementation choices, rejected approaches and costs

**Keep the network fixed.** The graph actor/critic towers, six message rounds,
location heads, widths and parameter counts are unchanged. The dense control
uses the same earlier separate-tower architecture. Its near-perfect rich-goal
result shows that this finishing task does not by itself require more graph
depth or additional heads. It does not prove the dense model is sufficient for
all strategic Catan play.

**Keep the actual objective and game rules.** No shaping reward, action catalog,
observation layout, private-information boundary, geometry, ports, red-token
constraint or victory rule changed. Complete-game policies remain stochastic,
without a winning-move override or temperature adjustment.

**Use positive witnesses, not invented losing labels.** The new search extends
beyond the old free-road scope, but only to deterministic build/card paths of
three actions. It rejects exhausted training searches rather than claiming
complete labels. Missing actions can still win by longer routes, trades or
chance. Set likelihood teaches probability mass over verified options rather
than forcing one arbitrary gold action.

**Make successor closure explicit.** Initial hash-priority selection could miss
the continuation the root question intended to teach. That preliminary dataset
was superseded before fitting. The final selection makes known witness prefixes
mandatory, then adds varied descendants. It still selects only 320 of 20,974
candidate successor observations. It does not cover every continuation for all
3,372 newly added root positives.

That last limitation matters: a first action can have a winning continuation
without the learned policy following it. Also, crediting every three-action
winning option can reward an unnecessary road before a settlement/city finish.
The goal test should accept the resulting win, but future teaching should
distinguish efficient witnessed plans from arbitrary moves that merely leave
one possible finish.

**Match row and optimizer budgets.** Legacy repeats 320 root rows; connected
keeps the 448 roots and uses those slots for unique successors. This measures
the combined expanded-target/connected-coverage recipe, not either component
in isolation. The deterministic repetitions give the first 320 legacy roots
extra exposure, so per-board exposure is not perfectly matched. The result
should not be attributed to one labeling detail alone.

**Separate coverage from loss mass.** Graph connected versus broader changes
ordinary selection while keeping phase balance; broader versus MAIN-heavy
changes only ordinary loss weighting. MAIN 60% is an explicit opt-in parameter,
not a new default. The tactical/ordinary halves remain equal, and other phases
share positive remaining mass. This avoids a moving target while measuring
the trade-off.

**Do not equate heuristic agreement with strategy.** Teacher NLL improves
without a greedy-win improvement. The ordinary teacher is still the same
heuristic. More labels and lower imitation loss cannot substitute for better
examples of early resource-to-point development.

**Preserve the whole action likelihood.** A discard remains one complete
five-resource choice with joint conditional probability. No independent
per-resource policy loss or five-action interpretation was introduced.

**Use bounded CPU work.** Teacher construction and tree search are offline.
They add no work to normal engine steps, prepared encoders, neural inference or
collectors. Data are numeric arrays; no new mutable engine cache or graph
library was introduced. The optional weighting uses a small per-pass NumPy
calculation; speculative persistent caching was unnecessary for this workload.

This diagnostic runner writes a transactional cursor every pass to preserve
model, Adam and shuffle state. That incurs I/O and is not a claim about maximum
production-training throughput. The trainer itself has no checkpoint I/O.
The isolated pass profile should not be confused with complete-run timing.

**Keep old readers and reproducibility tools.** Legacy checkpoint readers and
earlier experiment scripts remain used by saved models, tests and reports.
Deleting them would not accelerate the RL hot path and would break historical
reproducibility. Cleanup targets the task's temporary verification sources,
locks and exited owned worker after preserving their evidence.

## Verification, preservation, timing and cleanup

The main audit passed. Its evidence includes:

- All 144 candidate checkpoint files: schemas, hashes, strict model identities,
  widths/seeds, actual teaching counters, optimizer settings, final-weight
  equality and unchanged critic tensors.
- Exact first-two-pass model/Adam/shuffle reconstruction for every candidate,
  plus an exact 32-to-64 teaching interval on one graph copy.
- Exact reconstruction of the actual interruption: saved milestone 64 reaches
  the archived pass-80 cursor, then that cursor reaches the committed pass-128
  model/Adam/shuffle state. These are verification copies, not added candidate
  training or replacements for any saved result.
- All 768 positive teaching rows and 13,235 witness engine actions; 126 legacy
  witness-prefix checks and twelve independently enumerated bounded root labels.
- Regeneration of two natural teacher games, reproducing 130 selected source
  rows, six full discards and complete engine/policy RNG outcomes.
- All 4,032 final roles, exact evaluation schedules, true wins/losses/caps,
  own-VP reporting and model/config identities. All 10,080 final turn records
  are reconciled separately.
- Independent ordinary and complete-discard likelihood checks, with conditional
  feasibility calculated outside the policy mask helper.
- Pooled and per-replicate whole-board comparisons. A second implementation
  independently rebuilds all 63 intervals with zero discrepancy.
- Thirty-six bounded complete-game neural replays, with per-state invariants,
  exact final engine and all policy RNG fingerprints, winners, accepted-action
  counts and own score. Their serialized action logs also replay exactly
  without neural inference.
- Repeated development turns on a bounded subset with exact action/outcome
  equality and unchanged models/Torch RNG.

The audit is extensive but bounded: it does not independently reexecute every
primary game or prove every future game terminates.

All 117 current application/test Python files match the frozen image, including
two nested player modules checked separately. Among 112 prior files, only
learning/tactics.py and tests/test_tactical_learning.py intentionally changed;
the other 110 remain unchanged. Five new Python files provide the offline
builder, runner, evaluator and tests. The original checkpoint, 199 prior spatial
checkpoints and thirty prior teaching-data files remain hash-identical.
All 144 new candidate checkpoints and the archived interruption cursor remain.

The owned worker initially ran from 02:34:45Z to 02:37:32Z, then resumed from its
committed pass-80 cursor at 02:38:56Z and exited successfully at 04:03:18Z on
October 18. It finished before the stored 04:23:22Z compute stop and inside the
original 150-minute window for candidate training/evaluation. Reporting finished later; the interruption did not alter any training allowance.

Report delivery missed the original 04:43:22Z target because automatic approval
review hit the account usage limit; the rejected action did not execute.
The worker continued independently and finished its prescribed work. After the user's "continue",
verification/reporting resumed without extending training or changing final
results. Subsequent scratch verification and the clearly labeled exploratory
diagnostic are separate from the completed candidate training allowance.

The Windows progress-read failure and recovery are retained in interruption-1.
Host live reads now allow delete-sharing; the frozen learner was not patched.
The first candidate's elapsed_segment_seconds excludes its earlier segment,
so that field is not a full-case timing measurement.

Final cleanup receipts preserve exact verification-helper sources in a
hash-checked archive before removing the loose helpers and verified empty lock.
The source-frozen application, every candidate/prior checkpoint, raw metrics,
action logs, datasets, protocols, preliminary superseded data and receipts are
retained. The existing viewer and unrelated containers are untouched.

## What to keep, and the next steps

Keep the complete-turn evaluator, explicit outcome/cap accounting, positive
witness provenance, mandatory-successor machinery, optional phase weighting
and exact-resume/audit infrastructure. They make experiments more interpretable
without slowing normal collection.

Do not adopt the MAIN 60% setting or promote any fitted candidate. Keep the
new broad-target curriculum opt-in: it is useful for teaching alternative wins,
but this experiment does not support replacing protected road-specific lessons
or claim stronger greedy play. Broader ordinary selection also remains a
research option, not an established strength optimization.

The next bounded experiment should:

1. Separate general goal completion from specific road/award competence.
   Add matched resource-constrained road questions alongside rich positions,
   with normal legal masks and fresh whole-board splits. Keep both a complete
   goal score and a skill-specific score. Do not reuse these now-exposed final
   or exploratory boards as a future untouched examination.
2. Preserve efficient witnessed continuations and narrow-skill rehearsal while
   adding valid alternatives. Test witness/route selection and coverage as
   separate factors, rather than crediting every possible three-step root
   option and hoping the continuation generalizes.
3. Focus ordinary teaching on natural two-to-six-point development: productive
   trade-to-build sequences, resource bottlenecks and expansion access. Audit
   teacher quality and compare actual goal completion, not just matching a
   heuristic's selected action. Reviewed professional examples can help when
   available; uncertain or unreconstructable events should not be guessed.
4. Rerun a short predeclared comparison before more PPO. Use a larger independent
   development sample for readiness, protect ordinary/discard behavior, and
   only then calibrate the critic with the actor frozen before a bounded PPO
   retention test. Do not increase network complexity on the basis of the rich
   tactical quiz alone.

These are recommendations, not additional training performed in this task.

## Plain-language explanation

I changed the quiz so the bot gets credit for actually winning its turn,
even if it uses a different legal route. I also taught follow-up decisions,
added more ordinary-game examples, and tested whether ordinary moves should
receive more attention during learning.

The new bot became very good at the richer finishing quiz. But it often solved
a "road" situation by building two buildings instead. When I removed the
building resources and left a genuine road win available, its road results
were worse. That is why a 99% quiz score does not yet mean the bot understands
roads better or plays stronger Catan.

Against greedy, the best-supported connected-lesson arm still won three of
336 games, the same count as its control. Giving MAIN moves much more learning
weight did not help and made random-opponent results worse. No curriculum passed every readiness requirement across all three fitted seeds,
so I did not start PPO and changed no default model.

The useful outcome is a clearer diagnosis and better testing tools. The next
job is to teach good finishes without losing the individual skills that make
those finishes possible, then improve ordinary resource development so the bot
can reach winning positions in real games.

## Main artifacts

- [Frozen protocol](../output/goal-curriculum-20261018/protocol.json)
- [Completed candidates and gates](../output/goal-curriculum-20261018/run/comparison.json)
- [All results and paired intervals](../output/goal-curriculum-20261018/summary.json)
- [Independent main audit](../output/goal-curriculum-20261018/audit.json)
- [Natural-teacher, interval and actual-resume audit](../output/goal-curriculum-20261018/supplemental-audit.json)
- [Teaching exposure and phase mass](../output/goal-curriculum-20261018/data/exposure.json)
- [Concrete development action traces](../output/goal-curriculum-20261018/decision-examples.json)
- [Actual finishing routes](../output/goal-curriculum-20261018/finish-routes.json)
- [Separate exploratory road-resource test](../output/goal-curriculum-20261018/road-budget-diagnostic.json)
- [Preservation receipt](../output/goal-curriculum-20261018/preservation.json)
- [Verification recipe archive](../output/goal-curriculum-20261018/verification-recipes.zip)
- [Cleanup receipt](../output/goal-curriculum-20261018/cleanup.json)
- [Completion receipt](../output/goal-curriculum-20261018/completion.json)
