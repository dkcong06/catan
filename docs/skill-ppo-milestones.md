# Skill retention, early development, critic calibration and PPO

This is the completed October 18 milestone experiment. **All fitting, 6,720 final game roles and independent verification finished successfully. No approach established stronger play against greedy opponents, so no model was promoted.** The most useful findings are a demonstrable omission in the shortest-plan teacher, ordinary-decision overfitting, much better critic estimates, and substantially better skill retention with lesson-anchored PPO than with plain PPO.

The user authorized independent work until 9 a.m. local Eastern on October 18, 2026. That date uses daylight time, so the reporting target is **13:00 UTC**. The experiment has a separate, finite ceiling of 10,800 seconds for fitting and evaluation, and an absolute compute stop at 12:00 UTC. The remaining hour is reserved for verification, explanation and cleanup. These ceilings are limits, not permission to add extra experiments.

## 1. What the previous experiment taught us

The previous connected curriculum increased success on rich, constructed winning turns from 1,187/1,344 to 1,329/1,344 stochastic attempts. Both recipes still won only 3/336 held-out greedy games. Resource-constrained road questions exposed a weakness: the legacy graph models won 140/168 attempts, while the connected models won 118/168.

A legal alternative finish is useful, but it can hide the loss of a specific skill. A model that can build two settlements from a generous hand has not necessarily learned how to finish a road when it only has road materials. Better imitation likelihood also did not reliably mean better games. That is why this experiment changes the curriculum and measures actual outcomes before adding architectural complexity.

## 2. Milestone one: preserve the skill, teach the whole plan

The repaired positive half contains three explicitly different objectives:

| Bucket | Rows | Fraction of total teaching weight |
|---|---:|---:|
| Scarce-resource road and Road Building finishes | 384 | 25% |
| Shortest bounded deterministic winning plans from rich positions | 192 | 12.5% |
| Early development: a legal bank trade followed by a building | 192 | 12.5% |
| Ordinary natural-game decisions, including complete discards | 768 | 50% |

The road fixtures conserve resources: the player's old hand goes back to the bank, and a hand of two wood and two brick is allocated from the bank. They are labeled as synthetic constraints, never as naturally observed positions. Normal action masks still apply.

The rich-position search tries depths one, two and three in order. It teaches shortest plans within its specified deterministic action scope. It does not claim to find the shortest plan over all Catan actions: trades and random events are outside this search. Exhausting the branch allowance is an error, not evidence that an unlisted move loses.

Each selected positive comes with an executable witness. Selection takes complete witness bundles under the fixed row budget. If a first move is taught, its retained continuation is also represented in the lessons. A dedicated test checks this closure. Repetition is explicit when a bucket has fewer distinct observations than its row allowance.

The matched legacy control receives the same 768 ordinary rows and the same 128 passes, batch size, learning rate, initial weights and shuffle recipe. Its positive half keeps the previous root-only oracle semantics. This separates the revised teaching recipe from the effect of merely doing more supervised updates.

## 3. Milestone two: teach a concrete early-development objective

Early examples start from legal natural games at two to six own victory points. The collector alternates the existing greedy and corrected tactical policies. It searches for a position with no immediately affordable settlement or city, where one legal bank trade enables a settlement or city.

Both steps are verified by the typed engine. The resulting building must increase the acting player's victory points. This teaches conversion of resources into development, rather than automatically treating every greedy action as an optimal label.

The ordinary source trajectories are natural. The alternative trade/build continuations are counterfactual engine branches, and the report keeps that distinction explicit. The objective does not prove that a particular location is strategically best, that it maximizes production, or that it leads to a game win. Those are measured separately.

The numeric lesson container retains its historical wins-array name for compatibility. In the versioned protected-shortest-early-v1 package, that array means verified **positive goal actions**: 576 rows have game-winning objectives and 192 have nonterminal building objectives. The manifest and teacher tag identify this meaning. A generic scorer's legacy winning_probability field would measure goal-set probability on this package; it would not be a game-win probability. This report grades the objectives separately against the engine.

The previous MAIN-weight ablation is not repeated. Ordinary decisions retain the established phase weighting; extra early development comes through explicit, goal-labeled lessons instead.

## 4. Milestone three: repair the critic without changing moves

The actor chooses moves. The critic estimates the return of the current position. These are independent learned towers in the existing model-5 graph architecture. Calibration changes the critic tower and/or value head, while the actor must remain byte-identical.

Only completed games supply Monte Carlo targets: one for an eventual learner win, zero for an eventual learner loss. Capped games are excluded from these outcome labels and reported separately. Every completed episode has equal total weight, so a long game cannot overwhelm several short games just because it contains more recorded decisions.

Each replicate uses 56 training games and 28 separate development games, balanced over both player counts, every learner seat and greedy/random opponents. Four fixed alternatives are compared:

1. The stale critic, without fitting.
2. A constant critic using the training return rate.
3. Ridge regression on frozen critic features, with penalty 0.001.
4. Eight fixed Adam passes over the independent critic, learning rate 0.0001.

The smallest development weighted mean squared error selects the critic. It does not select or alter the actor. Including the constant predictor tests whether a more expensive fit is actually useful on unseen games. These unconstrained value estimates are not automatically calibrated win probabilities.

## 5. Milestone four: a controlled game-practice test

The repaired actor is adopted for this diagnostic only if every replicate preserves scarce-road performance and ordinary decisions under the predeclared development checks. The old seven-board near-perfect gate is replaced by 28 development boards and explicit tolerances. This is a pilot-readiness rule, not a deployment certification.

If the repaired curriculum fails preservation, the experiment retains the prior graph actor and still runs the authorized, bounded PPO diagnostic from that preserved actor. A failed curriculum therefore does not silently become the starting policy, and it does not permanently prevent investigation of game training.

Three actors remain comparable at each replicate: no PPO, plain PPO, and PPO with replay protection. The two updated arms start from identical actor and selected critic weights, fresh Adam states and the same shuffle seed. They receive the same training board seeds. The replay arm adds the existing coefficient-0.1, 32-row lesson anchor. Its own random generator is saved alongside every committed PPO checkpoint.

Early building supervision is an auxiliary teaching objective. It does not add victory-point rewards to the environment or alter PPO return targets. The replay arm's extra supervised loss is the explicitly tested difference from plain PPO.

The allowance is 56 eight-game cohorts per updated arm, across three replicates: 336 PPO updates and 2,688 training games if fully completed. A balanced schedule covers all seven player-count/seat combinations and all four opponent slots twice. The slots are greedy, frozen original u350, greedy and random. The frozen original opponent really is the original checkpoint, not the newly taught actor.

Model-5 graph heads, observation/action schemas and terminal-win reward remain fixed. Gamma and lambda are both one for this finite Monte Carlo-oriented pilot. Complete joint action likelihoods, including all five conditional discard choices, remain in the existing PPO path. Reference-player rows and supervised lessons are never misrepresented as on-policy PPO experience.

## 6. What will count as evidence

All candidate fitting and development choices finish before final-exam outcomes are read. The fixed final checkpoint is primary; tuning-best checkpoints are not substituted.

The final game evaluation covers 32 fresh boards, both player counts, every seat and random/greedy opponents. It evaluates prior, continued-legacy, repaired, plain-PPO and replay-PPO endpoints at three replicates: 6,720 roles. The no-PPO comparison uses whichever actor the development-only rule selected. Separate fresh rich-turn, scarce-road, early-development and ordinary/discard checks measure retention.

The three planned primary contrasts are repaired versus continued legacy, plain PPO versus its no-PPO actor, and replay PPO versus its no-PPO actor. Whole-board paired intervals keep all seats/opponents together. Replicate means are pooled within each board, rather than pretending repeated seats or models are independent games. Both 95% and multiplicity-adjusted 98.333333% intervals are reported; per-replicate intervals are secondary.

The timestamped evaluation-analysis-plan.json clarifies **greedy-opponent win rate** as the primary outcome for those three contrasts. It was saved before any primary final outcomes existed. Random/combined wins, final own VP, goal retention and ordinary likelihood are secondary. The original frozen protocol, source, dataset, training settings and budgets remain unchanged.

True wins, completed losses, caps and final own victory points are separate quantities. A higher puzzle score, a lower training loss, or a handful of extra rare wins cannot establish stronger play by itself.

## 7. Implementation and preflight

Permanent optional additions are learning/calibration.py, scripts/skill_curriculum.py and tests/test_skill_calibration.py. They reuse the engine, numeric lesson format, collection, joint likelihoods, PPO updater and replay anchor. They add no work to ordinary inference or engine transitions.

The owned orchestration recipe lives under output/skill-ppo-20261018. It saves model/Adam/shuffle cursors, critic fitting state, PPO/anchor commits and raw per-update metrics. An exclusive writer lock prevents two workers from updating the same experiment. A resumed milestone evaluation uses its retained immutable checkpoint.

Preflight found and fixed an exhausted legal-action iterator in the new offline teacher. A natural-game test exposed it before primary fitting. The initial smoke also caught an output-directory omission and a duplicate metric key in the owned orchestration recipe. Those were repaired before primary launch, preserving the preflight evidence.

The earlier application regression run passed 1,224 tests. The final frozen source passed **1,226 tests**, lint, formatting for all 120 Python files, and compilation. The corrected second smoke completed five endpoints and 70 game roles, followed by exact teaching, critic, PPO and replay-state checks. All primary results below come from the separate frozen run, not that smoke.

## Actual results, audit, costs and next steps

### Completed work and selection

The primary ran from approximately 07:25 to 10:13:49 UTC, with **10,115.77 seconds (2 h 48 min 36 s)** charged to fitting and evaluation. It finished within the original 10,800-second ceiling, with no interruption, deadline extension or budget overrun. Sequential independent checks finished at 10:43:36 UTC. Reporting and cleanup followed before the human's 13:00 UTC deadline.

All six supervised fits completed 128 passes and 1,536 optimizer steps each: **9,216 teaching steps**. The repaired actor failed the preservation rule in all three replicates. Its rich-turn score met the threshold, but Road Building and ordinary-discard/steal agreement did not preserve the required behavior. The predeclared fallback therefore selected the **unchanged prior actor**, not either newly taught actor, for the PPO experiment. This was a diagnostic fallback, not a waived readiness gate or deployment decision.

All three critics selected eight-pass Adam using development games only. All six game-practice arms completed 56 eight-game cohorts: **336 PPO updates, 2,688 games, 1,431,248 engine actions, 395,846 learner decision rows and 5,228 optimizer steps**. There were 7,137 complete learner discards and no capped training games. Optimizer-step counts vary because the existing sampled-KL rule stops updates early; the common allowance is complete game cohorts, not identical numbers of accepted minibatches.

### Actual game outcomes

Each row below pools three independently initialized/trained replicates on the same 32 fresh boards. There are 672 greedy roles and 672 random roles per recipe. All 6,720 roles terminated normally; losses equal games minus wins and **every cutoff count is zero**. Own VP is the candidate's score, including losses, not the winner's score.

| Final actor | Greedy wins / 672 | Greedy win rate | Mean own VP vs greedy | Random wins / 672 |
|---|---:|---:|---:|---:|
| Prior, no game training | 8 | 1.19% | 3.490 | 400 (59.52%) |
| Continued legacy teaching | 16 | 2.38% | 4.109 | 490 (72.92%) |
| Repaired teaching | 4 | 0.60% | 3.618 | 507 (75.45%) |
| Plain PPO from prior | 6 | 0.89% | 3.287 | 326 (48.51%) |
| Lesson-anchored PPO from prior | 10 | 1.49% | 3.743 | 454 (67.56%) |

The three planned primary greedy-win contrasts use paired whole-board resampling, averaging the three fitted replicates within each board. Differences and intervals below are **percentage points**, not relative percentages.

| Planned contrast | Difference | 95% interval | Adjusted 98.333333% interval |
|---|---:|---:|---:|
| Repaired minus continued legacy | -1.79 | [-3.57, -0.30] | [-4.02, 0.00] |
| Plain PPO minus prior | -0.30 | [-1.04, +0.60] | [-1.34, +0.74] |
| Anchored PPO minus prior | +0.30 | [-0.74, +1.34] | [-1.04, +1.64] |

None establishes the desired improvement. The repaired recipe's direction is unfavorable, but its adjusted interval reaches zero. Plain and anchored PPO remain inconclusive against greedy. Only four to nine distinct boards produced wins for an individual recipe; repeating seats and fitted models on those boards does not create hundreds of independent winning situations.

Greedy win counts by replicate were prior **[2, 1, 5]**, legacy **[5, 4, 7]**, repaired **[3, 0, 1]**, plain PPO **[2, 3, 1]**, and anchored PPO **[5, 2, 3]**, each out of 224. The paired 95% greedy-win differences by replicate were repaired-minus-legacy **[-0.89 (-3.57,+1.34), -1.79 (-3.57,-0.45), -2.68 (-5.36,-0.45)] pp**; PPO-minus-prior **[0.00 (0.00,0.00), +0.89 (0.00,+2.23), -1.79 (-4.02,0.00)] pp**; anchored-minus-prior **[+1.34 (-0.45,+3.13), +0.45 (-0.89,+1.79), -0.89 (-3.13,+1.34)] pp**. A zero-width observed bootstrap interval is a consequence of identical sparse outcomes on these boards, not proof of equivalence. The pooled intervals describe board uncertainty conditional on these three fitted seeds, not all possible training runs.

The random-opponent results are useful evidence about broad competence and retention. They do not substitute for the specified greedy-opponent endpoint. Continued teaching looks better than the prior in the raw game table, but legacy-versus-prior was not one of the three planned primary contrasts. It is a follow-up hypothesis, not a retrospectively selected winner.

### What happened to the taught skills

These are stochastic attempts on separate final questions. Each attempt runs an entire candidate turn and grades the engine outcome, rather than counting agreement with one teacher action. They share source boards and repeated policy samples, so the denominators must not be treated as independent boards.

| Actor | Scarce-road wins / 672 | Rich-turn wins / 2,688 | Early-building goals / 336 | Ordinary MAIN NLL | Complete-discard NLL |
|---|---:|---:|---:|---:|---:|
| Prior | 507 (75.45%) | 2,413 (89.77%) | 24 (7.14%) | 1.452 | 3.414 |
| Continued legacy | 607 (90.33%) | 2,609 (97.06%) | 33 (9.82%) | 1.565 | 4.420 |
| Repaired | 571 (84.97%) | 2,568 (95.54%) | 67 (19.94%) | 1.693 | 4.589 |
| Plain PPO | 281 (41.82%) | 2,633 (97.95%) | 74 (22.02%) | 4.241 | 8.659 |
| Anchored PPO | 563 (83.78%) | 2,531 (94.16%) | 41 (12.20%) | 1.769 | 3.671 |

NLL is negative log likelihood of the ordinary reference choice; lower means more agreement. A complete discard is one joint five-resource choice. This is a preservation diagnostic, not proof that the reference is strategically optimal.

Plain PPO improved the measured rich/early objectives while losing much of its scarce-road behavior and ordinary reference agreement. The anchor retained substantially more of that behavior and beat plain PPO in the raw random-game table. The anchor is nevertheless **fresh legacy-style lessons**, not the exact old data that created the prior actor. Its benefit may combine additional teaching and preservation; this experiment cannot separate those mechanisms. Nor does it establish a greedy-strength gain over doing no PPO.

### A specific teaching error: valid routes excluded by the objective

All retained positive witnesses were legal. That is weaker than having a sufficiently complete target set. In the repaired positive half, Road Building activation (action 227) appeared in **zero positive rows**, despite being legal in 214 of those rows. The control included 32 positive activation rows. Both ordinary halves had only two activation labels.

On development seed 4253000001, three players, seat 1, **play Road Building, then roads 51 and 42** is a verified winning route. The shortest-plan labels instead accept paid roads 51 then 42, and other two-action routes. Activating the card adds an engine action, so the minimum-action objective excludes it even though it saves wood and brick. For replicate 0, the card's probability on this same development question moved from **20.48% prior to 50.55% under continued legacy teaching, but to 0.000948% under repaired teaching**. The other replicates show the same direction.

For positive-set cross entropy, an unlisted legal action receives a positive logit derivative and is pushed down. Calling it unclassified in the search documentation does not make it neutral in the learning objective. This is a concrete target-design failure. It does not prove that this card omission caused every full-game loss, or that every longer route should be labeled equally good.

The protected bucket had only 260 distinct observations for 384 row slots, so 124 slots were repetitions. Complete witness coverage helps execute a plan but does not guarantee broad situation coverage. At pass 128, repaired positive-set probability averaged only about **54-55%** on its own positive training half; scarce-road rows were about 46-47%. The recipe both leaves difficult training behavior unresolved and generalizes unevenly. These facts do not distinguish insufficient optimization, target conflict, coverage limitations and model capacity by themselves.

### Ordinary-decision overfitting

Across both teaching recipes, the 26 ordinary discard examples became easier to imitate in training while agreement on fresh development hands worsened. For repaired replicate 0, training discard NLL went **2.322 to 1.510**, while development discard NLL went **2.863 to 3.687**. Continued legacy replicate 0 similarly went **2.322 to 1.658** in training and **2.863 to 3.477** in development. This is evidence of overfitting to the small ordinary discard set, not a reason to keep training it longer until the loss looks good.

MAIN training behavior is less clean: repaired replicate 0 changed from 1.429 to 1.471 while development changed from 1.348 to 1.732. The new goal mixture shifts preferences and ordinary training does not fully restore them. The phase-weight budget is explicit, but a fixed weight is not a guarantee of preserved behavior. No best-pass selection was performed using these post-run curves.

Development reference controls also separate question difficulty from optimality claims. Greedy and tactical controls both achieved 224/224 rich goals and 18/28 early-building goals; the tactical policy achieved 56/56 road goals versus greedy's 40/56. A verified early goal exists without guaranteeing the ordinary reference will choose it.

### Critic calibration: useful progress, with a narrow claim

The mean development MSE across replicates was **0.59446 stale, 0.21524 constant, 0.16942 ridge, and 0.15821 Adam**. Adam won the predeclared development selection in all three replicates, and every actor tensor remained unchanged. The critic therefore improved without quietly changing the move chooser.

An additional verification-only replay of 336 existing final roles on the first eight final boards checked these values against actual prior-policy outcomes. This did not fit anything, reselect a critic, or add new game-strength observations.

| Critic | Independent outcome MSE |
|---|---:|
| Stale | 0.62833 |
| Constant training return rate | 0.22778 |
| Frozen-feature ridge | 0.15065 |
| Selected eight-pass Adam | 0.14836 |

The board-paired selected-minus-constant MSE difference was **-0.07942**, 95% interval **[-0.10880,-0.05176]**. Selected-minus-ridge was **-0.00229**, interval **[-0.00751,+0.00217]**: the extra Adam fit did not demonstrate a reliable advantage over the cheaper ridge baseline on these eight boards. It was not replaced after seeing this check.

Overall improvement also hides phase differences. Setup MSE was **0.26612 selected versus 0.22778 constant**, even though selected late-game MSE was 0.17613 versus 0.40654 constant on games reaching that score range. Roughly **19.04%** of selected predictions were outside [0,1] under equal-game weighting. These unconstrained values should not be displayed as literal win probabilities. Clipping was reported as a diagnostic only, never inserted into the PPO run. Calibration under the prior policy also does not guarantee calibration after its policy changes.

### Why the PPO signal remains weak

Across the plain arm's 672 greedy training games there were only **three learner wins**; anchored PPO had four. Plain PPO had **81 of 84 greedy cohorts with no learner win**, and the anchored arm had 80 of 84. Both arms learned more often against weaker opponents: plain won 164/336 random games and 45/336 frozen-original games; anchored won 187/336 and 58/336 respectively. These are training trajectories, not held-out strength estimates.

Zero-win cohorts still had nonzero advantage variation because the critic supplied different baselines. With terminal 0/1 returns, that allows updates without supplying many examples of successful greedy-opponent play. This is a plausible reason to investigate signal quality and stability; it does not prove that the baseline caused each harmful move. Global gradient clipping also still covers actor and critic parameters together despite their separate features. The passive replay audit observed the norm components but made no changes. With Adam, common gradient rescaling does not translate directly into an equally scaled parameter step, so norm dominance alone is not a causal diagnosis.

### What the bounded mistake inspection found

Forty-eight exact matched greedy games were inspected: first two final boards, both player counts, candidate seat 0, four actors and three replicates. All policies received their normal public-information decisions; privileged state was used only for offline verification. No choices were overridden. All game fingerprints matched the original final roles.

This subset did **not** expose a missed engine-proved immediate deterministic win. Prior/repaired/plain actors took all 14/7/6 available building opportunities respectively; anchored PPO chose a road instead of a building on three of its 13 opportunities, but did not end a turn with an available build. The issue in these games was usually reaching useful positions, not refusing an obvious tenth point.

Prior averaged 37.83 produced cards per game, versus the mean greedy opponent's 84.49; repaired averaged 25.17 versus 83.31. Half of prior and repaired openings had no ore access, and half had no wheat access. Expected-production pips, resource balance, expansion and observed dice luck can all matter. This two-board subset cannot isolate opening causality or prove that maximizing pips is optimal.

A concrete repaired-policy trade at seed 4255000000, three players, turn 11 converted four wheat into one sheep, changing its hand from **[3 wood, 0 sheep, 4 wheat, 2 brick, 1 ore]** to **[3,1,0,2,1]**. It still had no legal settlement/city and the simple purchase-material deficit stayed at one. The game ended at three own VP. This is a reviewable resource-conversion choice, not proof that a different trade would have won.

Later in that game, an 11-card hand **[2,2,4,1,2]** had to discard five. The bot discarded **[2,2,0,0,1]**, leaving **[0,0,4,1,1]**. The reference's legal alternative **[1,1,3,0,0]** would leave **[1,1,1,1,2]**, retaining the materials for a settlement. Location, timing and future needs still matter; this is a local material-preservation comparison, not a globally optimal discard certificate. The exact traces are retained under decisions/ for inspection.

### Efficiency and implementation costs

The permanent additions are only the three optional Python files listed above. Teacher searches, full-state copies, invariant sweeps, detailed traces and comparison/audit orchestration stay outside the normal collector and inference paths. The engine, observation vector, graph model, action likelihood, PPO implementation and default reward were not rewritten.

The model has **453,798 parameters**: 259,103 actor and 194,695 critic, occupying 1,815,192 float32 parameter bytes. One final Adam state contains 3,630,896 tensor bytes. Largest measured rollout payloads were 20,633,102 bytes plain and 22,925,796 bytes anchored, excluding Python/RNG/allocator overhead. Observed container peak was at least **776,359,936 bytes (740.4 MiB)**; this is a sampled lower bound including runtime/cache, not a model-only allocation or guaranteed whole-run maximum.

Recorded plain PPO collection took **865.79 s**, updates **1,128.51 s**; anchored collection **882.67 s**, updates **1,420.23 s**, pooled across three replicates. The anchored arm accepted 2,796 optimizer steps versus 2,432 plain, so its 25.8% higher total update time includes both lesson work and a different early-stopping path. It is not an isolated 25.8% kernel penalty. Actual collection was about 1.22 seconds per thousand engine actions in both arms; update cost was about 5.75 versus 7.11 seconds per thousand learner rows. No GPU or alternate-kernel speedup was tested here.

Ridge avoids iterative critic fitting and was independently close to Adam in outcome error. Exact hardware-isolated ridge-versus-Adam latency was not benchmarked, so this report does not invent a speed ratio. The existing critic-only value path skips actor computation. Float32 arrays, numeric lesson formats, bounded batches and saved local RNG states support later learning work without adding permanent debug machinery.

### Independent verification and preservation

The frozen application image is 2f294b9fefdd03487ce6fa888ea04426c183147e2ad3342e8ea27d0fa033f7f9. Protocol, recipe and data-manifest identities remain the original 2214d2ed..., f836b7dc... and 27554f32... respectively. The original u350 hash remains 67a0ad50.... Full identities are retained in protocol.json, launcher.json and the audit receipts.

Checks independently reconciled all **603 primary checkpoint files**, teaching passes, strict model schemas, actor/critic isolation, critic outcome targets and equal-episode weights, Adam/shuffle/anchor cursors, all 336 PPO cohort metrics and all 6,720 final roles. All 1,008 development-curve roles and final-checkpoint identities were checked; no curve endpoint was selected as primary.

The pre-fit label audit regenerated **1,820 positive witnesses**, executed 2,354 witness actions with invariants, checked complete positive continuation coverage, and replayed 64 natural early-source games with 23,426 invariant-checked actions. The new layout registry contains 1,936 distinct layouts separated from 428 prior layouts; training/development/final source identities are retained, including the fact that a topology RNG seed is not necessarily the board's setup seed.

Deep verification replayed **2,448 teaching optimizer steps** with exact weights/Adam/shuffle, critic updates and a midpoint restore, all three ridge solutions against independent weighted least-squares/SVD, and **12 exact PPO updates**, including six regenerated eight-game cohorts and complete replay-anchor RNG state. Independent scalar likelihoods covered **3,585 rows, including 480 complete discards**, with maximum absolute log error 0.000004541. Eighty-four full direct-engine policy/RNG game replays matched over 44,188 actions. Another 336 existing-role replays checked critic outcomes, and 48 matched traces checked decisions. These are bounded reproducibility checks, not additional independent strength samples.

Ninety independently calculated statistical intervals agreed within 2.78e-16. The final regression suite passed 1,226 tests in 363.42 seconds; lint, 120-file formatting and compilation passed. Host preservation checks matched all 120 frozen application/test files, all 117 pre-existing Python files, all 1,156 prior checkpoints and the four frozen inputs. Existing viewer, old model readers, guide/PDF assets, unrelated containers and site/AWS work were left intact. Source-preservation and cleanup receipts accompany the final package.

One reporting detail deserves care: the generic actor-only policy tag contains the historical text untrained-v1 even when the supplied model has been trained. Audits use the actual checkpoint hash and strict model identity. The tag is not evidence that these actors were random or unfitted.

### Choices rejected, and the next milestones

The shortest-action repaired teacher is **not ready to become the new baseline**. Its witnesses are valid, but it suppresses useful card routes, overfits ordinary hands, and did not improve the primary strength endpoint. Continuing it for more passes or promoting the final model because it beats random would not resolve those failures.

The stale and constant critics were rejected for this diagnostic by the development-only selection. Ridge remains a serious lower-complexity baseline because its independent result was close to Adam. Plain PPO is not a justified longer-run default after the observed skill loss. Anchored PPO is the better retention candidate from this run, but is not yet a proven stronger Catan player.

No deeper graph, extra policy heads, dense VP reward, discard-decoder replacement, new hyperparameters or professional-game imitation was introduced during this comparison. Changing those together would make the source of a result harder to identify. The frozen trial was completed and checked instead of being repeatedly adjusted after disappointing scores.

Recommended next work, **proposed rather than implemented or launched**:

1. **Repair target coverage first.** Keep independently verified old card routes and new paid-road routes. Compare routes by resources, card use and action count rather than shortest action count alone. Add card-dependent hands where paid roads are impossible; keep every chosen continuation. Test conflicting/missing targets before fitting.
2. **Broaden ordinary state coverage.** Replace repeated exposure to 26 discard hands with varied public-information hands and learner-visited MAIN/trade/discard states. Include opening resource balance and prospective building feasibility in review. Use the current local dashboard and retained traces to turn specific mistakes into reviewed examples; do not label every reference move optimal.
3. **Run teaching and preservation gates before more PPO.** Use fresh, unexposed boards; separate train fit from transfer and each ordinary phase. A tiny training subset can diagnose capacity versus optimization, but cannot stand in for the final game benchmark. Compare the corrected curriculum with continued legacy teaching under fixed paired budgets.
4. **Keep critic checks separate from actor changes.** Preserve constant/ridge controls and evaluate setup separately. A future probe could copy a trained actor encoder into a distinct critic encoder while keeping their parameters independent, or test a more context-sensitive discard decoder. Neither idea was tested here and neither should replace the current code without a controlled benefit.
5. **Then consider a small anchored PPO run.** Freeze the successful actor gate, track zero-win cohorts and policy drift, and compare no PPO/plain/anchored practice on new whole-board game sets. Investigate reward/exploration/baseline changes one at a time if the signal remains sparse. This experiment leaves terminal win reward unchanged and does not authorize an automatic next run.

## Plain-language explanation

We finished three checks. The bot learned some better ways to turn awkward early hands into buildings. But the new lesson writer also accidentally discouraged a useful development-card route, and repeated practice on a small set of discard hands did not transfer well to new hands.

The critic is the bot's estimate of how promising a position is. We made that estimate much better while keeping its move chooser unchanged. Then ordinary game practice erased a lot of an existing road skill. Practicing while revisiting lessons preserved much more of it. Neither approach gave convincing evidence of winning more often against the stronger greedy opponent.

The next useful step is to improve what we teach and check that it survives on new situations. A larger network or a much longer PPO run would currently risk spending more compute learning incomplete lessons or forgetting useful behavior. The completed package keeps every trained model and raw result, so future work can compare against this evidence rather than restarting from guesses.

## Inspect the evidence

- [Frozen protocol](../output/skill-ppo-20261018/protocol.json), [experiment recipe](../output/skill-ppo-20261018/experiment.py), and [raw final comparison](../output/skill-ppo-20261018/run/comparison.json).
- [Paired game statistics](../output/skill-ppo-20261018/summary.json) and [skill/ordinary retention](../output/skill-ppo-20261018/retention-summary.json).
- [Teaching curves and card coverage](../output/skill-ppo-20261018/teaching-fit-diagnostics.json), [critic verification](../output/skill-ppo-20261018/critic-heldout-audit.json), and [reviewable decision examples](../output/skill-ppo-20261018/decision-inspection.json).
- [Exact update/likelihood/game replay audit](../output/skill-ppo-20261018/deep-audit.json), [independent statistics and costs](../output/skill-ppo-20261018/secondary-verification.json), and [source/checkpoint preservation](../output/skill-ppo-20261018/preservation.json).
- [Cleanup receipt](../output/skill-ppo-20261018/cleanup.json) and [archived helper manifest](../output/skill-ppo-20261018/runtime-archive/manifest.json). Temporary helper sources remain reproducible inside temporary-helpers.zip; extract them into a separate owned verification directory when reproducing checks. Do not resume this completed experiment or replace its trained weights. The frozen application image and experiment recipe remain available.

Only verified task-created helpers, bytecode, empty locks and exited containers were removed. Earlier model readers and datasets remain because they are needed for saved checkpoints, fixed opponents or reproducibility. No training job or temporary awake process remains; Docker is needed separately if using the existing game viewer. The completion receipt records the paused follow-up automation.
