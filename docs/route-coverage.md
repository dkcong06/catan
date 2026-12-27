# Useful route coverage, broader ordinary decisions and conditional PPO

This is the October 18 follow-up to the skill/PPO milestones. **Implementation, teaching, all 5,376 scheduled final games and independent verification are complete. Cleanup is complete.** The new user request authorizes the next five recommended steps, detailed explanations, efficient code and cleanup. Work remains in the main Catan project.

The user confirmed an approximately three-hour total target. While awaiting that answer, the frozen working limits were set from 15:00 UTC: candidate work stops at 17:30 UTC, reserving the remainder through 18:00 UTC for audit and reporting. The confirmation does not extend the stored candidate deadline. These are new task limits, not an extension or resumption of the completed earlier experiment. No model is automatically promoted.

## What this comparison needs to establish

The previous teacher could prove that every supplied example was legal while still suppressing useful alternatives. It favored paid road construction over activating Road Building because paying for two roads used fewer engine actions. Ordinary discard training also improved on a tiny set of hands while transferring poorly. Plain PPO then erased road behavior; lesson-anchored PPO preserved more without establishing stronger greedy play.

This follow-up therefore changes teaching and coverage before changing the architecture, environment reward or PPO mechanics. It asks whether broader situations help, whether a repaired teaching bundle transfers while retaining ordinary behavior, and only then whether bounded game practice is justified.

## 1. Retain useful alternatives and complete their continuations

The new optional scripts/route_curriculum.py reuses the bounded deterministic engine search. Its route costs contain five resources spent, five development-card counts spent, and the number of engine actions. A route is Pareto-dominated when another route uses no more of any of those quantities and less of at least one. This expresses a useful tradeoff: paying resources can save an action, while playing a card can save resources. Neither is automatically the universally best strategy.

The target set retains all nondominated equal-cost alternatives, old verified routes, and the complete bounded free-card family. Explicit protection of the card family prevents minimum-action preferences from erasing already verified free-road behavior. The search excludes trades and chance, rejects node-budget exhaustion, verifies an actual own win, and rejects any resource/card gain or engine-RNG change in a claimed deterministic route. Its completeness is bounded by that action scope and depth, not all possible Catan plans.

Rows with identical observations are merged. Whole root bundles are selected together, so including a root does not silently drop one of its retained routes or the necessary continuation. Source strata rotate in deterministic hash order, independent of student scores. Repetition after selecting complete bundles is explicit.

The repaired positive half uses four 512-row buckets: scarce-resource roads, zero-resource card-dependent roads, richer winning positions, and natural-root trade/build goals. The zero-resource cases conserve all bank cards and make card activation necessary. Constructed budgets are labeled as constructed; they are not presented as natural games.

## 2. Broaden ordinary states before fitting

Training source collection uses a fixed 256-game allowance. One third are reference-only games collecting all seats; two thirds use one frozen prior neural actor and collect only that learner seat. All three prior actors rotate. Opponents and reference-game behavior remain existing public-information policies; no private snapshot enters a policy.

The source collector keeps bounded phase/source reservoirs using observation hashes, without drawing from gameplay or policy RNGs. Half of every ordinary phase quota comes from reference trajectories and half from learner trajectories. Discards are additionally deduplicated by hand, rather than treating repeated visits to the same resource pattern as broad coverage.

The 2,048 ordinary rows allocate 256 each to setup settlements, setup roads, robber moves and complete discards; 128 each to pre-roll/card choices and robber steals; 736 to MAIN; and 32 to free-road choices. The existing phase weights remain unchanged: row counts improve coverage, not the mass assigned to a phase. Labels use the unchanged tactical-v2 observation-only heuristic. They are imitation suggestions, not professional annotations or proofs of optimal strategy.

Development and final ordinary sets use separate 96-game sources and 512-row quotas each. Natural early goals are retained only where the engine proves a legal trade/build continuation. These goals teach a building increase, not an invented PPO reward or guaranteed eventual game win. The legacy internal wins array denotes a positive supervised target in this bucket; it is not a terminal-win indicator. Reporting calls its score goal-set probability.

## 3. Separate the controls and require preservation

| Arm | Positive half | Ordinary half | Question |
|---|---|---|---|
| Prior | No additional fitting | No additional fitting | Preserved starting behavior |
| Thin legacy | Repeated historical root-oracle labels | Limited distinct examples, including 26 discard hands, repeated to equal row count | Matched continuation control |
| Broad legacy | Identical root labels to thin | Broader 2,048-row phase/source data | Effect of broader ordinary coverage |
| Repaired bundle | Complete useful routes, protected/card-dependent/early goals | Identical broad data | Effect of the combined teacher repair |

The repaired-versus-broad contrast changes a bundle of target scope, continuations and goal distribution. It is not a pure Pareto-cost ablation. The broad-versus-thin contrast shares positive labels and tests the ordinary coverage recipe more directly. It changes both the variety and the source composition: the thin control is more reference-biased, while broad data enforce equal reference/learner mass per phase. It cannot identify diversity alone as the cause of a difference.

Each fitted arm uses the same 4,096 row allowance, 48 passes, batch size 128, learning rate 0.0001, paired initialization and local shuffle recipes: 1,536 teaching optimizer steps per arm. Three fitted seeds give nine fits. Critics stay unchanged during actor teaching. The reader checkpoints deliberately have zero PPO counters; their separate teacher cursors record 1,536 additional fitted steps. A legacy actor-only tag can still contain untrained-v1, so checkpoint hashes, schema/architecture and actual teacher counters establish identity rather than that generic label. Last checkpoints are primary; intermediate snapshots diagnose learning rather than select favorable final scores.

The repaired actor must pass every development condition in every replicate before PPO is allowed: road categories at least 80% and no more than five percentage points below the better prior/broad control; card-dependent questions at least 80%; rich questions at least 90%; early goals at least five points above the prior; and ordinary phase likelihood preservation, with a separate strict discard tolerance. These are finite pilot-readiness gates, not deployment certification. An ordinary likelihood failure means less agreement with the fixed reference suggestion, which may have several good alternatives. It does not by itself prove a strategic mistake. The unchanged reference policy immediately prioritizes Road Building and Knight when legal; that is a reviewable heuristic, not an expert timing rule. Actual goal execution and matched full games must be inspected separately.

**There is no fallback PPO this time.** If any replicate fails, the experiment records why and skips all primary PPO updates. This follows the recommended order instead of practicing games with an actor that failed preservation.

## 4. Keep the simpler critic baseline

The existing actor-isolated calibration module remains unchanged. Stale, constant, frozen-feature ridge and eight-pass critic Adam are compared on completed learner outcomes, with each game receiving equal total weight. Each replicate uses 56 fitting games and 28 separate development games. Caps are reported and excluded from binary outcome fitting.

If the actor gate fails, critic fitting remains a clearly labeled diagnostic on the preserved prior actor; it does not authorize fallback PPO. Ridge remains a real comparison rather than being removed because Adam narrowly won the earlier development sample. Local fit times are recorded with their scope, including checkpoint I/O for iterative Adam. Unconstrained values are not displayed as calibrated win probabilities.

## 5. Conditional game practice and final evaluation

Only a passing repaired actor can start the primary no-PPO/plain-PPO/anchored-PPO comparison. Both updated arms share the selected calibrated critic, fixed starting actor and fresh optimizer/shuffle recipes. Each receives 28 balanced eight-game cohorts, covering both player counts, all seats and the greedy/frozen-original/greedy/random opponent slots. Terminal win reward and model-5 graph heads remain unchanged.

The anchor revisits the exact dataset used to fit that repaired actor. Unlike the previous prior-actor fallback, it does not introduce a different legacy-style dataset at the PPO handoff. Anchor RNG is committed alongside every PPO checkpoint. Reference and supervised records never become on-policy PPO rows.

All final game comparisons use fresh boards, all seats, greedy/random opponents, actual wins/losses/caps and candidate VP. Paired bootstrap intervals keep whole boards together and pool the three fitted-seed means within a board. Four planned greedy-win contrasts retain 95% and adjusted 98.75% intervals even if the PPO contrasts are skipped. Random wins, VP, ordinary likelihood and puzzle outcomes remain secondary. Rare wins and degenerate intervals are not proof of reliable strength or equivalence.

## Checks, rejected representations and efficiency

The first full suite passed 1,234 tests. Focused tests also cover resource/card tradeoffs, zero-material card necessity, bounded search exhaustion, source isolation, complete continuation labels, diverse hands and exact collection/RNG behavior. The final source and owned recipe were frozen after data and smoke checks. The final frozen-image suite passed all 1,234 tests in 397.29 seconds; all 122 Python sources passed lint and formatting.

An initial compact representation kept one witness per first action/cost. On 28 training-only fixtures it omitted 95 known frontier follow-up choices. It was rejected before any candidate fit: reducing proof storage is not worthwhile if it changes which useful moves are discouraged. The complete representation merges numeric rows by observation instead. Those fixtures are training diagnostics, not final-exam scores.

An initial 192-game source allowance produced 120 distinct learner discard hands against a 128-hand quota. Preparation stopped explicitly rather than silently repeating or relaxing the quota. The allowance was changed to 256 before freezing or fitting; the failed log is preserved. A unit fixture initially started after card activation because of its seeded phase rule; correcting the fixture ensured that the test actually examined the intended activation decision. No engine rule was changed.

All additions are offline. Search trees, privileged snapshots, proof checking and decision traces add no work to normal inference, engine steps or PPO. Old readers and old teacher functions remain necessary for historical checkpoints and matched controls. Verified task-created temporary helpers/runtime files were removed after their recipes and hashes were archived; trained models and raw results remain.

## Actual results

The primary job ran from 15:43:00 to 16:58:13 UTC and exited successfully, before its fixed 17:30 compute stop. All nine fits completed 48 passes and 1,536 optimizer steps each: 13,824 teaching steps total. The final checkpoint, rather than a selected best intermediate snapshot, determines each result. The independent accounting audit reconciled all 114 retained primary checkpoint files and all 5,376 scheduled game roles. The deeper optimizer, execution, critic, decision and statistical audits also passed.

Every repaired replicate failed at least one development condition. Replicate 0 failed the relative Longest Road threshold and ordinary ROLL/free-road likelihood checks. Replicate 1 failed ROLL, MAIN, free-road and card-dependent checks. Replicate 2 failed the relative Longest Road, ROLL and card-dependent checks. All passed the discard, rich-position and early-building conditions. **The primary run performed zero PPO updates.** The separate mechanical smoke exercised PPO code; its 84 roles and forced one-update arms are not strength evidence or primary training.

### Full games against fixed opponents

Each entry below combines three fitted seeds, 32 boards, both player counts and every learner seat: 672 roles per opponent per arm. All final games ended with a real winner; there were zero action caps. VP is the candidate's actual final score, including losses, rather than the winner's score.

| Actor | Greedy wins | Greedy win rate | Mean own VP against greedy | Random wins |
|---|---:|---:|---:|---:|
| Preserved prior | 3/672 | 0.45% | 3.452 | 384/672 |
| Thin legacy continuation | 15/672 | 2.23% | 4.460 | 547/672 |
| Broad legacy continuation | 16/672 | 2.38% | 4.265 | 529/672 |
| Repaired teaching bundle | 10/672 | 1.49% | 3.955 | 559/672 |

Continuing the legacy teacher already produced most of the descriptive gain over the prior. A comparison only against the prior would therefore exaggerate the evidence for the new coverage or route repair. The two planned comparisons provide the more relevant answer:

| Primary contrast against greedy | Difference in win rate | Whole-board 95% interval | Adjusted 98.75% interval |
|---|---:|---:|---:|
| Broad minus thin | +0.15 percentage points | [-1.04, +1.19] | [-1.34, +1.49] |
| Repaired minus broad | -0.89 percentage points | [-1.93, +0.30] | [-2.23, +0.60] |

Neither interval establishes improved greedy strength. The repaired bundle has fewer observed greedy wins than broad continuation, but the adjusted interval also does not establish a reliable loss. There are only 32 independent board clusters and wins are rare. These intervals are conditional on the three fitted seeds; they do not establish performance across all possible initializations or opponents. Random-opponent performance is a separate, easier endpoint. The repaired actor's 559 random wins do not imply strong greedy play.

The per-replicate broad-minus-thin greedy changes are -0.45, +2.23 and -1.34 percentage points. Repaired-minus-broad changes are -1.34, -0.45 and -0.89. The pooled result is therefore not concealing a consistently positive coverage effect. Raw records, per-replicate intervals and every board difference remain in summary.json and the case evaluation files.

### Transfer, preservation and the kinds of choices that changed

| Held-out diagnostic | Prior | Thin | Broad | Repaired |
|---|---:|---:|---:|---:|
| Scarce-road stochastic wins | 511/672 | 620/672 | 633/672 | 627/672 |
| Zero-material card-dependent stochastic wins | 67/336 | 124/336 | 146/336 | 202/336 |
| Early trade/build goals, argmax plus two samples | 12/252 | 10/252 | 6/252 | 60/252 |
| Rich-position stochastic wins | 1228/1344 | 1305/1344 | 1319/1344 | 1248/1344 |
| Complete discard mean joint NLL, lower is better | 2.813 | 2.945 | 2.262 | 2.245 |
| Ordinary MAIN reference argmax agreement | 51.45% | 52.90% | 58.33% | 29.53% |

Card-dependent argmax wins are 33/84, 43/84, 54/84 and 74/84 respectively. The repaired model therefore completes approximately 88% of these questions when always taking its highest-scored action, versus approximately 60% when sampling. Small probability leaks can compound across a multi-action plan; for example, three independent 85%-likely correct choices yield only about 61% complete-plan success. That is an illustration, not a fitted estimate of this model. It does not establish that deterministic full-game play would be stronger; the scheduled strength benchmark uses the same stochastic decoding for every actor.

The broader ordinary recipe improved held-out discard agreement substantially relative to thin continuation. The repaired bundle retained that improvement and taught more card-dependent finishes and early building sequences. It also weakened agreement on routine MAIN actions and did not pass the all-replicate readiness gate. These are descriptive diagnostics with repeated trials within boards; their denominators are not counts of independent boards, and they are not substitutes for the full-game strength test.

The final ordinary discard set contains 61 distinct hand patterns: 40 do not occur in training and 21 do. All final source boards and trajectories are held out, but it would be inaccurate to claim that every final hand vector is new. Training has 239 distinct hands across 256 rows; development also has 61. Joint NLL assesses the entire five-resource discard selection under the conditional decoder, not five independent card choices. The labels still follow the simple reference rule that discards from the most abundant resource, so improved imitation does not prove optimal resource preservation.

A post-hoc read-only decomposition gives a concrete view of the MAIN regression. Across the same 184 final MAIN states and three replicas, the reference suggests a bank trade in 41 states per replica. The repaired models' argmax choices trade in 103, 101 and 100 states. Broad models trade in 7, 7 and 11. The repaired bundle is much more trade-prone, while broad continuation is more inclined to end the turn. Neither reference agreement nor these action counts alone establish which individual trade is strategically best.

Most of the repaired-versus-broad MAIN imitation-loss increase comes from action type: mean type NLL rises from 0.503 to 0.945; the within-type component rises from 0.841 to 0.909. This is more specific than saying the network picks different road locations. The direction is consistent with a curriculum containing many explicit trade/build successes, but this bundled experiment does not isolate the cause. The repair is not simply adding the first positive card examples to these controls: broad already contains 83 positive card rows, while repaired contains 86. The contexts, necessity, complete continuations and broader goal mix change. Free-road phase loss mass also rises from about 10.52% to 20.19% of total teaching weight because the repaired positive set contains many more continuation states, even though ordinary phase weights stay fixed. This makes an intervention on the lesson distribution a real part of the comparison.

The ROLL diagnostics concern choices with more than one legal action, usually card decisions before rolling. The source teacher supplies no ordinary examples of voluntarily saving an available card and rolling instead: it prioritizes cards. On the final 32 ROLL states, the repaired argmax changes one Knight choice to Year of Plenty in every replica. On the eight final ordinary free-road states, all models choose a legal road; differences concern the selected road, rather than action type. These small, heuristic-labeled subsets require context review before calling a disagreement a strategic mistake.

The independently recomputed learning curves distinguish two failure modes. In replicate 0, thin-control discard training NLL improves from 3.356 to 1.937 while development NLL worsens from 2.828 to 3.138: fitting the limited hands does not transfer. Broad training changes discard training NLL from 3.045 to 2.199 and development from 2.828 to 2.104, which is consistent with a useful coverage repair.

The repaired MAIN regression appears even on its training examples. Replicate 0 MAIN training NLL rises from 1.485 to 1.684 while the combined weighted objective falls from 1.812 to 0.897. The other two repaired replicas also worsen MAIN training agreement. The optimizer is successfully improving the chosen combined objective while sacrificing this ordinary behavior; the issue is not explained solely by unseen-board overfitting. Weighted objectives from different curricula are not directly comparable because their positive target sets differ. These curves are post-hoc diagnostics and did not choose the final checkpoint.

### What the matched game traces show

The fixed inspection subset replayed the first two final boards, both player counts, seat 0, all four actors and all three fitted seeds: 48 existing roles, with no policy overrides. Every outcome and final fingerprint matched the original evaluation. This is an explanatory subset, not an additional strength sample.

Across these games, all 43 affordable settlement/city opportunities were taken. The bounded direct-engine inspection found no declined immediate winning action. This does not rule out missed multi-action plans or mistakes elsewhere, but it argues against explaining these particular losses mainly as refusing an affordable building or missing a simple final point. The actors mostly struggled to create enough opportunities.

| Actor, 12 inspected games each | Own production cards per game | Mean opponent production cards | Affordable building choices taken | Trades increasing nearest-purchase deficit |
|---|---:|---:|---:|---:|
| Prior | 31.25 | 70.75 | 6/6 | 2/44 |
| Thin | 43.33 | 72.10 | 16/16 | 9/64 |
| Broad | 49.25 | 78.50 | 11/11 | 12/72 |
| Repaired | 41.42 | 66.78 | 10/10 | 19/74 |

For repaired play, only 16 of 74 trades reduce that immediate material-deficit heuristic; 39 leave it unchanged and 19 increase it. This heuristic ignores some location/plan constraints and future effects. In particular, zero material deficit does not imply a legal building location. These counts flag decisions for review rather than certify that all such trades are bad. Game lengths and random trajectories also differ after policies make different choices, so production differences do not isolate opening placement as the cause.

A concrete replay is decisions/r0-repaired-3906000001-3p.jsonl. At step 119, turn 13, the actor has four ore, three wheat and one brick, trades all four ore for one sheep, and ends its turn at four VP. On turn 16 it trades four wheat for one ore, buys a development card, then trades four sheep for another ore and ends the turn. This resource churn is a useful long-term-planning example: the actor sells ore and later pays another expensive bank exchange to obtain ore again. It does not prove that holding the original ore would win the game; no counterfactual game was used to change this run.

Opening choices remain imperfect too. Four of the repaired actor's twelve inspected setups have no wheat production. Its mean chosen-versus-best-legal placement-potential ratio is approximately 0.732, similar to the thin control and below broad's 0.746 on this subset. That ratio is a public production heuristic, not an optimal placement oracle. The traces support reviewing economy, resource retention and trade plans alongside openings, rather than assuming that solving more late-game certificates will fix these losses.
### What remains difficult, and why

1. **A complete legal target set is only a first requirement.** Engine proofs establish that a supplied route works. A finite neural fit must still recognize the relevant resource, topology and phase conditions on a new board. Card-dependent transfer improves to 202/336, approximately 60%, which remains well below the 80% development requirement. There are only 19 distinct card-dependent training roots; repeating their 124 unique continuation observations to fill a 512-row bucket cannot create new positions.
2. **Near-term goals can distort routine behavior.** Early lessons prove that one legal bank trade enables a settlement or city at 2–6 own VP when no building is immediately affordable. They do not rank building sites, measure the lost future value of traded cards, or optimize the remaining game. The trade-heavy MAIN choices show why a higher early-goal score needs a preservation check.
3. **Reference quality remains limited.** More trajectories improve coverage, but a public heuristic can consistently teach premature card use or an unhelpful discard rule. Half-reference/half-prior-learner coverage also does not cover every state visited by the newly fitted actors. The current lessons have no professional-game labels.
4. **Action heads still share learned actor features.** The existing graph model has separate actor and critic towers, and calibration preserves actor tensors exactly. Within the actor, heads and phases share features and one legal-action softmax. Teaching one subset can therefore change other decisions. This is a plausible mechanism for interference; this trial does not prove that it is the sole cause or that another architecture would fix it.
5. **The benchmark still exposes weak strong-opponent play.** The best observed greedy count is 16/672. Better puzzle performance, higher random wins and an improved value fit cannot be treated as a solution to that weakness. This run deliberately provides no new PPO-strength claim, because PPO was not eligible.

## Critic results and the value of a simple baseline

The development-only selection chose ridge for replicate 0 and eight-pass Adam for replicates 1 and 2. The actors stayed bit-identical during calibration. Each critic was fitted on 56 completed games and selected on 28 separate games; this diagnostic used the preserved prior actor because the repaired gate failed. Those critic choices were not revised using final outcomes. Since no PPO ran, critic calibration did not change the actions in the four reported actor arms; actor-only inference ignores the value estimates.

An additional read-only audit replayed 336 already scheduled prior-actor roles on the first eight final boards, with 193,900 invariant-checked actions and no caps. It produced no new strength sample or fitting data for this run. Equal-game-weighted outcome MSE was:

| Critic | Held-out MSE |
|---|---:|
| Stale starting critic | 0.58756 |
| Constant training win-rate baseline | 0.21737 |
| Frozen-feature ridge | 0.14892 |
| Eight-pass neural Adam | 0.14549 |
| Development-selected method per replicate | 0.14711 |

The selected-minus-ridge MSE difference is -0.00181, with paired eight-board 95% interval [-0.00534, +0.00153]. This does not establish an advantage over ridge. Ridge fitting took 2.02–2.46 seconds per replica, compared with 38.78–42.78 seconds for the eight-pass Adam workload. Those are local workload timings, including cloning and iterative checkpoint I/O; they are not isolated linear-algebra kernel benchmarks. Keeping ridge is justified by its low cost and competitive error on this subset.

The selected critic still has limitations. Its setup-state MSE is 0.23330, worse than the constant baseline's 0.21737, and approximately 16.22% of weighted predictions fall outside [0,1]. Values are unconstrained return estimates, not literal calibrated probabilities. Post-hoc clipped-MSE values are retained as diagnostics only: no clipping rule, critic reselection or new PPO run was introduced after seeing them. A better average critic fit does not show that the actor plays better.
## Efficiency, verification and reproducibility

The application/test source additions are two Python files: scripts/route_curriculum.py and tests/test_route_curriculum.py. The frozen experiment and archived verification recipes are separate research artifacts under output. All 120 pre-existing Python files remain byte-identical to the task's starting snapshot. The engine, model architecture, action and observation schemas, terminal-win reward, collector and PPO update mathematics are unchanged. Board geometry IDs, no adjacent red tokens, ports, manual joint discards and public-information boundaries remain covered by the existing suite.

The new work improves offline data construction and diagnosis; it does not claim a faster engine step or neural forward pass. Distinct-cost Pareto comparisons avoid comparing repeated route permutations, while complete witnesses preserve label coverage. Identical observations merge into numeric rows. Bounded phase/source heaps retain the desired examples instead of keeping every source observation. Source collection and proof searches remain outside inference and PPO experience. Actor-only fitting reuses the existing batched learner and skips unused critic/entropy work. No host package was installed and no new dependency was added.

The committed primary-run clock records 4,509.47 seconds, about 75.2 minutes. Recorded teacher passes sum to 1,658.30 seconds, about 27.6 minutes. The actor has 259,103 parameters and the independent critic 194,695: 1,815,192 float32 parameter bytes in total. Saved teacher Adam tensors occupy 2,073,144 bytes. These payload counts exclude Python, RNG, optimizer containers, activations and allocator overhead. Sampled cgroup cumulative peak reached at least 743,415,808 bytes, approximately 709 MiB, including runtime/cache; sampling does not establish the exact ultimate peak. The primary container had a 3 GiB limit and was not OOM-killed.

These are real local workload timings, with a brief lightweight helper smoke overlapping early teaching. They are not isolated method-speed benchmarks or evidence about GPU scaling. Avoiding an ineligible PPO stage also avoided spending the conditional game-training allowance on a model that had failed the agreed checks.

Independent verification completed all of the following:

- The frozen build and final 1,234-test suite passed; the same 122 Python files passed final lint, formatting and in-memory host compilation. The standalone guide generator passed its focused unused-name check. No guide PDF was regenerated and the viewer was not changed.
- All 114 primary checkpoints were reconciled for strict model identities, schemas, hashes, optimizer counters, teacher shuffle recipes, unchanged actor/critic scopes and final-checkpoint selection. Every development gate was independently recalculated; the primary has no PPO directories or updates.
- Pre-fit data verification checked 448 source games and 155,896 invariant actions, all 3,072 public heuristic labels, nine full source policy/RNG replays, 20,210 positive witnesses over 38,816 actions, and 735 legacy follow-up actions across 241 free-road states.
- Exact bounded replay reproduced 2,112 teaching optimizer steps, critic Adam continuation and an independent ridge SVD calculation. All replayed model, Adam and shuffle tensors matched; no extra candidate model was saved. No primary PPO replay is claimed because PPO did not run; separate smoke checks covered the mechanical PPO/anchor path.
- Independent scalar calculations checked 2,784 ordinary-action likelihoods, including 384 complete conditional discards; maximum absolute difference was 1.45e-6. Direct engine/policy/RNG replay covered 56 existing final roles and 31,187 invariant actions, with unchanged model and global Torch RNG. Every logged final goal turn was regraded: 14,112 turns and 29,284 invariant actions.
- The held-out critic check covered 336 existing roles and 193,900 actions; matched decision inspection covered another 48 role replays. These checks overlap the scheduled examination and must not be counted as additional independent strength samples.
- Independently reconstructed whole-board statistics agreed on all 150 reported intervals to at most 3.30e-16. The 95% and adjusted 98.75% primary intervals, per-replicate results, true wins/losses/caps and candidate VP all reconcile with raw records.
- All 1,819 prior checkpoint hashes, four copied inputs and the original u350 checkpoint are unchanged. The 1,576 registered new layouts regenerate and are disjoint from the conservative 2,389-layout pre-fit exposure registry. Additional seen smoke seed layouts are recorded separately. Registered separation does not assert that every historical unrecorded board or every hand pattern is different.

Two verification-helper issues were corrected without changing the frozen application or experiment. The first goal-audit smoke failed because its reconstruction loop retained a stale Decision after stepping; advancing that local variable fixed the helper and the repeated smoke passed. The first full accounting helper also re-inflated an entire compressed observations array for each 256-row critic batch. That read-only attempt was stopped, its recipe/log/ledger preserved, and immutable arrays were cached once per split. The repaired accounting audit completed in about 90.6 seconds. This is an efficiency repair to verification, not a change in training calculations or an independently measured speedup factor. Original attempts and repair hashes are retained.

The authoritative frozen application image is sha256:240abd0ee34e030f3f424f2c12301855f5c62efa30db4885d26978050f8b1cca. protocol.json contains every source/input hash and fixed recipe; data/manifest.json identifies the common lessons and provenance. No final result was used to change fitting, select a checkpoint, increase allowances or promote a model.

Main artifacts under output/route-coverage-20261018 are run/comparison.json, summary.json, checkpoint-audit.json, retention-summary.json, deep-audit.json, fit-curves.json, critic-heldout-audit.json, decision-inspection.json, context-diagnostics.json, performance-summary.json, preservation.json and final-checks.json. Full matched traces are in decisions/. The frozen experiment.py, all models, raw labels/proofs/results and logs are preserved. Temporary helper code and runtime files are removed only after hash-verified archival; the cleanup receipt records the exact scope. Historical model readers, controls and documentation sources remain necessary for these retained experiments.

Cleanup verified and archived 25 exact helper/runtime files in runtime-archive/temporary-helpers.zip, with a SHA-256 manifest and per-member recheck before deletion. It saved logs and identities for 23 exact owned exited containers before removing them. All 114 primary weights were rehashed afterward and matched. All smoke weights, inputs, data, recipes, raw results and logs remain. The initial awake-process cleanup check conservatively rejected a path-separator mismatch; exact PID/creation/script identity was checked and path normalization repaired before retrying. No unrelated process or container was stopped. The temporary awake helper is stopped and no persistent power setting was changed. See cleanup.json and the archived attempt receipts. Training and verification are finished; no training-related computer-awake requirement remains. The existing game viewer was left untouched.

## What I recommend next

These are proposed follow-ups, not additional fits or hyperparameter changes made during this run.

1. Review the matched trade/card/discard examples and distinguish a useful trade from a reflexive trade. Add labels for when to preserve a playable card, when to roll, and which building goal improves the economy. Use reviewed expert examples where available; keep source approval and whole-game splits. Existing final boards and diagnostics are now exposed and must not be reused as an untouched selection exam.
2. Generate more genuinely distinct card-dependent roots within the same finite row budget. A dedicated training seed family that starts before card activation would avoid the current 19-root bottleneck. Keep complete known continuations and resource conservation, and reserve new boards before fitting.
3. First compare stochastic and argmax decoding with fixed weights on a small fresh board set, using preset decoding choices and no temperature selection on this exposed exam. Then, in a separate controlled fit, test a narrowly controlled preservation method with the same teacher and data: for example, compare full-actor fitting with a constrained head-only or frozen-backbone update and a reference-policy preservation term. Evaluate phase behavior and actual outcomes separately. This is a smaller, more informative next experiment than increasing graph depth or width immediately.
4. Retain constant and ridge critic controls. Calibrate and compare them only on games produced by the actor that would actually enter PPO; choose on development data, then audit held-out outcomes without reselection.
5. Reopen bounded PPO only after every new candidate replicate passes the fresh transfer and preservation gate. Anchor to the exact teaching data used by that candidate, retain the no-PPO control, use true terminal wins, and preserve final-checkpoint primary. No model from the current run is promoted automatically.

## Plain-language explanation

We gave the bot a better practice book: more varied ordinary situations, several valid ways to complete a plan, and examples where using the free-road card is necessary. We compared it with a bot that simply continued practicing the older lessons for the same number of updates.

The better practice book helped discards and some short plans. It also produced a much stronger preference for trading on the same ordinary positions, with resource-churn examples that need review. The bot became better at the particular trade/build exercise without becoming reliably stronger against the greedy opponent. Since the preservation checks caught those regressions, the planned next round of full-game PPO practice did not start.

The useful outcome is a more precise diagnosis and a reproducible, cleaner teaching pipeline. The next job is to improve which decisions the teacher recommends and preserve normal play while learning those lessons. We should continue measuring complete games as well as individual exercises.