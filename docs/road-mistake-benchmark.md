# Road mistake inspection and the next frozen-policy benchmark

Status: complete, independently audited and cleaned up within the authorized 2.5-hour budget. The graph models show no established greedy-opponent win advantage over the dense controls. They improve on those controls against random opponents, but trail the historical PPO reference. Whole-turn inspection also shows that several apparent puzzle mistakes are alternate winning routes.

## What this work is testing

The previous architecture comparison found that graph message passing combined with shared location-specific action scorers transferred constructed winning decisions much better than the dense controls. That result did not establish strong play against greedy opponents: it included only eight independent game-board seeds, and wins against greedy were rare.

This follow-up asks two narrower questions. First, what do the remaining road-related errors actually look like? Second, does the graph model's advantage survive a substantially larger, fresh fixed-opponent game benchmark?

No model is trained, selected, promoted, repaired, or retuned in this task. The seven candidates are the three existing graph-head final checkpoints, the three paired dense-head final checkpoints, and the original PPO checkpoint. Keeping their weights fixed lets the experiment assess the models that produced the earlier results.

The user's total budget is 2.5 hours, beginning 2026-10-18T00:34:40Z. The reporting deadline is 03:04:40Z, or 11:04 p.m. America/New_York on October 17. The recipe stops starting evaluation chunks at 02:24:40Z to reserve forty minutes for verification and reporting. The budget is a cap, not a requirement to use every minute.

## What changed in the project

All new executable work is confined to the task's offline output directory, output/road-benchmark-20261018. The existing engine, observations, legal masks, neural networks, collector, PPO updater, inference defaults, and checkpoint readers are unchanged.

The new experiment recipe reconstructs previously scored road questions and executes the existing frozen-policy evaluator on new boards. A separate audit recipe checks the accounting and replays a bounded matched subset through the engine. Debug state snapshots and expensive branch exploration remain outside ordinary inference and training.

This is a measurement improvement, rather than another architectural change. It provides evidence for the next teaching intervention without adding permanent cost to future RL rollouts.

## Inspection method: choosing a move versus executing a plan

The inspection reconstructs all four relevant categories on 56 training boards, 28 development boards, and 28 previously scored examination boards:

- Longest Road can win now.
- Road Building can win through a bounded sequence.
- A road would only tie the incumbent's Longest Road; another action wins.
- Road Building is a distractor because an award tie would not transfer ownership.

That is 448 reconstructed positions, evaluated with all seven fixed models. Each position must match its saved state/RNG fingerprint, observation, legal mask, and engine-derived winning labels. The previously scored examination is now a diagnostic resource. It is not described as a new untouched test, and its outcomes do not change this task's weights or fresh-game protocol.

For each question, the report retains the chosen action, its probability, all viable first actions, award holder, every player's public road length, the chosen action's resulting road length and score, and a bounded sequence of the model's highest-probability choices.

There are three distinct measurements:

1. **First-choice correctness.** Does the model's highest-probability action belong to the engine-proved winning set?
2. **Sequence correctness.** If it continues choosing its highest-probability action, does it finish the bounded winning plan?
3. **Sequence probability.** Under the model's actual stochastic distribution, what is the total probability of completing any engine-proved winning card/free-road continuation?

For a two-road card sequence, the probability of one path is the probability of choosing the card multiplied by the conditional probability of each road. The report sums over all successful paths in the bounded tree, rather than using just one witness. Legal alternatives remain in each softmax denominator.

This calculation concerns the existing bounded tactical objective: an immediate deterministic win or a Road Building continuation of at most two free roads. It does not claim that every choice outside this tree loses the eventual game. A nonwinning city or trade can still have longer-term value, even when it declines an available immediate win.

The independent audit uses a different implementation: it enumerates typed legal engine actions directly, computes a float64 NumPy softmax, and sums terminal/free-road branches without using the diagnostic winning tree or public tactical teacher.

## What the road inspection found

Evaluating 28 previously unseen Longest Road positions with the three graph-head replicates gives 84 model/position cases; 67 match the old immediate-win certificate. Of the 17 first-action mismatches, six choose a road that does not increase the longest route, and eleven choose a Knight instead of an immediately winning road. These are certificate misses, not seventeen demonstrated lost games.

Some mismatching actions have high predicted probability. For example, replicate 0 chooses edge 67 with probability 84.70% on seed 4282000004, four players, seat 1. Its longest route remains four. Edges 57, 64, or 70 would instead claim the award and win from eight victory points. The later whole-turn diagnostic confirms a real opportunity-conversion failure in this selected case.

Replicate 1 supplies a different example on seed 4282000011, four players, seat 1. It already has a length-five route, but another player holds a tied length-five award. Extending with edge 24, 33, or 39 would take the award and win. The model instead chooses Knight with probability 85.62%; the engine confirms its score remains eight.

The tie questions match the old immediate-win certificate on 80 of 84 rows. On seed 4282000025, replicate 1 builds edge 27, extending its route from four to five. Another player already holds length five, so the incumbent keeps the award and the bot remains at eight points. Knight wins immediately. However, the whole-turn diagnostic shows the bot then plays Knight and wins anyway. The first-action mismatch alone therefore does not prove that it misunderstood the tie rule.

### A card answer can pass while its continuation fails

There are nineteen unique taught Road Building positions that begin before the card is played. Evaluating all three graph models gives 57 model/position cases. Their first choices pass 45 of 57 checks, but their complete highest-probability free-road sequences win only 36 of 57. Their mean probability of completing the bounded winning plan is approximately 57.1%.

The paired dense-head models make this distinction especially clear: they pass all 57 first-choice checks, but complete only 14 of the 57 highest-probability sequences. Their mean sequence probability is approximately 16.7%. Learning to select the card is much easier than reliably selecting both useful roads afterward.

One reproducible free-road-certificate miss is replicate 0, seed 4280000043, three players, seat 1. It has eight points and a length-four route; another player holds length five. It chooses Road Building, with probability 72.93%, then edge 24 and edge 33. Both leave its longest route at four. The card matches the target, but these two free roads do not complete the short winning certificate.

The saved engine witness instead plays edge 6 followed by edge 2. The first extends its route to five, which only ties the incumbent; the second extends it to six, transfers the award, and wins. Summing all bounded winning free-road paths gives only a 0.91% total plan-success probability for this case, despite the 72.93% probability of selecting the correct card. Conditional on playing the card, its free-road completion probability is only 1.25%.

~~~mermaid
flowchart LR
    A["Eight points; own route four; incumbent five"] --> B["Play Road Building"]
    B --> C["Bot: edge 24; route stays four"]
    C --> D["Bot: free edge 33; route stays four; eight points"]
    D --> G["Bot: paid edge 39; route five"]
    G --> H["Bot: paid edge 40; route six; ten points and win"]
    B --> E["Proved plan: edge 6; route five; incumbent keeps tie"]
    E --> F["Proved plan: edge 2; route six; ten points and win"]
~~~

The graph models perform better when these questions already begin inside the free-road phase: on the 37 training positions evaluated with three models, 109 of 111 first choices and 109 of 111 complete highest-probability sequences succeed. Their mean sequence probability is about 90%. This difference makes continuation coverage and conditional decision reliability concrete next targets.

On the previously unseen Road Building questions, the graph models pass 70 of 84 first-choice checks and also complete 70 of 84 highest-probability sequences. There is no additional argmax-sequence loss in that particular old examination sample. The lower stochastic sequence probability still matters. The sequencing problem is directly observed in taught and development contexts; it should not be overstated as a universal extra failure in every split.

These results support testing broader, connected teaching trajectories. They do not establish that enumerating every continuation is necessary, or that the current architecture cannot learn the rule.

### Important correction: a failed certificate is not necessarily a failed turn

Before interpreting the preceding measurements as lost winning opportunities, I froze an additional diagnostic on the four already selected old synthetic examples. Each uses one highest-probability rollout and 128 stochastic rollouts, with a maximum of 32 own actions. A trial stops at an actual candidate win, the end of its turn without a win, or an explicitly reported action cap.

This is an exploratory inspection of selected fixtures. The fixture's engine RNG is copied unchanged for each trial; policy RNG seeds are fixed in advance. The results are conditional on these synthetic states and their chance histories. They are not independent boards, a new strength benchmark, or grounds for picking a trained seed.

| Selected example | Highest-probability turn | Stochastic same-turn wins |
|---|---|---:|
| r0, 4280000043: takes a different four-road route after the card | Wins after five actions | 105/128 |
| r0, 4282000004: chooses a nonextending road instead of winning | Ends turn at nine points without winning | 27/128 |
| r1, 4282000011: plays Knight before the winning road | Wins after four actions | 120/128 |
| r1, 4282000025: ties the road award before playing Knight | Wins after two actions | 128/128 |

No trial reached the 32-action cap. The first example is the strongest correction to the initial interpretation: 0.91% measures completion of a particular class of free-road winning plans. It is not the bot's chance of winning that turn. After spending the free roads on edges 24 and 33, its highest-probability policy pays for edges 39 and 40 and wins. Its sampled same-turn win rate is 82.0% in this fixed fixture.

In the second example, the diagnosis remains a real missed opportunity. The policy spends its two road resources on edges 67 and 61, neither extending the longest route. It plays Knight, moves the robber, steals, upgrades a city, buys a development card, and ends at nine points. A single different first road would have won immediately. The sampled bot ends the turn without winning in 101 of 128 trials.

The other two examples recover reliably: Knight is followed by the winning road, or a tied road is followed by the winning Knight. Those are slower routes to the same terminal objective, rather than demonstrated strategic failures.

This changes the recommendation. We should evaluate successful behavior across a turn and teach goal-consistent alternatives, rather than require the model to reproduce one short certificate or one preferred first action.

### Teaching coverage, weighting, and the certificate's scope

The independent data audit found 125 distinct successor observations along engine-proved winning witness paths from the taught Road Building positions. None appears in the actual 896-row training mixture. This checks one witness per viable first action, rather than claiming to enumerate every possible successor. It is a concrete coverage gap, not proof that the network must memorize all successors.

All 38 Road Building questions that start in MAIN across the three old splits also have a verified paid-two-road winning alternative. Removing the card from the saved witness and paying normally for its two roads still produces a legal win. The old oracle deliberately explores immediate wins and free-road continuations; it does not explore consecutive normal paid builds. Its positive labels are valid, but its excluded actions are not an exhaustive list of strategically losing choices.

The 448 tactical rows are also uneven across response families:

| Tactical target family | Rows with that family |
|---|---:|
| Knight | 168 |
| Road | 149 |
| Settlement | 56 |
| City | 56 |
| Road Building card | 19 |

Thus Knight has about 8.8 times as many tactical target rows as the card. Equal tactical/ordinary total weight does not balance rare response families. This is a plausible contributor to card selection difficulty, not an established cause: the dense controls fit the card choice on all 57 taught card-start model/position checks despite the same imbalance.

The ordinary half is balanced across eight phases. Its 232 ordinary MAIN rows together receive only 6.25% of total training loss weight; each has weight about 0.241. In comparison, 374 tactical MAIN rows receive about 41.74%. Six ordinary free-road rows receive 6.25% of total weight, with weight about 9.33 each, while 37 tactical free-road rows receive about 4.13%.

Phase balancing was intended to preserve rare skills such as complete discards and robber choices. The tradeoff is that ordinary resource-to-building decisions have little total weight and very limited unique-game coverage. The counts motivate a controlled curriculum/weighting comparison; they do not prove that changing weights alone will solve the problem.

### Why strong puzzle scores do not imply a complete game strategy

The graph and dense models were initialized fresh for the previous comparison. Each learned from the same 896 unique actor lessons: 448 constructed tactical positions and 448 ordinary positions sampled from sixteen teacher games. They repeated this mixture for 512 passes. Repeating those frames produces many updates, but does not create additional independent game situations.

Neither design then received PPO game practice, because the predeclared development gates failed. Their independent critics were also not trained during actor-only teaching; the critic is skipped in the present evaluation and therefore cannot explain these action choices.

The original checkpoint has a different, longer PPO training history. It is useful as a practical reference, but a difference from it cannot be attributed just to graph versus dense representation. The graph-versus-dense-head comparison is the matched-data, matched-teaching comparison.

These distinctions matter for the next intervention. Recognizing a win when placed at eight points is different from learning how to grow a two-point opening into a winning economy. Full-game replays check whether that earlier progression is the larger bottleneck.

## Larger benchmark protocol

The new game benchmark uses 64 fresh board seeds, 4290000000 through 4290000063, instead of eight. Actual board layouts must also be distinct from the earlier experiment's 168 recorded layouts; seed-range separation alone is not accepted as that check.

Every fixed model plays every seat in both three-player and four-player games against both greedy-v1 and random-v1 opponents. This produces 896 roles per model and 6,272 total roles. Each opponent contributes 448 roles per model: 192 three-player and 256 four-player games.

The candidate samples actions stochastically, as in the previous benchmark. The evaluator uses policy seed 17, batch size eight, and the unchanged 5,000-atomic-action cap. Reference policies and engine chance use their existing separate RNG streams. Equal seeds align starting boards and schedules; different choices can still lead to different subsequent chance trajectories.

The primary endpoint is the true win-rate difference against greedy between graph-head and dense-head models, averaging the three paired training replicates. The historical original checkpoint is a second prespecified reference. Its training history differs from the fresh imitation-trained models, so that comparison is a practical reference rather than a controlled estimate of architecture alone.

Random-opponent wins, own final victory points, player-count/seat results, and each individual replicate are secondary diagnostics. Victory points are reported alongside real wins and do not replace the win objective. A cutoff is neither a win nor a fabricated terminal loss.

Uncertainty is computed by resampling whole board seeds, keeping every seat/player-count role and the paired replicate mean together. The report uses 20,000 bootstrap samples. It includes ordinary 95% intervals and adjusted 97.5% intervals for the two prespecified greedy-win contrasts. Secondary endpoints remain descriptive; this adjustment is not presented as covering every reported table.

The estimate is conditional on three already fitted models per design. More board seeds reduce uncertainty about these models' performance across boards; they do not supply dozens of independent training replicates.

## Benchmark results

All 6,272 roles completed with actual winners and zero action caps. The raw reports reconcile to 1,910 candidate wins, 4,362 candidate losses, and 3,595,483 accepted atomic engine actions. The combined win total mixes different opponents and is an accounting check, not a single strength rating.

| Fixed model group | Wins against greedy | Win rate | Mean own VP against greedy | Wins against random | Win rate |
|---|---:|---:|---:|---:|---:|
| Graph heads, three replicates | 12/1,344 | 0.89% | 3.70 | 902/1,344 | 67.11% |
| Dense heads, three replicates | 13/1,344 | 0.97% | 3.49 | 637/1,344 | 47.40% |
| Original PPO reference | 1/448 | 0.22% | 3.73 | 345/448 | 77.01% |

Every individual model has 448 games per opponent:

| Model | Greedy wins | Random wins |
|---|---:|---:|
| Graph r0 | 3 | 291 |
| Graph r1 | 1 | 293 |
| Graph r2 | 8 | 318 |
| Dense r0 | 4 | 206 |
| Dense r1 | 3 | 232 |
| Dense r2 | 6 | 199 |
| Original | 1 | 345 |

The primary comparisons remain inconclusive:

| Graph win-rate change against greedy | Estimate, percentage points | 95% whole-board interval | Adjusted 97.5% interval |
|---|---:|---:|---:|
| Versus dense heads | -0.074 | [-0.893, +0.744] | [-0.967, +0.818] |
| Versus original | +0.670 | [-0.074, +1.339] | [-0.149, +1.414] |

For the matched dense comparison, ten boards favor graph, ten favor dense, and forty-four tie after averaging the three replicates. This does not demonstrate a greedy-win advantage. The higher graph win count relative to the historical original is also too uncertain to establish an improvement. Selecting graph r2 because it won eight games would violate the all-replicate protocol.

The random-opponent result is clearer as a secondary finding. Graph heads exceed the matched dense controls by 19.72 percentage points, with a 95% whole-board interval of [15.48, 24.03]. They trail the historical original by 9.90 points, with interval [-15.18, -4.61]. The original's different training history prevents attributing that latter difference solely to architecture.

Graph mean own VP against greedy is 0.206 above dense, with a secondary 95% interval [0.045, 0.365]. It differs from the original by -0.028, with interval [-0.243, 0.179]. A small score difference has not translated into a demonstrated greedy-win advantage.

The full-game progression picture is weak: graph finishes at four or fewer points in 998 of 1,344 greedy matches (74.26%) and at seven or more in only 99 (7.37%). Final score is not peak score because awards can be lost; the replay sample below measures peak score separately.

The previous eight-board graph random-win estimate was 139/168, or 82.74%. The new 64-board estimate is 67.11% for the same weights. This is a revised estimate from a broader sample, not a training regression. No model update occurred between the measurements. It reinforces why the earlier small game sample could not support a broad playing-strength claim.

## Game-level mistake inspection

The audit replayed the first two fresh benchmark seeds, both player counts, seat zero, against greedy, for every model: 28 games total. Final state plus complete engine/policy RNG fingerprints, action counts, real winners, and own VP match the original batched evaluation. Every replay state passed invariants.

All 28 action logs were exported and separately replayed from their saved actions, reproducing the final engine-state/RNG fingerprint. Repeating the audit produced byte-identical action logs. A further resource analysis uses those saved actions with no additional neural inference.

Across the twelve graph replay games:

| MAIN decision condition | Decisions |
|---|---:|
| Lacks the resource combination for either a settlement or a city | 501/536 |
| Has building resources, but no legal building action | 24/536 |
| Has an affordable legal settlement/city action | 11/536 |

Of 364 graph End Turn choices, 354 occur without a building resource combination and ten with resources but no legal building. None ends a turn while a legal affordable building is available. Only one graph road is chosen while a building is available. The public tactical verifier finds no available guaranteed winning decision in these twelve played trajectories.

Only two of the twelve graph games reach a peak of at least seven VP. Therefore, late-game certificate misses cannot by themselves explain the losses in this sample: the bot usually lacks access to a building and rarely reaches a finishing opportunity. The useful next target is converting resource income into development and points, with attention to trading and expansion access.

These counts describe decision visits, not independent games or proof that each nonbuilding move is wrong. A player can legitimately save resources for a card, and different agents visit different states. The sample contains only two board seeds and cannot causally separate opening quality, resource balance, trade planning, blocking, discard decisions, and longer-term strategy.

Opening gross pips alone do not explain the gap. In this small replay sample, graph averages 8.75 gross production pips per settlement placement, versus 7.50 for dense and 7.38 for the original. However, four of twelve graph openings have no ore production and two have no wheat production. Ports, trading, resource diversity, the robber, and scarcity matter; a high pip total or a missing resource is not an optimality proof.

This investigation consequently does not support the blanket diagnosis that the graph bot usually passes up ready buildings. It also does not establish that initial placements alone cause its losses. An opening-only policy intervention would require its own fresh, controlled comparison.

Policies still receive only their existing observation and legal mask. Debug snapshots are used afterward for verification and explanatory reporting, not supplied as hidden inputs.

## Choices, alternatives, and efficiency

A larger evaluation was preferred to another training run because the previous greedy wins were too sparse to support a confident strength claim. All three model seeds are retained instead of selecting the best-looking replicate. The new benchmark is fixed before outcomes, so inspecting old mistakes cannot alter its weights or selection rule.

The existing evaluator, legal masks, collector, and checkpoint loading are reused. Candidate-only records bound temporary rollout storage, and each completed seed chunk is committed before its arrays are released. Actor-only inference skips the independent critic; evaluation records remain explicitly unsuitable for PPO.

Single-thread Torch inference and existing batch-eight scheduling preserve the previously tested CPU path. No GPU, graph library, compilation, architecture expansion, or new engine cache is introduced. This task does not claim to have measured an optimal training batch size or improved PPO throughput.

The diagnostic tree intentionally uses isolated state copies and invariant checks. Those costs buy inspectable proofs and source/RNG isolation; they do not become an added cost in normal model rollout collection.

A purely first-action score was rejected as sufficient evidence of successful Road Building. The new sequence metric directly tests the missing behavior. A single successful witness is also insufficient for probability accounting, so all viable bounded branches are included.

The sequence score itself was then checked against the larger objective. It correctly measures its certificate class, but misses recoveries through normal paid builds or another card. The same-turn diagnostic was added before interpreting those selected failures as lost turns. It is reported separately from the prespecified fresh-board strength test.

Changing the primary benchmark's sampling temperature, adding an automatic winning-move override, or teaching from the newly exposed benchmark would create different agents and confound the comparison. None is done. Argmax is used only for explaining the selected old fixtures, not as a replacement strength result.

The worker's Docker UTC start-to-exit duration is approximately 35 minutes 36 seconds. It executes 3,595,483 engine actions within the existing single-Torch-thread CPU path, under a four-CPU quota and a 4 GiB memory limit. The memory limit is not a measured peak. Per-model monotonic evaluation durations are saved separately in the raw reports.

Different models create different trajectories and game lengths. Their wall times do not isolate neural kernel speed, and no optimizer runs here, so these are not PPO-training throughput measurements. The prior spatial report contains the separate fixed-input inference cost comparison.

The new output directory is already excluded by Docker and Git ignore rules. Detailed debug snapshots, branch searches, bootstrap calculations, and saved game inspection add no production rollout cost. Resource inspection reuses the verified action logs without another neural forward pass.

## Verification and preservation

Preflight: all 1,209 Python tests passed in 382.10 seconds; application lint passed and all 112 application/test Python files passed formatting. Fourteen additional smoke roles passed with invariants enabled and no cutoffs. Diagnostic recipes passed lint, formatting, and compilation.

Final verification completed:

- Every one of the 6,272 scheduled roles appears exactly once, in the committed schedule, with matching checkpoint, environment, policy tag, player count, opponent, seat, seed and progress identity.
- Independent win/loss/cap, player/opponent group, own-VP and action totals reconcile to the saved reports.
- All 34 pooled/per-replicate intervals are independently rebuilt from integer per-board role totals. Maximum absolute discrepancy is about 6.66e-16.
- Seventy-four model/position probability checks enumerate 3,672 deterministic branches independently. Maximum probability discrepancy is about 2.29e-7, below the prespecified 2e-6 numerical tolerance.
- Twenty-eight direct neural game replays match final complete engine/policy RNG fingerprints, accepted-action counts, winners and own scores, with per-state invariants. This is a bounded matched subset, not independent action-by-action reexecution of every primary role.
- Each of the 28 saved action logs separately reconstructs its final engine-state/RNG fingerprint. A repeated audit produces byte-identical action logs.
- The four same-turn fixtures contribute 512 stochastic trials and four argmax trials, with source state, model tensors and Torch RNG preserved. Turn endings and the explicit 32-action cap are distinct from complete-game losses.
- Resource/site diagnostics replay those same 28 logs without neural inference and match all final engine fingerprints.
- All 112 application/test source hashes, all 162 earlier primary checkpoint hashes, the original checkpoint, and 30 prior teaching-data files remain unchanged. All 199 earlier saved checkpoint files remain present. No new trained checkpoint is produced.

One audit helper cleanup treats floating differences below 1e-12 as ties when counting favorable boards. This corrects descriptive zero labels caused by subtracting floating means; it changes no win totals, effects or confidence intervals. The first audit, its source and logs are preserved alongside the final independent integer-total verification.

The frozen application image is sha256:73c5365a97314ef9d23b40a6a08fea114ccdc2c0c8b4319812b03ce9fb2d19d8. The main experiment recipe and its protocol hash remain unchanged throughout the run.

Cleanup is complete. Three verification sources, including the initial and final audit versions, were hash-verified inside verification-recipes.zip before removal. Their generated bytecode, three empty runtime locks and the empty cache directory were removed by exact path/hash. The owned exited benchmark container was removed only after its log/state were preserved. The frozen experiment recipe, every raw report/progress file/action log, prior inputs, checkpoints and application image remain. Unrelated containers and the existing viewer were untouched.

## Recommended next experiment

Keep the architecture fixed for the next investigation. The evidence identifies clearer issues in the teaching objective, coverage and distribution than it establishes a need for additional network complexity.

1. **Repair the competency measure.** Grade whether a bot actually converts a winning opportunity before ending its turn, alongside explicit action caps and actions-to-win. Keep immediate/free-road certificates as useful diagnostics. A different winning route should pass the main goal test.
2. **Version a goal-consistent teaching set.** Include connected successor states and verified paid/free alternatives on new training/development boards. Preserve the old data. Keep same-mask award contrasts, but do not reinterpret exclusions from a narrow oracle as proof of strategic failure.
3. **Broaden ordinary resource-to-point teaching.** The bot spends many lessons at eight points while usually finishing greedy matches below five. Add diverse ordinary games and development situations covering resource combinations, trade goals and expansion access. Test ordinary MAIN weighting against the current phase-balanced mixture, retaining rare-phase coverage. Change one factor at a time where possible so improvement can be attributed.
4. **Run a short, matched teaching comparison before PPO.** Keep all three model seeds, a dense control, comparable data/update budgets, untouched development boards and a new final game set. Check complete-turn success and ordinary/discard competence together. Only after the revised development gates pass should actor-frozen critic calibration and a bounded PPO retention handoff be tested.

This is a proposed follow-up, not training performed in this task.

## Plain-language explanation

Some of our earlier quiz questions were too strict about the route to a win. The bot might fail the preferred two-free-road plan, then pay for two useful roads and win anyway. That can be inefficient, but it is different from throwing away a win. One other inspected case really does waste its road resources and end the turn without winning.

The bigger test shows that the graph bot still wins fewer than one in a hundred games against greedy. It usually finishes around four points, so knowing a finishing trick at eight points is not enough. In the inspected games, it usually lacks the resource combination for another building; it is not repeatedly ignoring ready buildings.

The next step is therefore to teach and measure complete successful behavior, with much better coverage of ordinary development, while keeping the current architecture as a research candidate. The new benchmark gives no reason to replace the original default or launch a longer training run automatically.

## Main artifacts

- [Frozen benchmark protocol](../output/road-benchmark-20261018/protocol.json)
- [All-model results and paired intervals](../output/road-benchmark-20261018/summary.json)
- [Independent audit](../output/road-benchmark-20261018/audit.json)
- [Four concrete source examples](../output/road-benchmark-20261018/case-examples.json)
- [Same-turn protocol](../output/road-benchmark-20261018/turn-inspection-protocol.json) and [results](../output/road-benchmark-20261018/turn-inspection.json)
- [Resource/site analysis](../output/road-benchmark-20261018/resource-progression.json)
- [Action logs](../output/road-benchmark-20261018/replays)
- [Input preservation](../output/road-benchmark-20261018/preservation.json)
- [Worker log](../output/road-benchmark-20261018/run.log)
- [Helper cleanup](../output/road-benchmark-20261018/cleanup.json) and [completion](../output/road-benchmark-20261018/completion.json)
