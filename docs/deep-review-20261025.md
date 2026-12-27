# Catan decision, architecture and efficiency review - October 25, 2026

**Status: the fixed compute phase has stopped; the comparison is partially complete. All teaching evaluations finished, but eight decoder cases and two public-reference benchmarks did not. Completed-case verification, detailed recommendations and cleanup are finished. The benchmark itself remains explicitly incomplete.** Main project: `C:/Users/david/Documents/Coding/Catan`.

The human requested an independent deep review through 9 a.m. Eastern. On October 25 New York uses EDT: reporting stops at 2026-10-25T13:00Z. Candidate and secondary diagnostic computation stop at 12:00Z, reserving an hour for verification/reporting. These are hard limits, not permission to add training until time runs out. No model is automatically promoted.

## Questions and evidence boundaries

A weak bot can have a correct simulator, a mathematically correct learning algorithm and an ineffective training design. Those are different problems. This review checks rules/ownership, information boundaries, graph/action-head design, teachers and schedules, objectives, execution, value estimation and end-to-end cost separately.

The key distinction is **recognizing a funded winning opportunity versus building the economy that creates one**. Earlier studies repeatedly improved the former while finishing ordinary greedy-opponent games with few points. Another graph layer is not automatically the right response.

A valid engine proof establishes that a particular short plan works. It does not establish that the resulting lesson mix teaches strong full-game play. Better critic MSE does not mean the actor chooses better moves. Lower supervised loss means the chosen objective is being optimized, rather than proving that objective captures good Catan strategy.

## Original roadmap versus implementation

I read all 37 pages of the unchanged original guide and inspected its graph/symmetry figures. The following is a **paraphrase of the roadmap**, qualified by current implementation and evidence:

- Validate a fast engine, then observations/actions, PPO and evaluation; use graph-aware inputs and spatial heads; consider search later.
- Separate rules from learning, share graph structure across locations, use the acting player's perspective, and compare with fixed opponents.
- Treat GNN strength, twelve-way augmentation and simulator-dominated runtime as promising expectations.

The first two sets remain useful. The last set requires evidence and contract checks. Today's network is a six-round heterogeneous graph with independent actor/critic towers, rather than the guide's small illustrative vertex network. The current profile spends substantial time in actor inference, with engine stepping much smaller. Only **three** of the hex graph's twelve rigid symmetries preserve this project's exact nine fixed port slots: identity, 120 degrees and 240 degrees. Other transforms need an explicit geometry/port or input-domain contract; they are not twelve interchangeable engine states under the present schema.

The guide suggests initially exposing full hands. This project instead uses own/public observations. Keeping that boundary is appropriate for an agent intended to learn from public play. Partial observability is a learning challenge, not a reason to leak private hands into a policy or search evaluator.

Implementation details improve on the pseudocode: complete manual joint discards; separate turn owner and discarder; exact shortages/awards; terminal versus cutoff accounting; same-seat temporal links; schema versions; the number-token identity bit; safe masked probabilities and zero-entropy forced moves. The guide remains a roadmap, not a specification or empirical strength guarantee. It was not edited or regenerated.

## Retrospective decision register

The original numbered register is [project-decisions.md](project-decisions.md). Its dated deferrals describe earlier milestones. This table covers its decision ranges and later learning choices. Historical motives are reported where documented; other reasons are architectural consequences, not invented recollections.

| Decisions | Assessment and course |
|---|---|
| D01-D09: layers, generated geometry, stable IDs, constrained setup, ports | Keep. They support replay, fast lookup and structured networks without regenerating geometry. No adjacent red tokens means no 6/6, 6/8 or 8/8 edge neighbors. Four generic and five specific ports retain separated slots. The port pattern qualifies spatial symmetry. |
| D10-D18: small arrays, inputs, RNG, copies and owned mutation | Keep. Functional branching and exclusively owned in-place games serve different uses. Immutable Board/Geometry sharing with isolated arrays/full RNG avoids both normal-play copying and branch contamination. No evidence makes undo or a wholesale native rewrite the next priority. |
| D19-D27: phases, setup, production, discards, robber, wins/caps | Keep. More throughput obtained by skipping choices or counting caps as wins would invalidate learning. |
| D28-D36: card inventory/history, fresh cards, pre-roll play and effects | Keep. Cards are implemented; old roadmap deferrals are historical. Legal timing and what a teacher recommends doing with a card are separate questions. |
| D37-D42: exact trails, blocked roads, incumbents/ties, VP and own-turn victory | Keep exact refereeing. A learned road score may be approximate; the rules and verified tactical targets must not be. |
| D43-D49: relative normalized observations, schemas, encoders, batching | Keep the interface. Test richer information as an ablation. The actor retains no explicit goal or full event history between decisions. That is a possible ceiling, but the greedy reference is also stateless; missing memory alone cannot explain the student/reference gap. |
| D50-D52: action catalog, masks, conditional discards | Keep catalog and joint-discard semantics. Shared spatial heads concatenate into one global softmax, which merits a family-level diagnostic. This differs from a learned hierarchical type/location policy. |
| D53-D60: invariants, oracles, profiling, rejected optimizations | Keep. Separate code correctness, target coverage, statistical coverage and strength. A sampler can pass all game invariants while omitting a learner role. |
| D61-D62: dead work, retained evidence, documentation boundary | Keep. Historical readers serve preserved checkpoints/controls; deleting them does not accelerate the current actor. Archive temporary auditors after receipts, preserving models, data and frozen recipes. |
| D63-D67: bounded viewer/API and manual choices | Keep. Viewer state is not learner state. Finishing an experiment does not silently change the viewer's selected model. |
| D68-D71: staging, environment before PPO, conditional scaling/search | Keep the incremental approach. The human requested cards/awards earlier than the initial roadmap. Bounded offline proof searches exist; full hidden-information multiplayer MCTS and negotiated player trading remain separate work. |
| Original MLP/self-play baseline | Retain as a practical reference and reader. Strong random performance did not imply strong greedy play. A fresh fixed original reference is included here; different training histories preclude an architecture-only causal comparison. |
| Public resource-memory and VP-progress reward ablations | Retain optional implementations/evidence. A short negative or inconclusive study does not prove an idea useless or justify its default cost. |
| Economic features and first ordered graph | Their names are not demonstrated improvements. Earlier paired studies did not establish stronger greedy play. Graph structure with ordered flattening differs from shared spatial scoring/invariant pooling. |
| Spatial heads and independent actor/critic features | Keep as the current controlled candidate, with dense/older controls. Constructed-position transfer was useful evidence, not proof of robust strength. Ordinary actor tasks still share features and normalization. |
| Shortest targets, connected plans and Pareto alternatives | Keep executable witnesses and known continuation coverage. The shortest action sequence is not the only useful target. A nonterminal trade/build certificate is not necessarily a good full-game recommendation. |
| Phase-balanced teaching | Expose its tradeoffs. Equal phase mass and a 50/50 goal/ordinary split are objectives, not natural game frequencies. Combined loss can improve while MAIN behavior worsens. |
| Replay protection and PPO continuation | Preserve tested machinery/controls. Earlier replay protected skills better than plain PPO without establishing greedy strength. This review runs no PPO. |
| Critic calibration | Keep constant/ridge controls. Calibrate for the actor/opponent mixture being studied. Linear outputs are return estimates, not automatically calibrated probabilities. Test trained actor features in a distinct critic without changing actor tensors. |
| Retention, provenance and promotion | Keep final checkpoints primary and preserve milestones/Adam/shuffle. Earlier bounded retention prevented locating the first bad update. Generic untrained-v1 tags are insufficient provenance; schemas/hashes/actual counters are authoritative. No favorable final-exam checkpoint is substituted. |
| Professional replays | Keep reviewed source approval and whole-game splits. No professional data enters this review. Expert labels should address economy/card timing, and spectator-only facts must not become policy inputs. |

## What the network actually does

The policy receives a 1,505-float observation and separate legal mask. Local records cover 19 tiles, 54 vertices and 72 edges; 110 remaining features describe own/public context. Opponent hand composition, unknown cards and future RNG are not neural inputs.

Model-5 graph_heads projects each node kind into 24 features, passes six message rounds, and combines mean/max summaries with global context into width 301. Shared scorers produce road, settlement, city and robber logits; other heads handle trades, turn actions, victims and cards. Concatenating them gives 254 scores and **one** masked softmax. A separate prefix-conditioned head chooses five discard counts, whose conditional logs sum to the joint choice probability.

The critic owns a separate graph tower/value head. There are 259,103 actor and 194,695 critic parameters: 453,798 total, or 1,815,192 float32 parameter bytes before buffers, gradients, optimizer and runtime overhead. Independence protects actor tensors during calibration. Common clipping/optimizer schedules can still couple a future PPO update; separate features do not remove every training interaction.

Weight sharing avoids unrelated meanings for every absolute vertex ID. It does not provide a multi-turn planner, make teacher choices optimal or guarantee learning from a small workbook. Six rounds/pooled context are choices, not an exact future-road solver. The diagnostics test trained-weight relabeling and local gradients instead of assuming more width/depth fixes the problem.

### Why action-family behavior is tested

With equally scored legal actions, many roads receive more total flat-softmax mass than a single End Turn. Learned scores can compensate, so this is a possible inductive-bias issue, not proof of a broken policy.

The fixed decoder subtracts log(number of legal actions in the family) before sampling/argmax. Uniform scores then give each available family equal mass. This is a preset zero-shot diagnostic, **not** a trained hierarchical policy or default replacement. Failure does not reject a learned hierarchy; success needs fresh confirmation. Discards are unchanged, and these evaluation records cannot enter PPO.

Full ordinary-action KL preserves the old distribution. Family-marginal KL preserves category frequencies while allowing locations within categories to change. At coefficient one, ordinary one-hot cross-entropy plus full KL equals, up to a constant, teaching an equally weighted mixture of the label and old distribution. It is not free protection of every skill.

## Confirmed source-collection and symmetry findings

The ordinary collector alternates player counts, chooses reference games every third index and derives learner seat from the same index. These formulas interact. Of 512 new source games, 341 are learner-controlled: three-player seat 1 has 85 and seat 2 has 85; seat 0 has none. Four-player seats have 43, 42, 43 and 43. Each actor is tied to only one represented three-player seat. Reference games still contribute all seats, so this is a conditional learner-state coverage hole, not absence of every seat-0 label.

A tested arithmetic prototype advances a counter only for learner games. For learner index k and A actors:

```
players = 3 + k % 2
j = k // 2
actor = j % A
seat = (j // A) % players
```

Reference games have their own counter. Finite checks cover every actor/role combination for 1, 3, 6 and 8 actors at 512 games. The prototype is **not substituted into the frozen comparison or installed as the default**. The next dataset version should adopt and test this correction before more collection. This review does not establish how much of the win deficit it causes.

The rigid-symmetry test independently maps all vertices/edges through six rotations and six reflections. The graph admits them, but the fixed port-slot set admits only three. A future augmentation function therefore needs state/action/port contract tests instead of an assumed twelvefold multiplier. Mathematical joint relabeling of network inputs, relation buffers and outputs is a different property.

The public teacher also breaks ties by canonical action index. A no-fit diagnostic measures exact-label agreement, agreement with equal maximum-pip heuristic choices, and behavior under a valid 120-degree transform. Equal heuristic scores do not certify equal strategic value. These checks distinguish arbitrary tie choices from evidence that an equivariant model cannot understand the board. [Structural receipts](../output/deep-review-20261025/structural-audit.json) retain the exact schedule and mappings.

The distinction can be structural. If a teacher chooses action a on one board but a different, unmapped tied action on its rotation, an exactly equivariant probability model cannot assign probability one to both labels. On that deliberately paired example, the average negative log likelihood is at least log(2) when the two mapped labels differ. This is a conditional compatibility argument, not a claim that all current training rows occur in conflicting pairs or that equally scored placements are equally strong. Set-valued or distributional targets over justified alternatives address a different problem from adding neural capacity. Deterministic argmax tie breaking can itself depend on ID, so this probability-loss statement is not a universal 50% accuracy bound.
## Completed representation and teaching-objective checks

All 24 graph models passed the joint input/relation/output relabeling check; the largest logit error was 9.54e-6. The six-round network therefore exhibits the intended mathematical equivariance on this bounded check. That does not prove sufficient capacity or strong strategy. Node dispersion decreases through the rounds but remains nonzero; that statistic alone does not diagnose harmful oversmoothing or justify adding/removing layers.

Of 128 ordinary setup settlement/road questions, 43 have tied maximum integer-pip scores, and the heuristic teacher disagrees with its mapped choice on 18 valid 120-degree rotations. The original MLP has a mean rotation logit error of 24.13 versus roughly 3-5e-6 for the graph models. This confirms a difference in spatial consistency, not a controlled playing-strength advantage. Across the three priors, exact teacher agreement is 17.19% and maximum-pip-set agreement 23.70%; New ordinary reaches 32.81% and 41.93% respectively. Even after allowing heuristic ties, opening/expansion decisions remain weak. Those equal-pip alternatives are not certified equally strategic. [Teacher/rotation records](../output/deep-review-20261025/teacher-ambiguity.json) preserve all questions and outputs.

The common-objective local gradients provide more specific evidence than the statement that everything is a capacity problem. At the final Mixed models, early-goal versus ordinary-MAIN actor gradient cosines are -0.949, -0.932 and -0.881. These sampled hypothetical updates point in strongly opposing directions. Ordinary-only final models instead have +0.526, +0.514 and +0.481 under that same hypothetical question. This is local evidence of objective interference, not a causal proof about every update, every row or a past PPO run. Frozen-backbone treatment still permits competing output-head updates; stopping backbone learning is not complete task isolation.

The fixed replicate-0 curves below use identical common training and development questions. All arms start at training MAIN NLL 1.485 and development MAIN NLL 1.566. Lower NLL means assigning more joint probability to the teacher's choice; it is not a win rate.

| Treatment | Common training MAIN NLL at pass48 | Development MAIN NLL at pass48 |
|---|---:|---:|
| Mixed | 1.745 | 1.997 |
| Ordinary | 1.154 | 1.338 |
| New ordinary | 1.206 | 1.199 |
| Heads | 1.615 | 1.759 |
| Full KL | 1.509 | 1.683 |
| Family KL | 1.541 | 1.733 |
| New card | 1.695 | 1.912 |

Mixed can worsen MAIN even on previously seen training examples, so that regression is not simply an unseen-board generalization problem. Ordinary teaching shows the same architecture can improve those decisions. Full/family KL and freezing features reduce some regression without eliminating it in this replicate. More card roots do not by themselves protect ordinary MAIN choices. The complete three-replicate ordinary/puzzle/game results remain the relevant comparison; these predetermined curves do not select an earlier checkpoint. [Gradient/representation receipts](../output/deep-review-20261025/architecture-diagnostics.json) and [fixed milestone curves](../output/deep-review-20261025/fit-curves.json) provide the detail.

## Frozen comparison: what changes and what stays fixed

Application image: sha256:240abd0ee34e030f3f424f2c12301855f5c62efa30db4885d26978050f8b1cca. Its 122 application/test Python files match the starting manifest. The [protocol](../output/deep-review-20261025/protocol.json) fixes recipes, seeds, objectives and allowances. Original u350 remains SHA256 67a0ad501d00b5031e3e53f3f87383f96a21b1224ce812907bf6f29d8c1de8a2.

Each of seven arms starts from each of three preserved graph priors. It receives 4,096 rows, 48 passes, batch size 128, learning rate 0.0001, Adam epsilon 0.00001 and clipping 0.5: 1,536 optimizer steps per fit, 32,256 across 21 fits. Two Torch threads were chosen by a cost-only pilot. All fitting ends before final-exam scoring; pass 48 is primary.

| Arm | Controlled question |
|---|---|
| Mixed | Continue the exact earlier repaired goal/ordinary mixture. |
| Ordinary | Remove goals and repeat the old 2,048 ordinary rows to keep the row/update allowance. This changes goal/ordinary allocation, not just data size. |
| New ordinary | Use 4,096 fresh ordinary rows from 512 games involving frozen broad/repaired actors and reference trajectories. Coverage, source distribution and phase row counts change together; weights remain explicit. |
| Heads | Same Mixed data; freeze actor graph tower and independent critic, training spatial/global/discard heads. |
| Full KL | Mixed plus coefficient-one ordinary flat-action KL to the exact prior. Complete discard teaching remains; no full joint-discard KL is claimed. |
| Family KL | Same treatment, preserving only ordinary action-family marginals. |
| New card | Replace only the old 512-row card-dependent bucket. All other Mixed rows/targets stay fixed. Whole-root closure selects 81 fresh roots and 511 unique observations, with one repeated row. |

New ordinary has 223 distinct discard hands in 256 rows; the older set had 239. It would be inaccurate to claim every diversity measure increased. This tests broader contexts and more examples in other phases, rather than simply doubling distinct hands. Development/final ordinary each contain 512 rows and 59 distinct hands. Preparation executes 704 source games and 250,207 invariant-checked actions. Natural winning-decision sets contain 109 development and 100 final roots, checked against typed-engine targets.

Evaluation uses 32 fresh boards, both player counts, all seven seats and random/greedy opponents. The 21 fits plus three priors produce 10,752 roles. Six preserved broad/repaired actors each use four fixed decoders, adding 10,752. Greedy/tactical references add 448. A fixed original reference adds 448 **secondary** roles: 22,400 scheduled review roles before verification replays. It was added to the secondary plan before final scores. Different histories preclude an architecture-only causal interpretation.

Twelve planned primary contrasts use true wins/all scheduled greedy roles, with 95% and Bonferroni-adjusted 99.583333% whole-board bootstrap intervals. Seats, player counts and all three replicas remain together inside each board cluster. Per-replica results are also reported. Random wins, own final VP, caps and diagnostic scores are separate endpoints. Thirty-two clusters and rare wins leave substantial uncertainty; degenerate empirical bootstrap intervals do not prove equivalence or absence of an unseen rare effect.

The separate critic plan fixes six ridge fits: three seeds and two feature sources, penalty 0.001, old 56-game training/28-game development sets. One keeps existing critic features; the other copies trained actor features into a **distinct** critic before fitting its readout. No actor change, selection, clipping or PPO follows. Held-out checks replay only the prior actors' existing 1,344 final roles, not additional strength games.

The [analysis plan](../output/deep-review-20261025/analysis-plan.json) records its original pre-fit freeze and pre-final amendment. Secondary outputs cannot alter candidate training. A quiet secondary worker starts after all fits and uses separate output paths with primary run/inputs/data mounted read-only; independent final verification follows the successful primary exit. This uses spare inference-time CPU without making concurrent operational timings an isolated speed benchmark.

## Efficiency evidence

Measurements use the local AMD Ryzen 7 7730U and frozen CPU image, with bounded Docker resources. They are not GPU/cloud or across-hardware claims. Pre-existing desktop services were left alone. Isolated method comparisons precede candidate fitting; operational timings are separate.

| Test | Observation | Decision |
|---|---|---|
| Same 32 greedy-opponent games, 8 versus 16 active games, three alternating repeats | Median 13.55 versus 10.88 seconds; complete game/RNG fingerprints identical | Use 16 for evaluation: 19.7% less time here. This does not enlarge an eight-game PPO cohort or mean sixteen training rows. |
| Full teaching pass, 1/2/4 threads, cost-only pilot | Mixed 7.48/5.83/6.13 seconds; heads 3.43/2.75/3.27; full-KL 10.12/8.12/9.24 | Use two for teaching. Small pilot, not one globally optimal thread count. |
| Inference thread/batch sweep | Extra threads hurt small calls; large batches differ | Keep one inference thread. Neural callback size is smaller than active-game count because only one seat is neural. |
| Broadcast/fused two-dimensional/einsum aggregation | About 0.277/0.268/0.316 ms at the tested shape; matching outputs/gradients | Keep established broadcast. A small kernel difference does not justify an end-to-end replacement. |
| Frozen actor tracing | Compile about 0.92 seconds; median matched games 11.32 to 8.84 seconds, with exact bounded RNG matches | Useful cost prototype only. Reject production integration of this tracing route: the installed PyTorch warns it is unsupported on Python 3.14 and freeze is deprecated. |

The sampled profile has about 2.31 of 4.99 cumulative seconds in actor forward calls, versus 0.46 in environment stepping and 0.78 in encoding. These are overlapping call trees, not values to add indiscriminately. Engine stepping does not dominate this graph workload. Simulator rewrites, GPU spending and graph-library additions therefore need workload evidence. [Raw profiles](../output/deep-review-20261025/profile.json) and [method costs](../output/deep-review-20261025/method-profile.json) preserve repeats and numerical checks.

Freezing a trace captures weights; it cannot silently survive a policy update. Observed compilation amortizes after roughly twelve games here, so recompiling every eight-game PPO cohort could cost more than it saves. The profiler captured explicit PyTorch warnings that torch.jit.trace/trace_method are unsupported on Python 3.14+, torch.jit.freeze is deprecated, and Python shape checks can become constants. Passing these bounded batches does not remove that compatibility risk. This specific tracing implementation is therefore rejected for production. A future supported compile/export benchmark must repeat the end-to-end tests, own an immutable checkpoint, preserve validation, version itself by checkpoint/schema/device and retain exact sampling/discards.

The profile also counted 1,680 forced flat choices among 2,848 candidate decisions. The current sampler avoids random draws for these choices but still forwards their observations through the network. Bypassing those actor calls during actor-only evaluation is a concrete future supported optimization to test; it has not been benchmarked or installed here. Training still needs the relevant value/trajectory rows, so deleting forced transitions or skipping required critic estimates would change the algorithm. Changing batch shapes can also change floating-point scores, requiring complete episode/RNG checks.

KL treatments perform additional actor work. Their quality and speed are separate. If useful, reusing a prepared actor output across ordinary/tactical/regularization losses is a next optimization, checked for outputs, gradients and complete discards. It was not substituted into the frozen fit. Enlarging a statistical cohort, changing exploration, dropping forced rows or changing update frequency is not a pure implementation speedup.

### Full-run cost and memory boundaries

The 1,008 logged teaching passes total 9,533.30 seconds, about 158.9 minutes. This includes teacher fitting, scope checks and checkpoint serialization in each recorded pass; it is not a clean optimizer-only measurement. The initial approximately 100-minute projection from short cost pilots was too optimistic. Final game duration also changes with policy behavior. Fewer primary contenders and a representative full workflow timing are important efficiency improvements for the next study.

The 147 retained primary checkpoint files occupy 480,074,769 bytes (about 457.8 MiB); ten copied input checkpoints occupy 20,143,571 bytes, and six critic-probe checkpoints occupy 11,458,242 bytes. These are stored artifacts, not simultaneous live model memory. Float32 model parameters alone occupy 1,815,192 bytes before buffers/gradients/Adam/runtime. Containers have a 3 GiB limit and no observed OOM flag, but this run did not record a reliable primary peak-RSS/cgroup measurement; the limit must not be reported as measured peak use.

The isolated bind-versus-container serialization benchmark was skipped when its 12:00Z diagnostic deadline passed. Consequently this study cannot assign the pilot/full-run timing gap to storage, Windows bind mounts or thermal effects. Those remain possible operational factors, not verified causes. The existing repeated end-to-end batching profile is the supported speed finding; training quality and collection speed remain separate.

## Actual completed game comparisons and the incomplete boundary

The outer 22,347-second timer ended the primary with exit124 at Docker timestamp 11:59:01Z. Its recorded start is 05:47:33Z; those wall timestamps differ from the nominal timer by about 59 seconds. The cause of that clock/timer discrepancy is UNCONFIRMED. At inspection the absolute 12:00Z bound had also passed, so the job was not resumed or extended. All 21 fits, all 24 teaching/prior evaluations and 16 of 24 decoder evaluations finished. The eight replicate-2 decoder cases and both public-reference benchmarks did not finish. Their missing results are listed explicitly; preserved partial cursors do not become complete replicates.

Accounting reconciles **17,920 complete neural roles plus 448 original-reference roles = 18,368 completed review roles**, against 22,400 scheduled. Of these, 10,752 cover all teaching/prior models and 7,168 cover the sixteen completed decoder cases. The original model is a separate fixed reference. The 1,344 critic replays duplicate existing roles and do not increase the strength sample. No three-replicate decoder contrast is complete. This is a partially completed comparison, not a completed twelve-contrast study.

All six teaching contrasts are complete, with all three replicates and 32 fresh whole-board clusters. The originally planned twelve-test adjustment is retained even though only six pooled primary contrasts can be reported. An independent raw-record reconstruction checks all 288 available pooled/per-replicate metric intervals, agreeing within 3.89e-16. Repeated seats/player counts and fitted replicates are averaged within each board, rather than counted as independent boards.

| Treatment | Greedy wins /672 | Greedy win rate | Mean own VP vs greedy | Random wins /672 |
|---|---:|---:|---:|---:|
| Prior, no further teaching | 5 | 0.74% | 3.457 | 413 |
| Mixed goal/ordinary | 22 | 3.27% | 4.235 | 569 |
| Ordinary only | 47 | 6.99% | 4.876 | 577 |
| New ordinary | 33 | 4.91% | 4.549 | 537 |
| Frozen backbone / heads only | 3 | 0.45% | 3.312 | 444 |
| Full-action KL | 8 | 1.19% | 3.839 | 532 |
| Family KL | 18 | 2.68% | 4.244 | 576 |
| New card roots | 17 | 2.53% | 4.153 | 573 |

All completed teaching games terminated with a real winner; none hit the action cap. Losses are roles minus true wins, not games where the candidate happened to have fewer VP at a cutoff. The [accounting summary](../output/deep-review-20261025/summary.json) retains per-case counts, all untested contrasts and raw board differences.

| Planned change | Greedy win-rate change, percentage points | 95% whole-board interval | Adjusted 99.5833% interval |
|---|---:|---:|---:|
| Mixed to Ordinary | +3.72 | [+1.34, +6.25] | [+0.45, +7.59] |
| Ordinary to New ordinary | -2.08 | [-4.76, +0.45] | [-6.10, +1.49] |
| Mixed to Heads | -2.83 | [-4.46, -1.34] | [-5.21, -0.60] |
| Mixed to Full KL | -2.08 | [-3.72, -0.60] | [-4.61, 0.00] |
| Full KL to Family KL | +1.49 | [+0.30, +2.68] | [-0.15, +3.27] |
| Mixed to New card | -0.74 | [-2.23, +0.74] | [-2.98, +1.49] |

**Ordinary-only teaching outperformed the Mixed recipe in this preplanned comparison.** Its greedy wins are 13/224, 23/224 and 11/224 versus Mixed's 6/224, 7/224 and 9/224. All three replicate differences are positive: +3.13, +7.14 and +0.89 percentage points. The adjusted pooled interval excludes zero. This is evidence for this particular allocation change, conditional on these starting policies, opponents and boards. It does not make a 6.99%-win bot strong, establish a universal ordinary-only curriculum or replace a fresh confirmation test. No checkpoint is promoted.

The Ordinary contrast removes goal rows and doubles exposure to the old ordinary rows while keeping total rows and optimizer steps fixed. It therefore establishes a benefit for that allocation change, not a clean separation between harmful goal gradients and insufficient ordinary practice. The local gradient evidence supports an interference mechanism but does not independently quantify its causal share. A future matched-exposure control must state which compute or total-row allowance it changes.

Freezing all backbone features is faster per pass but clearly worse than Mixed on this endpoint. It is not a free retention fix. Full KL reduces some ordinary-label regression but does not yield a playing-strength improvement; its adjusted win interval reaches zero. Family KL is numerically better than full KL, with an adjusted interval that still crosses zero. Neither method is justified as the new default by this experiment. The new-card and new-ordinary primary greedy contrasts are also inconclusive after adjustment.

### What the learning diagnostics add

Final pooled ordinary MAIN NLL is 1.466 for Prior, 1.964 Mixed, 1.299 Ordinary and 1.244 New ordinary. MAIN category NLL changes from 0.479 Prior to 0.919 Mixed versus 0.390 Ordinary; much of the Mixed regression is therefore category selection, not only choosing a location inside the correct category. On 552 shared MAIN questions across three models, argmax chooses a bank trade 272 times with Mixed versus 33 with Ordinary; End Turn is chosen 69 versus 255 times. These are descriptions on the common question set, not proof that all 272 trades are bad.

New ordinary obtains better teacher likelihood and opening pip agreement than Ordinary but has fewer actual wins. Its source mix, collection coverage and phase row counts change together, so this does not prove that more data is harmful. It shows why teacher imitation, source-state distribution and real playing strength must remain separate measurements. A source-coverage correction is still necessary; it was not tested as an isolated win intervention here.

Complete discard NLL improves from 2.995 Prior to 2.455 Mixed, 2.503 Ordinary and 2.432 New ordinary. These are full five-count joint probabilities, not independent card probabilities. Choosing only the lowest discard NLL would not select the best current game result. Family preservation does not include an invented joint-discard KL.

The new-card bucket expands from 124 to 511 unique observations, but held-out card-dependent turn completion is 73/84 argmax and 106/168 sampled versus Mixed's 70/84 and 112/168. It does not demonstrate improved transfer, even before claiming game strength. Ordinary-only has a real tradeoff: 46/84 and 47/168 on those card-dependent questions. In contrast, it retains near-perfect completion on many already-funded city/settlement/road opportunities, including 168/168 sampled city, settlement and road-building-win questions. Funded tactical exercises and card-dependent activation are distinct skills, and neither substitutes for building a good economy.

### Fixed decoder findings are explicitly incomplete

Only replicates 0 and 1 finish all four decoders for both source policies. Each listed count below is out of 224 greedy roles per replicate; there are zero caps. These are descriptive completed-replicate results, not the missing three-replicate primary contrast.

| Source / decoder | Replicate0 greedy wins | Replicate1 greedy wins |
|---|---:|---:|
| Broad stochastic | 5 | 7 |
| Broad argmax | 4 | 8 |
| Broad normalized stochastic | 8 | 8 |
| Broad normalized argmax | 1 | 3 |
| Repaired stochastic | 2 | 4 |
| Repaired argmax | 2 | 5 |
| Repaired normalized stochastic | 2 | 1 |
| Repaired normalized argmax | 1 | 3 |

There is no basis to switch every policy to argmax or the fixed family correction. Broad random-opponent wins also fall from 188/186 stochastic to 123/151 argmax and 97/129 normalized argmax. Evaluation cost is behavior-dependent: the first Broad case takes about 243 seconds stochastic and 336 seconds argmax, under operational conditions. Sampling mode changes decisions and trajectories, so those durations are not a pure inference-kernel speed comparison. The missing third replicate remains a real limitation.

The original fixed u350 wins 2/224 against greedy and 156/224 against random, with mean greedy own VP 3.513. That is a useful historical reference, not a matched architecture-only experiment: training histories, objectives and weights differ. No claim that graphs alone caused the Ordinary result follows from comparing them.

## Matched decision inspection: what still goes wrong

The game verifier independently replays all 100 available scheduled check roles as scalar policies, with 38,959 engine actions, invariants, complete game/policy RNG identities and unchanged model/global Torch state. All 100 match; no batch fallback is needed. Eight missing decoder cases remain explicitly unverified, rather than making complete=false disappear. Fifty-two of those games have matched public/own-information action traces:32 teaching games, 4 original-reference games and 16 decoder games. This is a bounded inspection on the first one/two boards and seat0, not a representative new strength sample.

Across the 52 traces, the bot takes 56 of 57 affordable building opportunities, with one declined by Heads. It takes the one proved immediate win that occurs. These results do not support the explanation that routinely refusing obvious final buildings is the main remaining problem in this subset. They do not certify every choice optimal, and the single immediate-win opportunity is very little evidence about general tactical reliability.

| Four matched teaching games, replicate 0 | Own produced cards/game | Mean opponent produced cards/game | Bank trades | Rebuy a resource sold within 3 own turns |
|---|---:|---:|---:|---:|
| Prior | 43.25 | 63.92 | 17 | 2 |
| Mixed | 41.25 | 60.13 | 20 | 3 |
| Ordinary | 47.25 | 71.00 | 14 | 2 |
| New card | 49.25 | 63.58 | 33 | 9 |

Even the leading Ordinary recipe has no initial wheat production in all four of these selected games, as does Mixed. Its produced resource income remains below opponents'. The original model has initial wheat in these games but still plays weakly and makes 42 trades across its four traces, so missing wheat is not a complete explanation either. Initial production balance and subsequent conversion/planning both merit review. Different actions change later trajectories and RNG consumption; the matched initial seeds are not a causal intervention that holds every future die/resource event fixed.

Three concrete, fully matched examples remain reviewable:

- [Ordinary, seed2619000000, three players](../output/deep-review-20261025/decisions/r0-ordinary-2619000000-3p.jsonl), step 240 / own-turn 22: trade 4 wheat for 1 brick, changing the hand from0wood/0sheep/4wheat/0brick/1ore to0/0/0/1/1. The nearest material deficit rises from 1 to 2; it also rebuys a recently sold resource. The sampled action has12.9% behavior probability, so this is not evidence that it is always the top choice.
- [New card, same seed/player count](../output/deep-review-20261025/decisions/r0-newcard-2619000000-3p.jsonl), step 161 / own-turn 17: trade 4 sheep for 1 wheat, changing2/4/1/0/0to2/0/2/0/0. Nearest material deficit rises from 1 to 2; sampled probability is30.5%. This may fund a different future plan, which the simple deficit measure does not evaluate.
- [Original, same seed/player count](../output/deep-review-20261025/decisions/original-2619000000-3p.jsonl), step 82 / own-turn 9: trade 4 wheat for 1 brick, changing0/1/4/1/2to0/1/0/2/2. The nearest deficit rises from 0 to 1, and the chosen trade has95.4% behavior probability. This is a stronger preference signal than a rare exploratory draw, while still not a proof of its long-term cost.

Resource order in these arrays is wood, sheep, wheat, brick, ore. The nearest-gap diagnostic ignores legal building locations, future dice, expansion and opportunity costs. A rebuy flag is a prompt for review, not proof of a bad action. No identical own-information state repeats within one turn in these 52 games, so this inspection does not establish an exact trade loop. Resource churn across turns and an exact deterministic cycle are different claims. [Inspection receipts](../output/deep-review-20261025/decision-inspection.json) and [all action traces](../output/deep-review-20261025/decisions/) preserve the evidence.

## Reward, critic and information choices

The default reward is zero until a real terminal result, then one for the winner and zero for others. Zero on a loss is not absence of an actor penalty: advantages compare return with the critic estimate. For completed games and an appropriate affine value change, +1/-1 has the same preference for win probability. It does not create information about which losing-game action was good. Numerical loss scales and finite optimization can still differ.

The earlier progress experiment uses `0.1 * (Phi(next) - Phi(current))`, where `Phi = clip((own VP - 2)/8, 0, 1)`. It is not 0.1 per raw victory point. At gamma one, these terms telescope to terminal minus starting progress. A variable terminal potential changes the expected objective from pure win probability; it should not be confused with the policy-invariance conditions for potential-based shaping. See [Ng, Harada and Russell, 1999](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf). Full Monte Carlo returns also do not independently identify which earlier economic choice caused success. A new reward proposal needs objective/boundary tests.

Earlier continuation logs had 287 of 313 greedy cohorts without a learner win. Eight games can supply hundreds of rows and still no successful trajectory. A stale critic and repeated local updates can then move a policy without supplying a winning economic plan. PPO's clipped surrogate is an update mechanism, not a guarantee of cumulative retention or improvement; see [Schulman et al., 2017](https://arxiv.org/abs/1707.06347). This review isolates teaching/execution before another PPO comparison.

The scalar own-return critic is compatible with multi-player PPO because temporal links remain within the same acting seat. A four-output max-n value function would be a different requirement for future multiplayer search; the present scalar output is not inherently a two-player assumption. Independent actor/critic towers remove direct shared-feature gradients, but a common global clipping norm and training schedule can still interact. Current actor-only teaching has no critic gradient, so a MAIN regression here cannot be attributed to simultaneous critic correction.

The actor has no persistent event memory. Optional public resource bounds retain lawful information, but a brief study cannot settle the value of a better belief representation. Adding opponents' true hands would solve a different task. Sixteen fresh hidden-state perturbations swap opponent resources while preserving public totals/bank, then verify identical observations and legal masks.

Value prediction also depends on the opponent mixture. The same opening observation can lead to different outcomes, including against different fixed opponents. Duplicate-input outcome checks are a finite-data diagnostic, not a population irreducible-error estimate. Better return MSE neither proves an actor improvement nor makes unbounded linear outputs calibrated win probabilities.

Broader frozen source collection is not iterative data aggregation: a fitted learner may visit states absent from every old source actor. Repeatedly labeling learner-visited states is central to [Ross, Gordon and Bagnell, 2011](https://proceedings.mlr.press/v15/ross11a.html). This does not guarantee an imperfect heuristic teacher is strong or that copying expert moves solves hidden-information Catan.

### Completed critic-only probe: trained actor features are not an automatic fix

This secondary check finished at 09:34Z while the primary actor comparison was still in progress. It replayed the same 1,344 already scheduled prior-policy roles, checked complete episode/RNG identities and invariants, and kept every actor tensor unchanged. An independent second accounting helper reconciled all role/outcome/phase totals, six checkpoint hashes and feature scopes, and the paired statistics. These replays add no new strength sample.

| Frozen feature source / readout | Equal-game held-out return MSE | Mean fraction outside [0,1] within each game |
|---|---:|---:|
| Constant training return | 0.218405 | 0.0% |
| Preserved independent critic + ridge | 0.161211 | 17.1% |
| Independent copy of trained actor + identical ridge | 0.161042 | 24.9% |

Copied-minus-preserved MSE is -0.000169, with exploratory whole-board 95% interval [-0.009488, +0.009778]. That does not establish a pooled advantage. Replicate differences are -0.00547, +0.02308 and -0.01812: the middle replicate worsens rather than supporting a consistent benefit. Training MSE falls for every copied-feature probe, which is therefore not sufficient evidence of better generalization. All six ridge coefficient checks agree with an independent augmented-SVD solution within 1.87e-9.

The phases differ. Setup-settlement MSE is 0.23911 on preserved critic features, 0.20175 after copying actor features and 0.21840 for the constant control. These are descriptive phase endpoints, not the predeclared aggregate comparison or an actor improvement. Across greedy-opponent roles the copied feature MSE is 0.06718 versus 0.08170, but 35.9% of copied predictions lie outside [0,1] on average within those games; random-opponent MSE is worse, 0.25490 versus 0.24072. Do not turn these outputs into literal win probabilities or choose a replacement from one favorable subgroup.

Each starting prior critic tower and value head matches its fresh initialization exactly. That is expected after actor-only supervised teaching with an explicitly frozen independent critic; independence does not automatically teach the critic. A calibrated readout can still extract useful information from random features. A future current-policy critic study should retain this cheap control, examine phase/opponent calibration and use more distinct completed games before adding architecture or defaulting to copied actor features. Fit timings here include independent SVD verification and checkpoint I/O while the primary comparison is active, so they are not isolated calibration-speed measurements. [Independent probe audit](../output/deep-review-20261025/critic-audit.json) and [raw existing-role results](../output/deep-review-20261025/critic-probe-heldout.json) retain the details.

### The lesson objective itself matters

Mixed allocates half its mass to positive goals. Each of four 512-row goal buckets receives 12.5% of total teaching mass. Each of eight ordinary phases receives 6.25%; consequently the nonterminal early trade/build bucket alone gets twice the mass of ordinary MAIN decisions. This allocation is intentional, but it is not the frequency or strategic importance of those situations in a full game.

A certificate that one trade enables a building at two to six points does not rank the building's production, expansion, opportunity cost or eventual winning chance. A model can learn that exercise and become too trade-prone in unrelated positions. There is no trade reward in the default environment; such behavior can arise from supervised target allocation without reward farming.

The legacy numeric wins array sometimes denotes **positive nonterminal goal actions**, not literal game wins. Manifest/tag semantics distinguish them. A generic winning_probability field on that mixture is goal-set probability, not a full-game win forecast. Losses across differing curricula are not directly comparable: shared ordinary phases, complete plans and actual game outcomes are the useful comparison points.

## Engineering stage versus playing strength

| Layer | What exists | What remains unproved or separate |
|---|---|---|
| Rules/state | Seeded geometry, ports, production, builds, cards, awards, manual discards, functional and in-place APIs | Passing bounded checks is not a formal proof of every possible game. Negotiated player trading is not implemented. |
| Agent interface | Relative own/public observations, masks, joint discards, same-seat trajectories and terminal/cutoff targets | External replay visibility/rule profiles need matching, not assumptions. |
| Learning | MLP/economic/graph/spatial variants, independent towers, supervised teachers, PPO, replay and calibration | A reliable strong greedy-opponent policy has not followed automatically from this machinery. |
| Evaluation | Fixed opponents, seat rotation, fresh seed families, checkpoints, whole-board statistics and traces | Rare wins and small board counts limit small-effect conclusions. Constructed puzzles are not full-game strength. |
| Search/scaling | Bounded public deterministic proof searches and useful CPU batching | General information-set multiplayer MCTS, negotiated trade policies and GPU end-to-end scaling remain separate tests. |

The practical result is a substantial simulator and experimentation platform. The remaining difficulty is training a reliably good player. These should not be collapsed into a claim that either the whole project is broken or the AI is nearly finished.

## Verification, scope and cleanup

Baseline: all 1,234 tests passed in 616.62 seconds, and all 122 Python files matched the last verified application. Seven targeted preflight tests checked exact baseline Adam/shuffle updates, parameter scopes, family/full-KL semantics, normalized sampling, complete discards and resume; they passed in 57.37 seconds. Static checks also cover the new research recipes.

Before work, 1,967 old checkpoint hashes and the application/test sources were recorded. Copied inputs identify original paths/hashes. New research lives under output/deep-review-20261025, outside engine imports and the normal PPO hot path. Historical readers and controls remain needed. No negotiated trading, memory/reward default, promotion, host package installation, cloud resource or unrelated service reconfiguration belongs to this review. Starting Docker restored its configured background services; this task did not stop or reconfigure them.

Before fitting, helper/orchestration repairs addressed a NumPy integer in JSON, a signed Windows execution-state flag and a PowerShell DateTime comparison that would stop the outer watchdog too early. Explicit UTC DateTimeOffset arithmetic repaired the watchdog/awake guard. The stopped preparation attempt and logs are archived, with no candidate weights from that attempt. These are not learning-algorithm failures. Frozen application/experiment bytes and original weights remain protected.

A verification-only teacher diagnostic initially reached its JSON write with a NumPy Boolean; conversion to a native Boolean repaired serialization. The failed helper/logs are retained and all policy/target/experiment bytes stayed unchanged.

The verification coordinator was also corrected to run completed-weight architecture/tie checks before the 12:00Z diagnostic deadline, rather than unnecessarily waiting for every game evaluation. The original waiting helper was stopped only after PID, creation time, command line and script-hash checks. The primary process, finite case allowance and all learning settings stayed unchanged. A prepared partial-accounting branch retains the twelve-test adjustment and explicitly lists unfinished cases if the absolute compute stop is reached; it does not silently replace missing replicates with favorable available results.

During the run, local execution required the computer awake, Docker running and Codex available. The verified temporary awake helper is now stopped, with no persistent power settings changed. No training or review worker remains active; the viewer is not pointed at an experimental checkpoint.

### Strict warning check and a real test-fixture cleanup issue

The final unmodified frozen-suite run under -W error completed with 1,233 passes and 1 failure in 616.85 seconds. The reported setup test's gameplay assertions did not fail. Python 3.14 later finalized three unclosed expected HTTPError responses (400/403) and three sockets from viewer tests, producing ResourceWarning and PytestUnraisableExceptionWarning during that test. The unmodified setup cases both pass in isolation under -W error (2 passed in 1.41 seconds).

Inspection identifies three missing response-close calls after expected-error assertions in tests/test_game_viewer.py. The board-viewer tests already close their errors explicitly. A [three-line cleanup patch](../output/deep-review-20261025/test-resource-cleanup.patch) is retained but unapplied to the frozen main sources. The strict verification retry uses only these three close calls in an ephemeral test-file overlay, preserves every assertion and suppresses no warning. It changes no engine/model/data/experiment code. Its final outcome is recorded below. This fixture resource issue should be corrected in the next source revision; it is not evidence that the model's poor strategy comes from setup order or Longest Road.

### Final verification and cleanup receipt

The review and verification of available results are complete before the 13:00Z reporting stop. The experiment remains partial: eight decoder cases and two public-reference benchmarks are unfinished. No training/evaluation resumed after its time bound, and no model was promoted.

- Checkpoint audit: all147primary files,21fit configurations/scopes,32,256teacher steps, zeroPPO and final/p48 identity passed. [Receipt](../output/deep-review-20261025/checkpoint-audit.json).
- Source/label audit:704games and250,207typed invariant actions,5,120ordinary labels,209natural winning roots,3,436card witnesses/6,868actions,81new card roots. All1,028new layouts are disjoint from3,982conservative earlier exposures. Nine source-policy/RNG replays cover3,323actions. [Deep receipt](../output/deep-review-20261025/deep-audit.json).
- Goal verification:36,288typed own-turn records/74,643actions and648exact policy/RNG trials. Independent scalar likelihoods cover12,288rows including1,536complete discards, max error2.42e-6. Exact model/Adam/shuffle replay covers25bounded cases and2,720optimizer steps; these are verification copies, not extra candidate training.
- Game verification:100available scalar games match complete game/policy RNG and outcomes over38,959actions, no numerical batch fallback; all52inspection traces match. The eight unavailable decoder replay cases stay listed. [Receipt](../output/deep-review-20261025/game-replay-audit.json).
- Statistics:288independent raw-record interval reconstructions agree within3.89e-16. Six pooled primary contrasts finish, retaining adjustment for all12planned contrasts. [Tables/verification](../output/deep-review-20261025/report-tables.json).
- Strict test verification with the disclosed three-response-close test-only overlay:1,234passed, zerofailures in626.85seconds, no warning suppression. The original strict run's resource-cleanup failure is retained; do not describe the unmodified strict suite as clean. Isolated original setup2passed; final lint and122-file formatting pass, as does standalone guide-source F lint. [Final checks](../output/deep-review-20261025/final-checks.json).

Preservation checks retain all122original application/test Python files,1,967old checkpoint files, all163current checkpoint files, copied inputs/data, five frozen primary recipes, the separate original-reference/critic recipes and unchanged original guide. No old reader, trained model or raw result was deleted. [Preservation](../output/deep-review-20261025/preservation.json).

Cleanup hash-verifies every ZIP member before removing26exact temporary audit/runtime/helper files, then removes50exact task-owned exited containers after saving their logs/identities. It rehashes all163current checkpoint files and all five primary recipes afterward. The awake helper was stopped only after PID, creation-time, command-line and script-hash verification; a JSON DateTime-to-string timezone guard bug was corrected using typed instants, without weakening the identity check. No persistent power setting or unrelated container is changed. [Cleanup receipt](../output/deep-review-20261025/cleanup.json) and [archival manifest](../output/deep-review-20261025/runtime-archive/manifest.json) retain hashes and exact members.

The preserved source patch for three HTTPError response closures and the tested balanced source-counter prototype are still unapplied. Future architecture/data/PPO changes in the recommendations are proposals, not installed application behavior. The finished follow-up monitor is removed as recorded in completion.json.

## Recommended course forward

The strongest current direction is **ordinary decision quality and target design before another architecture expansion**. This is not a claim that the present representation is optimal. The same graph improves ordinary teacher likelihood and greedy wins when the lesson allocation changes; its mathematical spatial consistency passes; objective conflicts and source-coverage defects are directly observable. Those findings make a wholesale engine/graph rewrite a poorly isolated next experiment.

### 1. Preserve a stable baseline and repair the data contract

Keep the engine, public-information boundaries, stable IDs, joint discards, independent actor/critic ownership and current graph heads. Retain the original and all prior policies as controls. Treat the Ordinary recipe as the leading confirmation candidate, not an automatically promoted champion or viewer replacement.

First apply the retained three-line HTTPError response-cleanup patch in a subsequent source revision and rerun strict checks; this fixes a test fixture lifetime issue, not policy strength. The patch remains unapplied here to preserve the frozen-source audit.

Before collecting another dataset, implement/version the tested independent learner/reference counters and require joint actor/player-count/seat coverage. Check actual selected-row provenance as well as source-game coverage: a sampler can visit all seats and still discard a needed source/phase during reservoir selection. Add deterministic matrix/seed tests, complete game invariants and new layout-exposure registration. The current prototype is not installed, and the win effect of this isolated correction remains unmeasured.

Make teacher identity and target meaning explicit. Separate a literal highest-pip heuristic label from a strategically reviewed placement, a short executable win from a good nonterminal economic plan, and a positive-goal array from actual game outcomes. Test only the three currently valid port-preserving rigid transformations unless the geometry/port domain is intentionally changed. Use justified sets/distributions for equivalent alternatives, without pretending equal pips certify optimal Catan.

### 2. Confirm the ordinary-allocation finding with a smaller study

The next playing-strength confirmation should first compare the exact Ordinary and Mixed recipes on new whole-board seeds, fixed final checkpoints, paired roles and multiple prespecified fit seeds. Use fewer contenders and more independent boards rather than repeating a broad menu with too little evaluation time. These current final boards, ordinary questions and rotated diagnostic variants are exposed and cannot be the next untouched exam.

Prespecify the wall budget, completion allowances, missing-case handling and minimum useful effect. Time a representative complete collection/fit/evaluation workload before committing the budget. Today's cost-only pilot underestimated the complete experiment, and the twenty-four decoder cases did not fit. Do not change passes, seed counts or thresholds after reading results. Current evidence supports a conditional allocation benefit, while the bot's absolute 6.99% greedy win rate remains weak.

A subsequent small study can introduce selected card/economic goals into an ordinary-centered baseline. The aim is to recover genuinely useful card-dependent behavior without returning to the current 50/50 mix. Choose the allocation and preservation conditions on development data, keep ordinary phase/category checks and test actual games. The present full/family KL coefficient and a completely frozen backbone are not validated solutions. Preserving a weak prior distribution can obstruct learning a better ordinary teacher.

### 3. Improve what the teacher recommends

Prioritize initial resource balance/expansion, useful bank trades, development-card timing and discard plans. Ask whether the action improves an economic plan and its opportunity cost, not merely whether it enables a building immediately. A four-to-one trade can be legal and shorten a material gap while harming future production. Reviewed expert decisions can help address this quality gap, but need player-view information, source approval, whole-game splits and uncertainty/alternative labels. A large unreviewed video corpus is not automatically better than a small correct pilot.

Use learner-visited states in future labeling rounds so teaching does not remain tied to a frozen old-policy distribution. Keep source policies/fractions and stopping rules explicit; adding more rows, a different collector and more game coverage together does not isolate which change helped. Retain executable certificates as correctness checks and tactical exercises rather than letting easy high-VP puzzles dominate the policy objective.

An economical alternative worth testing is a fixed capable reference plus a learned residual/correction, or a small explicit action-family/location factorization. Both require fresh matched tests and properly defined behavior probabilities. The fixed minus-log-family-size decoder used here is not that learned hierarchical architecture. These are proposed experiments, not implemented new defaults.

### 4. Reopen critic/PPO work only with the right controls

Calibrate a critic for the actual actor and opponent mixture using more distinct completed games, with constant and frozen-feature ridge controls, actor tensors isolated, and phase-specific held-out checks. Do not automatically copy actor features: it failed to give a consistent aggregate benefit here and increased out-of-range predictions. A linear value estimate is not a calibrated probability. Any bounded-output/calibration proposal needs its own development-only choice and untouched evaluation.

Only then consider a bounded PPO-versus-no-PPO comparison that checks ordinary decision preservation, card plans and real greedy wins. An illustrative independent-game win probability of 7% still gives about a 56% chance of zero wins in eight games. Hundreds of decision rows do not create independent successful trajectories. Increasing cohort diversity can improve the evidence available to an update, but changing cohort size/update frequency changes the training algorithm and must be an explicit experimental choice.

Keep terminal wins primary and real caps separate. If intermediate rewards are revisited, specify the desired objective and terminal potential convention, instead of assuming every point or trade reward is policy-invariant. Opponent identity may be supplied to an evaluator only when it is genuinely part of the intended information profile; evaluation labels are not deployment observations.

### 5. Integrate only supported, measured speed improvements

Use the demonstrated larger active evaluation batch when memory and workload permit; the frozen study used sixteen after matched tests. Keep one inference thread and two teaching threads as workload-specific measured choices, not universal constants. Preserve the actual number of games/updates while changing implementation batching.

Next supported implementation candidates are reusing actor outputs in the KL objective and bypassing forced actor calls during actor-only evaluation. Both need end-to-end time, output/gradient checks where relevant, complete discard checks and complete policy/RNG replay. Do not remove required forced value/trajectory rows from PPO. The tracing prototype is specifically rejected for production because of the installed runtime's warnings; supported compile/export is a separate future benchmark.

Keep the existing aggregation kernel unless an end-to-end replacement wins; a roughly 3% isolated matrix-kernel difference is not a useful overall claim. Do not prioritize a native simulator rewrite, undo system, extra graph library or GPU spend from this profile alone. Most selected-seat network calls are small, while GPU transfer/synchronization and environment work remain. A future GPU decision needs full collection-plus-update timing at a realistic batch size.

Preserve reproducibility while reducing temporary-code clutter. Historical checkpoint readers and useful controls remain needed; deleting their definitions does not accelerate an uncalled path. Archive/remove only exact verified temporary auditors and runtime coordinators after their receipts. This review installs no new application architecture, sampler, optimizer, reward or default model.

The guide's expectation that test-time MCTS necessarily supplies a large strength gain is not established here. A value estimate, chance model, hidden-information belief and multiplayer backup need validation before full search. A bounded public own-resource plan or reviewed economic decision is a smaller, more attributable next step.

## Plain-language account

The project contains a referee and a player. The referee enforces Catan's rules. The player is the neural model that chooses legal moves. Passing many referee tests is valuable, but it does not mean the player knows good strategy.

Our practice material has included many exercises where the bot already has the resources and is close to winning. It can learn those exercises while becoming worse at ordinary turns that build its economy. We measured exactly that conflict: some goal-learning changes point almost opposite to the changes needed for ordinary MAIN decisions.

The clearest game result is that practicing ordinary decisions beat the existing mixed practice recipe: 47 wins instead of 22 in 672 matched greedy-opponent roles. That difference survives this study's adjustment for its planned comparisons, but 47 wins is still only about 7%. It is progress on one training-design question, not a strong finished Catan player.

There are tradeoffs. Ordinary practice loses some special card-dependent plans. Adding many new card positions did not fix that general problem. Freezing most of the neural network saved fitting time but played worse. Copying its trained features into the value estimator was not a consistent fix. More data and lower exercise loss did not reliably identify the best game player.

We also found a real practice scheduler hole: learner games never put the bot in three-player seat 0. A tested correction exists as a prototype, but it was not slipped into this experiment. Some teacher labels are arbitrary tied choices that disagree when a board is rotated, even though the graph model is designed to treat those rotations consistently.

The next move is to fix the practice contract, confirm the simpler ordinary-centered recipe on new boards, and improve a small set of economic/card lessons without erasing ordinary play. Keep the present graph as a controlled baseline while testing those changes. Another bigger network or a longer PPO run would not by itself repair the lessons.

The broad decoder comparison ran out of its fixed compute allowance. Its unfinished third replicate is reported as missing, with no invented pooled result. Every completed weight and raw result is preserved. The final verification section distinguishes checks that finished from any remaining boundary.

## Historical evidence trail

- [Earlier greedy decision inspection](greedy-policy-diagnosis.md) and [continuation regression](continuation-regression-investigation.md).
- [Placement/reward/resource-memory comparison](training-hypotheses.md), [economic/graph comparison](architecture-comparison.md) and [critic-gradient comparison](critic-gradient-comparison.md).
- [Spatial action heads and independent towers](spatial-architecture.md), [connected goal teaching](goal-curriculum.md), [skill/critic/PPO milestones](skill-ppo-milestones.md) and [useful-route/broader-ordinary comparison](route-coverage.md).
- [Earlier paired teaching/retention](paired-teaching-retention.md), [engine optimization](engine-optimization.md), [stage audit](stages-1-4-audit.md) and [numbered implementation decisions](project-decisions.md).

Dated results remain historical records. This report neither rewrites them nor treats their exposed final boards as a new test.
