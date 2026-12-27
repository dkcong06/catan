# Broader tactical examination and supplemental lessons

This implements the next two requested steps: examine tactical categories
separately and prepare better teaching examples. It does not fit a model,
launch PPO, change rewards/architecture or promote a checkpoint.
The original natural-game lessons, professional annotations and saved game
evaluations are preserved.

## Why this work was needed

The previous tactical pilot's fourteen fresh validation opportunities were all
settlement/city wins. Its 82.1% mean post-teaching accuracy therefore did not
establish road or army understanding. On an older diagnostic set, teaching
achieved only 28.1% on sixteen road-available positions. Subsequent PPO also
lost some of the taught knowledge. Better coverage is a prerequisite for an
informative retention experiment; it is not itself evidence of stronger play.

The new data separate five primary situations:

| Category | Correct lesson |
|---|---|
| Settlement | Build a legal settlement that reaches ten points |
| City | Upgrade a legal settlement to reach ten |
| Longest Road | Choose an edge that wins through the road award |
| Largest Army | Play a usable knight that wins through the army award |
| Road Building | Choose the card or a free road with a proved winning continuation |

The scorer reports each category's number of positions, highest-ranked-choice
accuracy and total probability assigned to verified winning actions.
The macro average gives each primary category equal weight; the minimum
category score exposes weak subjects. A macro average alone cannot pass the
proposed gate: at least 90% correctness is required separately in all five
primary categories and all three legal trap categories on development.
That is a proposed teaching criterion, not a guarantee of game strength.

## What makes the examples useful

Road/army examples start at eight VP and can afford tempting builds. A city
still adds only one point, so choosing it can miss an available win.
Relevant development-card alternatives are also available.

Three additional categories contain legal award traps:

- Extending to a road tie does not displace the incumbent; a knight wins instead.
- Playing a knight to an army tie leaves the incumbent holding it; a road wins.
- Road Building can only reach a road tie; a knight is the winning choice.

Matched examples can have identical own hands, eight-point scores and complete
legal-action masks yet disjoint winning choices. This is checked explicitly:
affordability or the action mask alone cannot solve those pairs. Public road
ownership, counts and award history carry the deciding information.
The learner receives none of the category names, source row IDs or proof paths.
Matched main-phase contrasts also normalize all hands/bank stock and the total
played knights/deck size. Allocation side effects cannot reveal the response.
“Skips an available win” means missing this take-a-proved-win-now objective;
it does not prove an eventual loss. A slower sequence may still win the game.

Three lower-score controls start at seven VP. Taking the road/army award adds
two points and stops at nine. Their probe action is legal and does gain the
award, but is not a game win. Such a move can still be strategically useful.
These controls have no asserted best strategic action, are excluded from actor
teaching and receive no “wrong move” accuracy metric. Their action probabilities
are descriptive only; the network has no new binary win-classification head.
Empty control masks mean no win in the bounded direct-action/free-road
definition. They do not exclude longer winning sequences involving other builds.

All valid winning alternatives are credited using the existing set likelihood.
A Road Building card/first-road label proves that a winning continuation exists;
the player must still choose the appropriate subsequent road. Some examples
begin at the first or second free-road decision so those later choices are
examined too. Knights are tested before and after rolling.

## Constructed puzzles and their limits

These are deliberately constructed, engine-checked exercises on fresh seeded
boards, not positions harvested from normal completed games. Construction
replays real setup, road building, settlement placement and city upgrades.
Every constructed state and every oracle successor passes engine invariants.
The exact resource/card supplies, piece counts, score and award ownership agree.
Initial layout rules retain no adjacent 6/6, 6/8 or 8/8 and the nine fixed ports.

To reach rare tactical situations efficiently, the factory explicitly allocates
bank funding, old development cards/played-knight history and the current turn
stage. It does not claim a complete reachable natural-game history for those
allocations. Scores often include several private VP cards. Only the actor's
permitted observation reaches a model; opponents' compositions and future
events are not training inputs.

Geometry varies across seeded, rooted simple paths and a distant secondary
component. Award states include unclaimed awards, incumbents and transfers;
all three/four-player seats are covered. Construction is bounded to sixty-four
attempts per case and fails rather than silently omitting a category.

This does not cover every loop, branch, opponent settlement interruption,
economic plan, trade chain, uncertain purchase or multistep tactic.
Synthetic accuracy can fail to transfer to natural play. Keep the old natural
lessons and independent decision suites, and eventually evaluate real games
against fixed opponents. These puzzles supplement that evidence.

## Splits and balanced teaching

All eleven cases from one board/learner role stay together. The real recipe is:

| Split | Independent boards | Cases per category | Total positions |
|---|---:|---:|---:|
| Train | 56 | 56 | 616 |
| Development | 28 | 28 | 308 |
| Reserved examination | 28 | 28 | 308 |

That is 112 independent boards and 1,232 correlated decisions. It is not
1,232 independent games. Every split contains complete seven-role cycles:
all seats at both player counts. Default seed ranges begin at 4,010,000,000,
4,020,000,000 and 4,030,000,000 respectively. Both board layouts and complete
observations are checked for cross-split duplication.

The examination's labels are audited by engine replay, but its model scores
remain uncomputed. A future training/selection recipe must be frozen before
using it. “Reserved” is a workflow rule, not encrypted access control.
The default scorer rejects examination scoring unless explicitly enabled.

The supplemental actor export selects exactly five unique rows per training
board, giving 280 rows / 56 in each response bucket:

1. Settlement wins.
2. City wins.
3. Road wins, alternating ordinary road cases and the nonwinning-knight trap.
4. Knight wins, rotating ordinary army cases and the two road/card traps.
5. Road Building/free-road wins.

This balances what the bot must choose, rather than accidentally giving cities
extra weight because every negative example prefers a city.
Trap subtypes rotate deterministically; their exact counts are retained in the
teaching manifest. Equal response buckets do not require duplicated rows,
new loss weights, a new trainer or changed gradient/update behavior.
No seven-to-nine control enters teaching.

The complete training-origin cases remain available for diagnostics even when
not selected for the 280-row supplemental export. They are not held-out data.
The natural ordinary-decision curriculum is not automatically merged or
replaced; choosing that mixture belongs in the next controlled experiment.

## Labels, storage and efficiency

scripts/tactical_positions.py constructs positions and independently enumerates
typed legal engine actions. Functional engine branches prove deterministic wins
and at most two subsequent free roads. These labels are checked against the
existing observation-only tactical-v2 teacher; neither greedy-v1 nor tactical-v2
is changed.

learning/tactical_exam.py stores fixed numeric arrays: 1,505 float32 observation
features, Boolean 254-action legality/win/probe masks, and compact category,
phase, player/seat and uint32 board-seed arrays. Source recipes, state hashes,
case types and explicit winning continuations live in separate provenance JSON.
Loaders reject incompatible schemas, oversized archives and object/pickle data.

The teaching directory uses the existing TacticalLessons/Demonstrations format,
observation2/action1 and full winning sets, with no discard rows or critic/PPO
targets. Existing trainer/loss/checkpoint schemas remain unchanged.

Grading uses one forward pass per batch, shared for argmax and probability
metrics; it does not compute a separate critic or discard loss. Data are loaded
once into bounded arrays. Torch is lazy for export/grading, and construction/
engine-label modules remain importable without it. There are no new runtime
packages, mutable engine caches, background services or RL hot-path branches.

## Reproduce

Run from C:/Users/david/Documents/Coding/Catan:

    docker build --provenance=false --target learning-checks -t catan-curriculum-checks .

Bind an empty output parent to /results and build a NEW dataset directory:

    docker run --rm --network none --read-only --tmpfs /tmp:size=128m --mount "type=bind,source=C:/Users/david/Documents/Coding/Catan/output/stratified-tactics-20261016,target=/results" catan-curriculum-checks python -m scripts.build_tactical_curriculum --output /results/another-dataset

The output directory must not exist. The frozen real image is recorded in the
task launcher/receipt. --smoke uses smaller counts and entirely separate seed
ranges; it cannot overwrite the real package.

For optional read-only DEVELOPMENT grading, mount named checkpoints read-only,
retain the output mount and run:

    python -m scripts.build_tactical_curriculum --output /results/another-dataset --grade-development --checkpoint original=/models/original.pt

This supports up to four explicitly named observation2 checkpoints. Its output
is created exclusively and does not overwrite a prior baseline report.
No CLI flag launches imitation/PPO or grades reserved examination cases.

Artifacts:

- [Frozen protocol](../output/stratified-tactics-20261016/dataset/protocol.json)
- [Dataset counts and file hashes](../output/stratified-tactics-20261016/dataset/collection.json)
- [Teaching row provenance](../output/stratified-tactics-20261016/dataset/teaching/provenance.json)
- [Development baselines](../output/stratified-tactics-20261016/dataset/development-baselines.json)
- [Independent verification](../output/stratified-tactics-20261016/independent-verification.json)
- [Completion receipt](../output/stratified-tactics-20261016/completion.json)

## Choices rejected during implementation

The first design made rare wins too easy to identify from what could be
afforded, while tie traps merely rewarded a nine-point player's city.
Before real data generation, it was replaced with the matched eight-point
award contrasts above. The preliminary regression run was deliberately stopped
and its partial log retained; it is not counted as a final successful run.

Randomly collecting more natural games would retain unpredictable road/army
coverage. Constructed exercises guarantee coverage efficiently, but their
distribution is reported honestly rather than presented as natural games.
Blindly labeling all nonwinning awards “bad” would invent strategic truth;
those objective-free controls were excluded from actor loss.

Replicating rare rows would increase training work without adding information.
Deterministic unique-row selection produces balanced response buckets with the
existing loss. New network heads, graph complexity, reward changes and training
runs would confound this task and were not introduced.

## Results and verification

Completed 2026-10-16 UTC. The frozen final image is
sha256:1856959e8d34ad19f9307c9babe6d94495b056ee930780b8f49a8d7976014132.
All **1,163 Python tests** passed in 342.45 seconds. Final Ruff checks, formatting
and compilation passed for 108 Python files. The default NumPy-only container
passed 20 puzzle/data tests, with two optional Torch tests skipped.
No viewer source changed, so its previous browser/Node evidence is unchanged.

The independent auditor regenerated all 1,232 cases, checked 38,756 deterministic
engine branches and replayed 1,728 saved winning continuations with exact
functional/in-place state and RNG agreement. It verified 188 normalized
main-phase contrast pairs, including 94 identical-mask/disjoint-target pairs,
and 77 hidden-card/RNG privacy pairs. Actual board layouts and complete
observations do not overlap across splits. All 280 selected teaching rows are
unique, on training boards only, with 56 per response bucket.

Unchanged frozen checkpoints were graded on the 28 DEVELOPMENT boards.
Each category below contains 28 positions; columns are highest-ranked-choice
accuracy against the specified short winning-action targets:

| Development category | Original u350 | Previous taught r0 | Previous replay r0 |
|---|---:|---:|---:|
| Settlement win | 50.0% | 75.0% | 60.7% |
| City win | 82.1% | 100.0% | 100.0% |
| Longest Road win | 7.1% | 0.0% | 0.0% |
| Largest Army win | 64.3% | 67.9% | 85.7% |
| Road Building/free-road win | 17.9% | 46.4% | 42.9% |
| Five-category macro average | 44.3% | 57.9% | 57.9% |
| Road tie; knight wins | 0.0% | 35.7% | 75.0% |
| Army tie; road wins | 17.9% | 0.0% | 0.0% |
| Road Building tie; knight wins | 0.0% | 0.0% | 0.0% |

All three fail the proposed per-category teaching gate. The stronger examination
exposes gaps that a building-only validation could hide. These bots have
different prior training histories; the table is descriptive, not a causal
comparison of new treatments. This task made zero optimizer updates.
Do not compare the new mixed synthetic percentages directly with the older
fourteen-position score or interpret them as game-win rates. Choosing outside
these sufficient short winning plans may still lead to a later win.

Probability mass and full per-category results are retained in the baseline
JSON. An independent scalar forward pass reproduced every reported development
category's argmax summary and probability means within 0.000002.
No examination model scores were computed, and no checkpoint was selected.

Generation/oracle/packing phases took **51.58 seconds** total (26.28 train,
13.02 development, 12.28 examination); imports, serialization, baseline
grading and independent audit are additional costs. Main case files total
8,376,992 bytes, plus the separate compact teaching export and provenance.

The bounded one-thread CPU grading comparison used interleaved orders, a warmup
and three measured repeats:

| Grading batch | Median time for 308 development cases |
|---|---:|
| 1 | 126.3 ms |
| 64 | 18.1 ms |
| 256 | 17.0 ms |

Retained batch 256: about 7.44 times the scalar grading throughput and 6.3% less
elapsed time than batch 64 in this small measurement. Primary-category
argmax results match across these batch sizes. This is examination inference
plus validation/report aggregation, not an RL-training speed improvement.
No tensor cache, duplicated curriculum rows or extra model architecture was
introduced for this result.

All 114 pre-existing application/test assets and 273 artifacts from the previous
tactical/review tasks retain their hashes. Four Python files were added; no old
application file was edited or removed. Original, taught and replay checkpoint
bytes and in-memory parameters/RNG states remained unchanged during grading.
The cue-prone prototype package and its raw diagnostics are separately retained
and explicitly marked SUPERSEDED; they are not the final teaching package.
Temporary owned check/collection/audit containers are cleaned after verification;
the existing local dashboard remains available.

## Plain-language explanation and next step

The bot now has a practice workbook and a separate examination with questions
about roads and armies as well as buildings. Some questions deliberately offer
the same legal moves and the same hand, but the right answer changes because
another player holds an award. That prevents passing by a cheap shortcut.

We have prepared the questions and checked their answers against the game
engine. We have not taught them to a new bot yet. Next, freeze a short teaching
and retention comparison, mix the supplemental puzzles with natural ordinary
decisions, and check whether every subject improves without degrading normal
play. Only after that should we assess a fresh-game strength comparison.
