# Professional-opening review and progress dashboard

This implements items 4–5 after the tactical-teaching pilot: prepare human
examples for later supervised learning, and make existing results and game
decisions inspectable. Nothing in this task trains, promotes or modifies a
model. Work is in C:/Users/david/Documents/Coding/Catan.

## Using the dashboard

Open http://127.0.0.1:8124/ while Docker and the local viewer are running.
The saved-results table shows each of the six fixed checkpoints separately:
two replicates each of taught, ordinary PPO and replay-anchored PPO.
Filter by player count and candidate seat. Each opponent column reports
actual wins, losses and action caps; capped games are not counted as losses.
Rows come directly from the saved evaluation records, not training rewards.

The tactical columns show the proportion of fourteen development positions
where the highest-probability action wins, and the total probability assigned
to winning alternatives. These are lesson-retention measures, not game-win
probabilities. Both model replicates reuse these same fourteen positions.
The expandable teaching curve shows scores after each saved teaching pass.

The speed column divides learner rows by collection plus update seconds.
It excludes evaluation, initialization and checkpoint writing. Trajectories,
row counts and early stopping differ between cases; this is descriptive
throughput, not an isolated replay-overhead or hardware benchmark.
The report is explicitly scoped to the tactical comparison format.
It does not silently reinterpret every older experiment.

Start a game as before; the new diagnostics count missed guaranteed-winning
decisions separately for each player through the viewed action. Rewind and
these counts rewind too. Each setup settlement also records chosen gross
production pips and the best legal site's pips at that moment. Ports, resource
balance, expansion, robber exposure and trading can justify a lower-pip choice:
this comparison is a warning signal, not an optimality score.

The previous private-hand debugger, action alternatives, seeded matches and
paused playback remain available. Their snapshots never enter the learner's
permitted observation or the training collector.

## Reviewing collected games

Open http://127.0.0.1:8124/review or follow “Review professional openings.”
Three copies of the previous video pilot are attached as drafts. Their earlier
source files and twelve numeric examples remain untouched. The import
deliberately does not translate an old visual_review boolean into a new
content-bound approval.

1. Open a schema-1 annotation JSON, or use the attached drafts.
2. Click “Validate collection.” Inspect the reconstructed board, ports,
   settlement/road sequence, acting seats and visible starting hand. Click
   actions or Previous/Next to inspect the entire prefix, including opponents.
   Click a vertex for its engine ID and adjacent edge IDs.
3. Open the source evidence links. Check the actual video/replay against every
   transcribed move and board element. Recorded timestamps locate evidence;
   they do not establish correctness on their own.
4. Fill the reviewer name and notes, confirm the four review checks, and record
   review of the validated content. Validate again. Source/layout/action edits
   invalidate that approval via a content hash.
5. Resolve uncertainty in the JSON editor and re-review changed content.
   Missing or true uncertain flags block export. Invalid games identify the
   first failing action. Unknown actions must not be skipped to keep playback
   going.
6. Assign whole games to train, development or test. Save a separate annotated
   JSON copy, then run the explicit offline export command below. Browser
   validation does not create a dataset or start training.

The browser sends annotations only to the local server when validating.
The server writes no annotation/review files. Save uses the browser's ordinary
download operation; edits are not autosaved. Reloading discards unsaved work.
Keep the untouched original footage/notes and the separately saved annotations.

## Supported format

See the complete working template at
[pilot-draft/annotations.json](../output/data-review-20261016/pilot-draft/annotations.json).
A collection has schema:1 and games:[...]. Each game records:

| Field | Meaning |
|---|---|
| id, scope | Unique annotation ID; scope must be opening |
| source.url, source.evidence | HTTPS game/video URL; evidence list with seconds and scope |
| split | train, development or test for the complete source game |
| players, expert_seat | Three/four players; zero-based expert seat in actual setup order |
| board.resources, numbers, ports | Engine-ID order: 19 terrains/tokens, nine fixed port slots |
| moves | Complete preceding prefix: seat, kind settlement/road, location vertex/edge ID, uncertain:false |
| expected_expert_hand | Optional visible grant check in wood/sheep/wheat/brick/ore order |
| review | Reviewer, timezone-qualified timestamp, notes, four true confirmations, content_hash |

Review checks are source_layout, action_order, coordinates and
public_information. The last confirms that no future or opponent private
information was used in the policy inputs. The validator reconstructs inputs
itself before each decision; outcomes, later grants, notes and timestamps are
provenance/checks only, never observation features.

YouTube watch/short/mobile URL aliases and timestamps normalize to the same
source identity. That source cannot appear in different splits in one export.
Multiple games in one video conservatively share a split. Exact duplicated
board/action prefixes under other IDs are rejected. This catches common
accidental duplication; it cannot identify every re-upload or edited video.
Keep one master collection for splitting: exporting separate unrelated files
cannot enforce cross-file or previously trained-data separation.

Board validation enforces exact resource/token/port bags, a tokenless desert,
and no edge-adjacent 6/6, 6/8 or 8/8. Geometry and fixed port-slot ordering are
unchanged. The replay checks phase, acting player, legal action, state
invariants and unchanged setup RNG after every action. Legality is necessary
but does not prove that an annotation matches its source.

### Deliberate boundary

This is an opening adapter, not a general Colonist or YouTube replay parser.
Full games introduce chance outcomes, hidden draws/steals, manual discards,
player trades and negotiation that cannot be recovered by replaying our RNG.
Full-game scope is explicitly rejected. Keep collecting those source events,
but do not guess hidden state or substitute approximate engine actions.
A future full-game adapter needs an explicit event/information specification
and independent evidence before producing exact state/action labels.

There is no OCR, automated strategic rating or video downloading here.
Format conversion must match the user's eventual collection format; the
current supported input is JSON and the existing manual pilot.

## Container commands

From the main project, build the optional learning image:

    docker build --provenance=false --target learning-checks -t catan-review-checks .

Convert the previous pilot into a NEW draft directory:

    docker run --rm --network none --mount "type=bind,source=C:/Users/david/Documents/Coding/Catan/output/video-pilot-20261016/cases.json,target=/input/cases.json,readonly" --mount "type=bind,source=C:/Users/david/Documents/Coding/Catan/output/data-review-20261016,target=/results" catan-review-checks python -m scripts.review_openings /input/cases.json --import-pilot --output /results/another-draft

For a saved, fully reviewed collection, bind that file read-only to
/input/reviewed.json and bind an output parent to /results, then run:

    python -m scripts.review_openings /input/reviewed.json --output /results/new-dataset --export

The output directory must not exist. Validation happens before creating it.
All games must be valid and eligible; invalid games are not silently dropped.
Each populated split gets its own numeric NPZ, plus a manifest with dataset
hashes and row-to-game/action provenance, and an exact annotation copy.
Output uses existing Demonstrations observation4 (2000 float32 features),
action1 (254 legal-action flags), human-opening-review-v1 labels and empty
discard storage. Forced actions are omitted. These are supervised human choices,
not PPO behavior likelihoods, critic targets or optimality proofs.

The validator and reviewer use existing NumPy/stdlib dependencies. Torch is
loaded only for the explicit compatible export path. Rejected labels require
no Torch model, optimizer or extra engine caches.

To run an independent viewer, mount the experiment parent read-only at
/results and the draft directory read-only at /review-input:

    docker run --rm --read-only --tmpfs /tmp:size=128m -p 127.0.0.1:8124:8124 --mount "type=bind,source=C:/Users/david/Documents/Coding/Catan/output/tactical-retention-20261016,target=/results,readonly" --mount "type=bind,source=C:/Users/david/Documents/Coding/Catan/output/data-review-20261016/pilot-draft,target=/review-input,readonly" catan-review-checks python -m scripts.game_viewer --host 0.0.0.0 --port 8124 --no-browser --experiment /results/run --annotations /review-input/annotations.json

This minimal command exposes the reference bots. The already-running owned
viewer also retains its explicit named original/taught/PPO/replay checkpoint
mounts and allowlist. Never pass arbitrary checkpoint paths from a browser.

## Design choices and verification

Existing geometry, engine, collector, encoders, learner and trained weights are
unchanged. Only optional scripts, UI, tests and the Node test target changed.
No framework, database, new runtime dependency, watcher or training run was
added. Review packages are limited to 2 MB / 128 games / at most sixteen setup
actions per game. Reports cache bounded file versions; live diagnostic summaries
scan the viewed timeline once rather than copying/filtering it per player.
Neither feature adds work to RL collection/inference.

The implementation uses the engine's legality and invariant checks instead of
maintaining a second rules implementation. It does not reuse manually entered
numeric observations or accept outcome-derived targets. Review is an explicit
human attestation bound to exact source/annotation content, not an automatic
claim that the source was watched during this task.

Verification evidence and final test totals are recorded in
[the task receipt](../output/data-review-20261016/completion.json).
All **1,141 Python tests** passed in 345.85 seconds; all **29 JavaScript tests**
passed. Container lint, formatting and compilation passed for 104 Python files,
and those files match the final viewer image. All 257 hashed artifacts from the
previous tactical experiment remain unchanged. Five existing viewer/test assets
changed; no existing source file was deleted. The engine, RL and learning
packages retain their previous bytes.
The retained offline verification recipe checks the twelve original pilot
observations/masks/actions and thirty-four prefix actions, reconciles the
dashboard's six cases against all 672 original evaluation roles and checks
unique HTML element IDs and the original checkpoint hash. Tests additionally
exercise illegal order/seat/location, red-token adjacency, stale approval,
uncertainty/evidence/timezone gates, source aliases/splits/duplicates, non-
overwrite export compatibility, real HTTP origin/size handling and stale
browser response protection. Browser QA separately checks rendering and controls.

The first UI pass exposed duplicate coordinate element IDs; they were corrected
before browser testing. A normal field label locator failed in the browser
adapter, so testing used the observed stable control ID. Neither event changed
engine semantics. A verbose all-game review error listing was shortened, with
individual requirements shown beside the selected game.

The refreshed service uses image
sha256:77e5c1c79db4c401e1fbf0bf22705270a8a6fead792fca822c7de5ec27b29f7e
and retains the original seven named checkpoints. Browser checks covered
opponent/seat filters, a live original-model choice, opening yield 10/12 pips
and its reversal on rewind, fourteen-action professional-prefix playback,
blocked incomplete attestation and clean reload of the untouched drafts.
Both pages had no observed console errors. Browser download permission/save
dialogs were not automated; backend export and read-only reload compatibility
were tested with synthetic fixtures. Temporary preview and regression
containers were removed after their logs were retained; the local dashboard
remains running. Docker is required to view it; there is no active training or
computer-awake requirement from this task.

## Plain-language explanation and next step

You now have a checking desk for professional openings and a scoreboard for the
bot. The checking desk recreates what happened before each expert move, points
out impossible or uncertain records and requires you to approve the exact
version before it becomes a lesson. The scoreboard shows which saved bots
actually won games and which merely remembered practice answers.

This prepares better data and makes weaknesses visible; it does not itself
make the bot stronger. Next, review a small diverse batch of collected openings,
reserve different whole games for development/test and plan a bounded imitation
and retention comparison. Road/army coverage remains a separate curriculum gap.
Full-game ingestion and further training need their own explicit next step.
