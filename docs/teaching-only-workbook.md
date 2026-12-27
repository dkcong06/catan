# Tiny teaching-only workbook

This package is ready for a small supervised learnability test. It contains
35 engine-verified winning decisions, rather than another long game-training
run. No experiment training or learned-model grading was started, and no model
was promoted.

The package lives in the main project at
C:/Users/david/Documents/Coding/Catan/output/teaching-workbook-20261017/dataset.
The generator is scripts/build_teaching_workbook.py. It reuses the existing
position factory, independent-engine/public-teacher agreement gate, numeric
TacticalExam format and TacticalLessons export. It adds no policy, PPO,
reward, network or engine changes.

The complete nine-file package occupies 1,430,880 bytes (about 1.43 MB).
Its four numeric archives occupy 1,284,897 bytes. Provenance and hashes are
kept outside the policy inputs; no extra runtime cache or model copy is needed.

## What is in it

| Artifact | Size in examples | Purpose |
|---|---:|---|
| teaching/ | 35 | The only rows intended for fitting the tiny workbook |
| train.npz | 77 on seven boards | Full source questions, including taught and untaught same-board checks |
| development.npz | 77 on seven different boards | Separate-board transfer checks after the teaching recipe is fixed |

Each teaching response has exactly seven examples:

- A settlement that wins.
- A city that wins.
- A road that wins, including situations where a Knight would only tie.
- A Knight that wins, including misleading road or Road Building alternatives.
- A winning Road Building plan, including first- and second-free-road stages.

Every three-player and four-player learner seat contributes exactly five
teaching examples. The source-row and response/stratum maps are explicit
in teaching/provenance.json, so later results can be broken down by subject
without inventing another training-data format.

The 35 taught rows cover all eight positive/award-trap strata:

| Source stratum | Taught rows |
|---|---:|
| Settlement win | 7 |
| City win | 7 |
| Longest Road win | 4 |
| Largest Army win | 3 |
| Road Building win | 7 |
| Longest Road tie: winning Knight alternative | 2 |
| Largest Army tie: winning road alternative | 3 |
| Road Building tie: winning Knight alternative | 2 |

The action-response buckets are balanced; the eight scenario types are
deliberately not equal-sized. They serve different responses. These are
unique rows, not repeated copies used to increase the apparent sample size.
The existing export rotates the road and Knight contrasts while preserving
seven responses of each type.

The full training-board source has 56 winning questions. Besides the 35
taught rows, 21 other winning questions can check whether an answer survives
a changed position on a familiar board. They are **same-board checks**, not
independent generalization evidence. Another 21 source rows describe an award
that reaches nine points instead of immediately winning. Those controls have
no strategic correctness label and are excluded from actor lessons.

The seven independent development boards contain all eleven strata, seven
rows each: 56 winning/contrast questions and 21 unscored nonterminal controls.
With only seven boards, a good development score would still be a small
diagnostic, not proof of stronger play.

## Why it is this small

The previous comparison produced only 46.1% accuracy on the new tactical
questions used for teaching. Before testing longer PPO retention or more
complex networks, we need to establish whether the current model can
thoroughly learn a compact, varied workbook.

All 35 rows fit in one existing batch of 128. The existing all-positive
TacticalLessons loss assigns weight one and credits any verified winning
first action. No artificial negative rewards, critic labels or PPO behavior
records are introduced. First teach and score exactly these 35 rows; then
inspect the untaught same-board questions and separate development boards
as different outcomes.

The old natural ordinary datasets remain preserved. This all-tactical set
isolates fitting for a diagnostic; it does not replace ordinary examples in
regular training. A bot that memorizes the workbook still needs separate
ordinary-play and game-strength checks before it could be promoted.

## Separation, rules and information

Training seeds are 4170000001 through 4170000007; development seeds are
4180000001 through 4180000007. Both seed groups, actual board layouts and
policy observations are disjoint. These are newly generated boards, not
subsets selected from the previous development or reserved examination.
The existing large examination is not used or scored.

These are constructed engine-valid puzzles. Setup, roads, buildings, awards
and winning continuations use the existing engine; bank funding, card history
and turn-stage allocations are explicit fixtures. Full-history reachability
and natural-game frequency are not claimed. The positions often have several
private victory-point cards, as in the existing curriculum.

Each saved policy input is the ordinary observation-schema-2 view, with the
actor's permitted information. Layout seeds, construction metadata and
winning proof paths live in separate provenance files. They are audit data,
not additional policy features. Immutable geometry/IDs, board setup, separated
red tokens, port slots, action schema and public-information boundaries remain
unchanged.

Winning labels mean that a sufficient bounded winning continuation exists.
For a Road Building card or first free road, a later free-road choice can
still be required. The label does not promise that every continuation wins.
Untargeted actions are not automatically strategic mistakes; a longer
winning plan may exist beyond the bounded oracle.

## Rebuilding and using the data

Run inside the main project using the optional learning container. The output
must be new; the builder refuses to overwrite an existing directory. For
example, these PowerShell commands create another package:

    docker build --target learning-checks -t catan-workbook-checks .
    New-Item -ItemType Directory output/my-new-workbook
    $workbookRoot = (Resolve-Path output/my-new-workbook).Path
    docker run --rm --network none --mount "type=bind,source=$workbookRoot,target=/results" catan-workbook-checks python -m scripts.build_teaching_workbook --output /results/dataset

Load dataset/teaching with the existing TacticalLessons.load method.
TacticalExam.load reads train.npz and development.npz. The per-response and
per-stratum index lists in teaching/provenance.json refer to the 35-row lesson
order; source_rows maps that order back into train.npz.

Protocol and collection files record source hashes, all serialized package
hashes, seed ranges, schemas and the zero-update boundary. No model checkpoint
is needed for generation, and there is no training or model-grading CLI option.
Before a future teaching run, fix its starting checkpoint, finite step budget
and measurements. Record loss, winning-action probability and argmax accuracy
separately for each response type and each source stratum. None of that training
has been launched here.

## Verification and limitations

The independent data audit regenerated every one of the 154 positions and
verified observations, masks, source recipes, state/RNG isolation, resource
and token composition, nine ports and no adjacent red tokens. A separately
implemented in-place oracle checked 5,272 deterministic branches, including
all legal free-road continuations. All 208 saved winning paths matched
functional and in-place engine states, including RNG state.

Twelve raw positive/trap pairs across the two splits have identical legal
masks and disjoint winning targets. Such cases require reading the position,
not merely recognizing which actions are legal. Every road/army/card family
has a matching pair in each split. The tiny taught selection does not include
every contrast pair; complete same-board and development checks retain them.

The test suite also checks generation without model or optimizer creation,
balanced roles/responses, coverage, unique selected rows, input bounds,
roundtrip arrays, split separation, content hashes, overwrite protection and
optional-Torch import behavior. Final check receipts are saved beside dataset/.
All 1,174 Python tests passed, as did the container build, lint, 110-file
formatting check and compilation. The NumPy-only targeted gate passed
27 tests with six optional-Torch tests skipped. The prior 69 application
files and 243 earlier artifacts/checkpoints remain hash-identical.
Ordinary regression tests use disposable test models inside their container;
they do not update the project's saved models or start an experiment run.

## Simple explanation

This is a short workbook with seven examples for each of five kinds of
winning move. We keep the answers, verify them against the game engine, and
save a second set of questions on different boards.

The next experiment can ask: can the bot learn these 35 answers reliably?
Only after that do we ask whether it handles changed questions, remembers
the lessons during practice, and wins more real games. Building the workbook
has not changed the bot.
