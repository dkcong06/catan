# Corrected teaching, tactical learning, retention and game inspection

Implemented in the main project on 2026-10-16. The corrected teacher, fresh
curriculum, finite comparison and interactive bot dashboard are available.
**This pilot did not demonstrate stronger play against greedy.** Keep the
replay feature experimental and the original model unchanged.

## What changed and why

The historical greedy teacher remains greedy-v1, with its old choices preserved
for reproducible comparisons. The new **tactical-v2** teacher first checks for
provable wins, then falls back to that heuristic. Curriculum labels and the
new dashboard's tactical bot use the corrected teacher.

The proof receives only a Decision observation and legal-action mask. It
reconstructs public ownership, road lengths, award incumbents, knights and the
acting player's own VP in a temporary relative-seat view. It contains no
opponent private cards, deck contents, game RNG or hypothetical chance draws.
Exact existing edge-trail/award logic handles loops, blocked paths and incumbent
ties; legal masks handle affordability, old/new development-card timing and
piece availability.

Covered proofs include settlement/city wins, taking or transferring Longest
Road, Largest Army through an older knight before or after rolling, and
winning plans through up to two explicitly chosen free roads. A settlement
can win from seven VP if it also transfers Longest Road. A marked Road Building
card/first free road means a winning continuation exists, not that the game has
already ended. Uncertain card purchases, dice, steals and longer trade/build
plans are outside this conservative proof.

On the previously audited historical teacher positions, tactical-v2 takes a
verified winning action in all **157 opportunities**, correcting all **41**
legacy misses (39 training-origin and two validation-origin positions).
These historical development positions were audited only and were excluded
from the new training data. This is a regression check, not proof of optimal
general Catan play.

## Fresh curriculum

The finite experiment generated natural legal trajectories on 64 training
boards and 16 separate validation boards, alternating legacy and corrected
behavior to vary visited positions. All labels come from the corrected teacher.
No professional games, video-pilot labels or old diagnostic fixtures were used.

Each game retains at most 64 ordinary and 64 tactical locations by deterministic
hash priority, without extra policy/game RNG draws. The actual training shard
has **4,159 rows, including 63 winning positions**; validation has **1,038 rows,
including 14 winning positions**. Different winning positions can share a game,
and repeated model evaluations of the same 14 positions are not independent
samples. Natural trajectories do not guarantee exhaustive coverage of rare
tactical situations; engine-oracle tests separately exercise edge cases.

Coverage matters here: training includes road, knight and Road Building
winning alternatives, but all fourteen fresh validation wins are settlement/
city opportunities. The headline validation table therefore does not establish
road or army retention. A post-run check on the old, training-excluded
[development suite](../output/tactical-retention-20261016/broader-development-diagnostic.json)
adds context: after teaching, the models choose a known win in 80.0% of its
85 positions overall, but only 28.1% of its sixteen road-available positions.
This is a secondary diagnostic, not an independent new strength test or a
reason to retune this completed experiment.

Tactical rows credit the entire set of engine-provable winning actions:
the loss is minus the log of their total policy probability. Thus selecting
any winning road is correct. Ordinary rows retain the existing teacher
likelihood, including all five conditional discard counts. Half the nominal
teaching/replay weight goes to tactical rows; the ordinary half balances
represented phases. This addresses scarce decisive examples without pretending
that all ordinary greedy preferences are optimal.

The format wraps existing supervised Demonstrations with a numeric Boolean
winning-set archive and provenance. It is separate from PPO behavior records.
Files are bounded, loaded without pickle and hashed; no label loader or
curriculum reconstruction runs inside the engine or inference path.

## Learning and retention comparison

The [stored protocol](../output/tactical-retention-20261016/run/protocol.json)
fixes the configuration and sources. Two fresh 128-unit MLP seeds retain
observation schema 2, the existing action/discard decoder and terminal-win reward.
There is no architecture or reward change.

This pilot combines corrected labels, new sampling and a longer teaching
recipe. It isolates the replay term in the matched continuation arms; it does
not isolate the teacher correction's effect on whole-game playing strength.

Each model receives 16 teaching passes: 528 Adam steps at learning rate 0.0001,
minibatch 128, with an independent shuffle stream. Training and validation
learning curves are retained after 0, 1, 2, 4, 8 and 16 passes. The last taught
checkpoint initializes both continuation arms with identical weights and fresh
PPO Adam/shuffle state.

Each continuation uses 28 eight-game cohorts, covering a complete cycle of both
player counts, every learner seat and four opponent schedule slots: tactical,
greedy, random, greedy. The two arms share starting board seeds and schedule;
their subsequent trajectories can diverge. PPO retains the existing recipe,
including four epochs, minibatch 256, learning rate 0.0003, gamma/lambda 1,
joint discard ratios, value coefficient 0.5, clipping and KL checks.

The replay arm adds a fixed-weight 0.1 supervised term to the same PPO objective:
16 tactical plus 16 ordinary training-only rows per accepted minibatch.
It shares the optimizer step and gradient clipping, and has its own persisted
sampler RNG. The ordinary PPO path has no replay calls. PPO checkpoints retain
their existing schema; exact anchored continuation additionally needs the
matching replay-state sidecar and dataset hashes.

The predeclared warm-up success criterion was 90% tactical validation argmax
correctness. Neither replicate reached it: they achieved **78.6% and 85.7%**
(95.2% on training locations). The fixed retention pilot still runs below that
criterion as a diagnostic, as recorded before launch. We did not add passes,
change the anchor weight or choose a checkpoint using final results.

All final checkpoints, plus the two taught baselines, were evaluated on eight
fresh boards per replicate, all seats, both player counts and fixed random/
legacy-greedy opponents: **672 final game roles**. Final checkpoint is primary;
there is no best-checkpoint selection or automatic promotion.

Seed families: training lessons 3,600,000,000+, validation lessons 3,601,000,000+,
PPO practice 3,610,000,000+ with a 100,000 replicate offset, and final boards
3,620,000,000+ with a 1,000 replicate offset. Smoke uses a separate 3,400,000,000
family; unit-test fixtures use separate ranges.

## Actual results

Percentages below summarize the two model seeds on the same fourteen tactical
validation locations. Winning probability is the probability mass on verified
winning actions at those locations, **not a whole-game win probability**.

| Stage | Tactical highest-ranked choice correct | Probability on winning actions | Ordinary flat teacher agreement |
|---|---:|---:|---:|
| After teaching | 82.1% | 76.0% | 47.5% |
| Ordinary PPO | 60.7% | 58.1% | 37.4% |
| PPO with replay | 71.4% | 57.7% | 30.9% |

Replay improved tactical argmax retention relative to ordinary PPO, but did
not preserve the total winning probability or ordinary agreement. In replicate
zero its winning probability was slightly worse than ordinary PPO; in replicate
one it was slightly better. Both remained below their taught checkpoints.

| Stage | Wins against greedy | Wins against random | Cutoffs |
|---|---:|---:|---:|
| After teaching | 2 / 112 | 69 / 112 | 0 |
| Ordinary PPO | 1 / 112 | 58 / 112 | 0 |
| PPO with replay | 0 / 112 | 76 / 112 | 0 |

The random-opponent result is encouraging within this pilot, but it does not
establish stronger play against greedy. The greedy wins are too rare and the
sample too small for confident strength claims. Paired whole-board intervals,
per-replicate results, exact replay/VP accounting and checkpoint reconciliation
are retained in the independent audit artifacts linked below.

Against greedy, replay minus ordinary PPO was -0.89 percentage points; the
paired board-cluster 95% bootstrap interval was [-2.68, 0.00] points, conditional
on these sixteen board/replicate clusters. The mixed random/greedy comparison
was +7.59 points [0.89, 14.29], driven by random-opponent games. These are
exploratory small-sample intervals, not universal strength guarantees.
Mean own VP across the mixed final roles was 6.07 after teaching, 5.92 after
ordinary PPO and 6.17 with replay; VP is diagnostic and does not replace wins.

Actor-only teaching still leaves the critic handoff untreated. Correcting the
teacher does not by itself fix strategic planning or value learning, and an
anchor can preserve imperfect ordinary greedy preferences. The outcome supports
improving generalization/coverage and examining the value handoff before a
larger architecture or a long repeat run.

## Efficiency, numerical repair and rejected approaches

The model/observation sizes and ordinary inference cost are unchanged. There
are no new third-party dependencies. Win proofs gate out early-game scores and
use temporary public graph arrays; exact road search runs only for relevant
high-score choices. Set likelihoods are vectorized, with ordinary/tactical rows
split so each training row needs one trunk evaluation. Replay uses a fixed
32-row sample instead of reevaluating the whole demonstration shard every step.
Full snapshots, action recording, validation and probability ranking are
dashboard/audit work, outside the fast collector.

Observed PPO-update time summed to 19.82 seconds over 679 minibatch steps for
ordinary PPO and 26.92 seconds over 751 steps for replay. Recorded learner rows
were 52,637 and 52,919 respectively. Different KL stopping and trajectories
produced different work, so these totals are not an isolated overhead benchmark
or a claim of faster end-to-end training. Replay has a compute cost.

The first owned job stopped before cohort four at a strict value preflight.
Two near-zero predictions differed between small and large matrix kernels;
maximum observed batch discrepancy was 0.00000536. The repair reevaluates only
suspect rows with the scalar kernel, at the **same** existing tolerances.
It neither replaces stored predictions nor weakens stale-data rejection.
Seventy-seven PPO/learning tests passed, including stale-value rejection.
All three committed cohorts were replayed under the repair with identical
weights, Adam, shuffle, statistics and 24 episode fingerprints before resume.
Original/new images, protocol hashes and the exact numerical-only source change
are recorded in the [repair receipt](../output/tactical-retention-20261016/numerical-repair.json).
Config, seed ranges and finite cohort allowances did not change.

The two owned training-container lifetimes sum to about 6 minutes 15 seconds;
the repair interval and browser QA are separate elapsed time. In particular,
an interactive replay-download wait delayed QA after training had finished.
It did not extend the experiment. Every checkpoint and raw result is retained.

Rejected choices: altering historical greedy-v1 would invalidate comparisons;
single-action tactical targets would penalize equally valid wins; chance
lookahead would leak unavailable information; making the replay anchor default
would overstate mixed results; storing every game state during training would
add unnecessary collector work. A new frontend framework, cloud service and
larger network were unnecessary for this task.

## Interactive dashboard

Open **[http://127.0.0.1:8124/](http://127.0.0.1:8124/)**. The owned local server
is left running for you. Docker must remain running while you use it.

Choose a board seed, three/four players and a bot for each seat, then click
New game. Available choices include original, greedy, tactical, taught-r0/r1,
ppo-r0/r1 and replay-r0/r1. The new checkpoints are inspection candidates;
none replaces the original.

- Play/Pause, Step, speed controls and the timeline let you watch and rewind.
  Rewinding reuses recorded frames and does not consume RNG or change the game.
- The board shows settlements/cities, roads, robber, ports and current awards.
  Click a vertex to inspect adjacent production and port access.
- Neural moves display the top five legal alternatives and their softmax
  probabilities. The critic number is explicitly not a calibrated win rate.
- The action log records builds, trades, cards, dice and explicit discards.
  Verified missed wins are flagged, with an option to pause automatically.
- Player perspective exposes a selected bot's own resource/development cards.
  Exported debug JSON includes private data; it is never fed to other policies.
- The learning panel reads experiment progress. Playback runs separate games
  from fixed checkpoints; it does not modify or pause model training.

A full original-versus-tactical inspection match on seed 42 finished after
570 actions with player three winning. Rewind, stepping, hand inspection,
autoplay and JSON export were exercised. Its
[exported replay](../output/tactical-retention-20261016/dashboard-game-42.json)
is retained. One visible weakness is the original bot's consecutive bank trades
around actions 255–258; the dashboard makes such sequences inspectable.

The browser keeps one finite timeline, capped at 5,000 actions. The server
keeps at most eight live states and twelve explicitly registered checkpoint
models. The browser cannot submit arbitrary checkpoint paths. Current saved-
model playback supports observation-schema-2 models; economic/knowledge/graph
profiles require explicit future viewer support rather than silently guessing
their training configuration. Other engine viewers remain unchanged.

Restart from the main project using the learning container and explicit
read-only model mounts, for example:

    docker build --provenance=false --target learning-checks -t catan-learning-checks .
    docker run --rm --read-only --tmpfs /tmp:size=128m -p 127.0.0.1:8124:8124 --mount "type=bind,source=C:/Users/david/Documents/Coding/Catan/output/training/run-20261014/checkpoints/u00000350.pt,target=/models/original.pt,readonly" --mount "type=bind,source=C:/Users/david/Documents/Coding/Catan/output/tactical-retention-20261016,target=/results,readonly" catan-learning-checks python -m scripts.game_viewer --host 0.0.0.0 --no-browser --checkpoint original=/models/original.pt --checkpoint taught=/results/run/r0/taught.pt --checkpoint replay=/results/run/r0/anchored/u0028.pt --experiment /results/run

Stop the already-running owned dashboard first with
**docker stop catan-observatory-20261016** before reusing port 8124.

## Verification, artifacts and next steps

The final full implementation suite passed **1,108 tests** on the repaired
training image, and **26 Node viewer tests** passed on the final script,
including the in-flight-response/rewind regression. Ruff lint and formatting
passed. The independent audit regenerated all 80 lesson games, checked 717
selected high-score positions against direct engine branches, reconciled all
112 cohort checkpoints plus both taught baselines and 56 anchor sampler states,
and replayed all 672 final game roles with exact episode fingerprints.
Own VP was derived separately because the legacy observation-2 evaluation
format omits it; original evaluation files were preserved. The dashboard's
570-frame export matched exact engine/model/policy-stream replay.

Main implementation: rl/tactics.py, learning/tactics.py, the optional PPO anchor
hook, scripts/compare_tactical.py and scripts/game_viewer.{py,html,js}.
Old engine/geometry, checkpoints, human demonstration data and unrelated work
are preserved. Among the 97 pre-existing code/assets hashed at task start,
only rl/policies.py and learning/ppo.py changed.

Raw results: [comparison](../output/tactical-retention-20261016/run/comparison.json),
[teacher correction](../output/tactical-retention-20261016/teacher-correction-audit.json),
[independent audit](../output/tactical-retention-20261016/independent-audit.json),
[derived evaluation VP](../output/tactical-retention-20261016/evaluation-vp.json),
[numerical repair verification](../output/tactical-retention-20261016/numerical-repair-verification.json).
The retained offline auditor can reproduce the reconciliation in the frozen
repaired image; it does not apply optimizer updates.

Next experiments should address tactical coverage/generalization, ordinary
decision quality and an actor-preserving critic handoff separately. Reserve
new whole-game evaluation boards before any tuning. Continue collecting diverse
professional openings/midgame decisions, but do not assume more data alone will
solve retention. No further training or automatic model promotion follows from
this report.

In plain language: the teacher now recognizes the obvious wins it previously
missed, and the bot gets focused lessons on those situations. It learns much
of them, then forgets some during practice. Reminders help it rank a winning
move more often, but this reminder recipe did not make it beat greedy more
often. You can now watch every bot variant play, rewind questionable moves and
inspect what it chose instead of relying on aggregate scores alone.
