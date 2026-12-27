# Simulated openings, December 27, 2026

Choosing only the two opening settlements by simulation doubles greedy's win rate.
Openings are a real weakness of greedy-v1, and of any model that copies it.

## Result

60 new boards (seeds from 6,100,000,000), both player counts, every seat: 420 roles.
Roads, all later play and all opponents are greedy-v1. Even play is 28.6%.

| Opening | Win rate | 95% interval (whole boards) |
|---|---:|---:|
| Greedy | 28.6% | even play |
| Simulated, one real game per role (236/420) | 56.2% | 51.2% to 61.2% |
| Simulated, 200 replays per opening | 56.9% | 54.9% to 58.9% |

The rule fixed beforehand needed about 34% to call openings a real edge. Every seat gained,
from 24 to 32 points. No game reached the action limit.

All 420 real games were replayed through CatanEnv with the original greedy_policy and the
recorded settlements. Every winner matched, and rule invariants held throughout.

## What the better openings look like

| | Simulated | Greedy |
|---|---:|---:|
| Dice odds (pips, both settlements) | 19.6 | 21.1 |
| Different resources (of 5) | 4.4 | 3.8 |
| Settlements on a port | 0.15 | 0.06 |

The search gives up some dice odds for more kinds of resource. It changed 89% of openings:
83% of first settlements and 49% of second ones.

**A follow-up without simulation (exploratory):** picking the spot with the most pips, plus
2 per resource type not yet owned and 1 for a port, won 40.4% (37.9% to 43.0%) on 60 other
boards (seeds from 6,200,000,000, 60 replays each). That is about 40% of the gain. Its
weights were not tuned.

## Method

scripts/opening_search.py considers greedy's five best spots plus three nominated by the
balance score above. Each gets 64 simulated games, the best four get 128 more and the best
two 256 more. Simulations use fresh dice and never the real game's RNG. Nothing is hidden
during setup. A direct reader of greedy-v1 plays about three times faster than the ordinary
environment; tests compare it with greedy_policy on every decision of 72 full games.

The run took 84.2 minutes with 12 workers: about 138 worker-seconds per role, or two choices.

    docker run --rm --network none --cpus 12 --memory 6g --mount "type=bind,source=${PWD}/output,target=/results" catan-checks python -m scripts.opening_search --output /results/NEW --workers 12

Add --resume to continue. Raw records: output/opening-search-20261227/run/records.jsonl,
SHA256 47b308d0af3cb38befb3b2ada58c4011ff419b318c30cd5b1b2ffed5a0b21d97.

## Limits

- The simulator assumes greedy opponents, and they were greedy, so it predicts them exactly.
  The gain against stronger or less predictable opponents will differ.
- Only settlements were searched. The later
  [opening planner](opening-planner.md) learns from more of them.
- All boards above are now used. Choose new seeds for training and later tests.
