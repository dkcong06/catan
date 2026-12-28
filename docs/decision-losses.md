# Where games are lost after the opening, December 27, 2026

Greedy wastes roads. Six simple rule changes, two of them using tracked opponent hands,
raise its win rate with planned openings from 53.9% to 64.1% on new boards. Even play is
28.6%. All opponents are plain greedy-v1.

These are rules, not a trained model. The network does not know them yet.

## Final test

60 new boards (seeds from 6,700,000,000), every seat with three and four players, 40 games
per seat: 16,800 games per row. The sets were fixed before these boards were played.
Ranges are 95% intervals over whole boards; gains are paired.

| Rules after a planned opening | Win rate | Gain in points |
|---|---:|---:|
| Plain greedy | 53.9% (51.2 to 56.6) | |
| Two road rules | 60.4% (57.9 to 63.0) | +6.5 (5.3 to 7.8) |
| Roads, robber, discards | 62.1% (59.6 to 64.6) | +8.2 (7.0 to 9.5) |
| All six, with tracked hands | 64.1% (61.8 to 66.4) | +10.3 (9.0 to 11.6) |

## One change at a time (exploratory)

30 boards (seeds from 6,600,000,000), 8,400 games per row. Plain greedy won 49.8%.

| Change | Gain in points |
|---|---:|
| aimed_roads: build only toward a new open spot at most two roads away | +5.1 (3.9 to 6.4) |
| spare_roads: skip a road that delays the nearest building | +2.7 (1.8 to 3.8) |
| monopoly_tracked: save Monopoly until about three cards are expected | +1.6 (1.0 to 2.3) |
| robber_leader: aim the robber at the public leader | +1.4 (0.6 to 2.2) |
| steal_tracked: steal the likeliest useful card | +1.0 (-0.1 to 2.0) |
| keep_target: discard cards the nearest building does not need | +0.9 (0.3 to 1.6) |
| hold_knights | -0.6 (-1.8 to 0.6) |
| real_spots: aim for a settlement only when a spot is open | -0.6 (-1.7 to 0.4) |
| spare_cards: skip a card that delays a building | -5.9 (-8.1 to -3.9) |
| no_cards | -11.4 (-14.4 to -8.7) |
| aim_city: always aim for a city first | -12.2 (-13.9 to -10.5) |

## Which decisions lose the most

One decision of each kind was sampled from each of 210 games (30 boards, seeds from
6,500,000,000). Every legal choice was simulated with greedy play afterwards; long discard
lists were limited to 16. The apparent best was then compared with greedy's choice on 160
fresh paired games. Loss is the gain times how often that decision occurs per game.

| Greedy's decision | Per game | Estimated loss, points per game |
|---|---:|---:|
| Build a road | 6.7 | 23.2 (16.2 to 31.0) |
| Trade with the bank | 4.7 | 7.1 (3.4 to 11.4) |
| End the turn | 5.2 | 6.4 (-0.3 to 14.1) |
| Roll, or play a card first | 5.3 | 6.0 (2.0 to 10.3) |
| Build a settlement | 2.3 | 5.0 (2.2 to 8.2) |
| Buy a development card | 6.8 | 3.6 (-1.2 to 8.6) |
| Place a free road | 1.0 | 2.5 (1.1 to 4.1) |
| Upgrade to a city | 1.3 | 2.0 (0.0 to 4.8) |
| Place an opening road | 2.0 | 1.3 (0.4 to 2.3) |
| Discard | 1.8 | 1.1 (-0.3 to 2.5) |
| Move the robber | 8.1 | -1.4 (-8.5 to 5.8) |
| Choose whom to steal from | 4.9 | -3.0 (-5.9 to -0.4) |

Do not add these up: each assumes every other decision stays greedy, and fixing one shrinks
the others. A negative number means the short search picked worse choices than greedy, not
that greedy is perfect there. In most road cases the better choice was a different road.

## Tracking opponents' cards

rl/hand_tracking.py follows income, costs, trades, discards, Year of Plenty and Monopoly,
which are all public. Only the card in a steal between two other seats is hidden, about 11
times per game. The tracker keeps every possible combination of hands with its exact
probability. Tests compare it with a separate exact calculation.

At the start of the watcher's turns in 120 greedy games:

| Players | Cards right, sizes and bank only | Cards right, tracked | Hand fully known |
|---|---:|---:|---:|
| 3 | 72.9% | 95.0% | 60.6% |
| 4 | 64.1% | 94.6% | 56.8% |

The same steal and Monopoly rules with opponents' real hands gained +1.0 and +1.7 points, no
more than tracking. Better resource tracking would therefore add little to these two rules.
Development cards are still inferred only from which cards are unseen, and hints from
behavior are ignored. Part of the Monopoly gain may come from waiting, not from tracking.

The simulations above use the tracker, so they never see hidden cards. A first scan without
it was stopped after 28 games and is not used.

## Limits

- Everything is measured against greedy opponents, who never adapt.
- The rule thresholds (two roads, 60%, three cards) were picked once and not tuned.
- The scan changes one decision and then plays greedy, so it misses gains from longer plans.
- Openings came from the planner, not from the network. The network bot was not changed.
- Seeds 6,500,000,000 to 029, 6,600,000,000 to 029, 6,700,000,000 to 059 and 6,800,000,000 to
  119 are now used.

## Reproduce

In the learning image, with output mounted at /r:

    python -m scripts.decision_losses --judge /r/opening-planner-20261227/judge.pt --output /r/NEW
    python -m scripts.rule_changes --judge /r/opening-planner-20261227/judge.pt --output /r/NEW.json --sets aimed_roads+spare_roads

The scan took 41 minutes with 12 workers. Results are in output/decision-losses-tracked-20261227
and output/rule-changes-20261227. confirm.json has SHA256
fadb86a988600f62ec76a85f392ac4c8efafc22bf30566af6e3b91ff53537789.
