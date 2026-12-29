# What to do next, December 28, 2026

**Update, December 28:** both steps have been tried. [Self-play](self-play-trial.md) missed its
mark; [simulated lessons](simulated-lessons.md) passed theirs. The analysis below came before
either.

Recommendation: let the bot learn from its own games, starting with a small trial against a
mix of strong opponents. Copying has run out, and what it still loses is spread thinly over
many decisions. Nothing was trained for this analysis.

## What was measured

**The new bot is better in general, not only against greedy.** 96 new boards, every seat, 672
games per row, top choices. Even play is 28.6%. "Planner" means planned openings.

| One seat | The other seats | Win rate | 95% range |
|---|---|---:|---:|
| New bot, planner | Previous bot, planner | 37.2% | 33.6 to 40.8 |
| Previous bot, planner | New bot, planner | 19.8% | 16.8 to 22.8 |
| New bot, planner | New bot, own openings | 33.8% | 30.1 to 37.7 |

The planner is worth about 5 points against strong tables and 14.6 against greedy ones. It
assumes greedy opponents, so part of that edge is specific to them.

**Simulating every choice adds only a little.** One seat used the improved rules, but at each
roll and main-turn choice it played every option out on up to 42 fresh games and switched
when another did clearly better. 24 new boards, every seat, greedy opponents.

| Player, planned openings | Games | Win rate | 95% range |
|---|---:|---:|---:|
| Improved rules (the bot's teacher) | 6,720 | 67.0% | 63.7 to 70.0 |
| The same rules plus simulation | 168 | 67.9% | 60.1 to 75.6 |

Replaying each changed choice on fresh games gives a second, more hopeful estimate: 9.0
points (2.7 to 15.2). The two agree within their ranges, and together they suggest a gain of
roughly 5 points. The true figure could be near zero or near ten.

**No single weakness stands out.** Estimated gain by decision, in points per game:

| Decision | Per game | Gain |
|---|---:|---:|
| Which road to build | 5.1 | 2.0 (0.1 to 3.8) |
| City | 1.6 | 1.5 (-0.1 to 3.2) |
| End the turn | 7.1 | 1.5 (-1.1 to 4.3) |
| Buy a card | 6.7 | 0.9 (-0.8 to 2.6) |
| Trade with the bank | 5.5 | 0.9 (-1.4 to 3.4) |
| Play a card on the main turn | 0.5 | 0.8 (0.0 to 2.0) |
| Place a free road | 0.9 | 0.8 (0.3 to 1.5) |
| Roll, or play a card first | 4.2 | 0.8 (-0.5 to 2.1) |
| Settlement | 3.3 | -0.3 (-2.0 to 1.7) |

About 7 of the 9 points come from positions with five or more points on the board.

**Cost.** Simulation took 4.9 processor seconds per decision. The bot plays itself at about
336 decisions, or one game, per second on one core.

## Options compared

| Option | Likely gain | Cost | Verdict |
|---|---|---|---|
| More copying of the same rules | About 1 point | Low | No: the bot already matches its teacher |
| Simulate choices and teach them | About 5 points, uncertain | High per lesson | Second choice |
| Learn from its own games | Unknown, could pass its teacher | Moderate | **Next, as a trial** |
| Re-fit the planner for strong opponents | At most a few points | Low | After self-play improves later play |
| Label professional games | Unknown | High, by hand | No: lessons are not the limit |
| Trades between players | None against these bots | High | Needed before playing people |

Earlier self-play training failed. Those bots won about 1% against greedy, so wins taught
them almost nothing. This one wins often enough against copies of itself to learn from.

## Proposed trial

1. **Fix the yardstick.** Score every bot against three tables: greedy, the previous bot and
   the current bot. Greedy alone now rewards habits that only beat greedy.
2. **Add self-play support.** learning/ppo.py does not accept the tracked model yet, and the
   model's win predictor has never been trained.
3. **Train the win predictor first**, with moves frozen. Continue only if it predicts winners
   on unseen games better than the visible score does.
4. **Run a short trial** against a mix of current, previous and greedy opponents, with small
   updates and some of the teacher's lessons mixed in, so it does not forget.
5. **Judge it on new boards.** Success is at least 33% against tables of the current bot and
   no more than 2 points lost against greedy. Otherwise stop and use simulated lessons.

## Limits

- 168 games are too few to separate a small gain from none.
- Simulated choices exclude robber moves, steals, discards and opening roads.
- Simulations assumed greedy opponents and left card memory out of the simulated games.
- The gain figures by decision come from the same 168 games, and most include zero.
- Seeds 9,100,000,000 to 095 and 9,200,000,000 to 023 are now used.

## Files

Scripts and raw results are in output/next-step-20261228. simulating.jsonl has SHA256
342cfbdf011fb9cf69d5d8e120ad744e617042983e157a7c698305216462fbb6 and opponents.json has
bc8787faf80def31b38965fd39a1ce53294110bed184c48793dda2b3bb58f313.
