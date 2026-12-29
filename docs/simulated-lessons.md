# Simulated lessons

December 28, 2026. The self-play bot learned from 288,763 of its own decisions, each replayed with
new dice for every legal move. **It passed its test.** It won 43.0% against tables of the
[current bot](taught-rules.md), where the mark was 33%, and 74.0% against greedy, 12.1 points
more than the current bot. It is the strongest bot so far,
and became the official one on December 29.

## Results

288 new boards, seeds 9,600,000,000 to 287, every seat, three and four players. Each row is
2,016 games with planned openings and top choices. Even play is 28.6%. Ranges resample
whole boards. The pass mark was written down before any lesson was made, and the bot was
chosen before any of these games (protocol.json and choice.json).

| Opponents | New bot | Current bot | Difference |
|---|---:|---:|---:|
| Tables of the current bot | 43.0% (40.9 to 45.1) | 28.6%, by definition | |
| Greedy | 74.0% (71.9 to 76.0) | 61.9% (59.6 to 64.1) | +12.1 (9.7 to 14.5) |
| Tables of the self-play bot | 40.7% (38.7 to 42.7) | not played | |

No game was cut off.

| Rule | Result |
|---|---|
| At least 33% against tables of the current bot | **Met**, 43.0% |
| At most 2 points lost against greedy | **Met**, 12.1 gained |

## How it works

1. **Lessons.** The self-play bot played practice games in one seat, half against improved
   rule players and half against greedy. At up to six of its real decisions per game, every
   legal move was tried in eight simulated games with new dice. Cards the seat could not
   have seen were dealt again each time. Discards and planned settlements were left out.
2. **Scoring.** Simulations did not run to the end. The bot's own win predictor scored them
   after two and four of the seat's next turns.
3. **Adviser.** A second network learned how much better each move did than the others at
   that decision. The bot itself did not change.
4. **Play.** The bot adds the adviser's scores, times 40, to its own preferences and plays
   the top move. Discards stay the original bot's.

288,763 lessons came from 48,128 practice games. Two eight-processor Colab machines needed
under four hours.

### Why four turns are enough

In 200 positions, scores after a few turns were compared with games played to the end.

| Simulated turns | Luck in one game | True correlation with finished games |
|---:|---:|---:|
| 1 | 3.9 points | 0.72 |
| 2 | 6.4 points | 0.87 |
| 4 | 10.0 points | 0.94 |
| 8 | 15.3 points | 0.96 |
| To the end | 27.3 points | 0.98 |

A four-turn score needs about a seventh of the games for the same precision, and each game
is shorter.

## Choosing the bot

Each recipe was checked on 5,376 held-out positions, from boards that were never lessons.

| Recipe | Agreement with unseen simulations |
|---|---:|
| A quarter of the lessons, 10 passes, from the bot's own network | 0.46 |
| All lessons, otherwise the same | 0.50 |
| Average of the two- and four-turn scores | 0.51 |
| Starting from the win predictor instead | 0.54 |
| Both changes | 0.54 |
| Both changes, 20 passes, stronger weight decay (chosen) | 0.57 |

The win predictor scored the lessons, so it could be fooling itself. Simulated games played
to the end agreed with it: the chosen adviser gained 0.48 points of win chance per decision
(standard error 0.09) at weight 40, where the predictor said 0.60.

Then ten choices each played 1,792 games against tables of the current bot and 1,792 against
greedy, on 256 boards kept out of the lessons. The gain is over the self-play bot on the same
boards, with its standard error.

| Choice | Against the current bot | Gain | Against greedy | Gain |
|---|---:|---:|---:|---:|
| Self-play bot, no adviser | 29.3% | | 65.1% | |
| **Chosen adviser, weight 40** | 44.4% | +15.1 (1.6) | 72.7% | +7.6 (1.5) |
| The same, weight 80 | 42.6% | +13.3 (1.7) | 73.8% | +8.8 (2.1) |
| The same, weight 20 | 42.9% | +13.6 (1.4) | 71.0% | +6.0 (1.2) |
| Four other recipes, weight 40 | 43.1 to 43.4% | +13.8 to +14.1 | 73.3 to 75.1% | +8.2 to +10.0 |
| Three recipes, advice alone | 40.2 to 41.5% | +10.9 to +12.2 | 71.3 to 72.7% | +6.2 to +7.6 |

The recipes at weight 40 are within luck of each other. Blending beat advice alone.

The protocol named development boards 9,590,000,000 to 095 for this step. The held-out lesson
boards were used instead, because their openings were already planned. The final boards were
not touched.

## What did not work

Scoring each move with the win predictor directly, without simulating, looked good on held-out
positions (+0.57 points per decision). In 148 matched sets of real games it did not help:
trusted fully, it was 8 points worse, with a standard error of 7. Simulated turns matter.

## What changed in its play

The new bot's top choice differs from the self-play bot's in 31% of the held-out positions.
Gains are the win predictor's estimate over the simulated games, in points of win chance.

| Kind of decision | Positions | Changed | Gain per decision |
|---|---:|---:|---:|
| Main turn | 3,214 | 31% | +0.81 |
| Free roads from a card | 93 | 56% | +1.30 |
| Opening roads | 250 | 33% | +0.91 |
| Before rolling | 558 | 9% | +0.21 |
| Moving the robber | 868 | 38% | 0.00 |
| Choosing whom to rob | 393 | 42% | -0.27 |

- **Better roads matter most.** On main turns, 259 of the 1,000 or so changed choices picked a
  different road, worth 4.5 points each (standard error 0.6).
- **It builds more and buys fewer cards.** Roads rose from 20.5% to 25.5% of main-turn choices,
  and development cards fell from 21.7% to 17.5%.
- **The adviser does not help with the robber.** It changes many of those choices for no gain.
  Leaving the robber to the original bot is worth testing next.

## Limits

- The simulated players follow the improved rules, not the bot.
- The lessons come from the self-play bot's games. The new bot reaches other positions, which
  these lessons do not cover.
- Every opponent was a bot from this project. Strength against people is unknown.

## Reproduce

Seeds 9,600,000,000 to 287 are used. The bot is output/simulated-lessons-20261228/run/final.pt
(SHA-256 40f1a902...4008). In the learning container:

```
python -m scripts.simulated_lessons --output LESSONS --bot SELF_PLAY_BOT \
  --openings OPENINGS --chunks 188 --workers 8
python -m scripts.simulated_lessons --output HELD_OUT --bot SELF_PLAY_BOT \
  --openings OPENINGS --chunks 7 --positions 3 --count 24 --held-out
python -m scripts.teach_advice --lessons LESSONS --held-out HELD_OUT --bot SELF_PLAY_BOT \
  --output NEW_BOT --start critic --target both --epochs 20 --weight-decay 0.1 --weight 40
```

The bot was taught on a Colab T4 by an earlier copy of the last script, which calls the same
teaching code. A repeat should score alike but will not match bit for bit. The trial used
about 3.1 Colab units. All 1,344 tests, lint and formatting passed on the final code.
