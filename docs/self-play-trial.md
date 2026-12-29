# Self-play trial

December 28, 2026. The bot practised for 107,520 games against itself, the current bot and
greedy. **It missed the pass mark.** It won 30.0% against tables of the current bot, and the
mark was 33%. It did improve a little: 2.7 points against greedy and 4.1 against the
previous bot. The [taught-rules bot](taught-rules.md) stayed the official best bot.

## Results

288 new boards, seeds 9,500,000,000 to 287, every seat, three and four players. Each row is
2,016 games with planned openings and top choices, and no game was cut off. Even play is
28.6%. Ranges resample whole boards. The pass mark, the boards and the use of the last
checkpoint were written down before any result (protocol.json).

| Opponents | Trained bot | Current bot | Difference |
|---|---:|---:|---:|
| Tables of the current bot | 30.0% (28.4 to 31.6) | 28.6%, by definition | |
| Greedy | 65.1% (62.8 to 67.5) | 62.4% (60.0 to 64.8) | +2.7 (0.9 to 4.6) |
| Tables of the previous bot | 43.2% (41.4 to 45.1) | 39.1% (37.2 to 41.1) | +4.1 (2.1 to 6.1) |

| Rule | Result |
|---|---|
| At least 33% against tables of the current bot | **Missed**, 30.0% |
| At most 2 points lost against greedy | Met, 2.7 gained |

Progress checks on 96 separate boards, used only to notice a collapse:

| Update | Against the current bot | Against greedy |
|---|---:|---:|
| 210 | 29.5% (26.9 to 32.1) | 65.8% (61.8 to 69.5) |
| 573 | 29.2% (26.5 to 31.7) | 67.6% (63.2 to 71.7) |

## Why the gain was small

- **Practice barely changed the bot.** Its top choice differs from the starting bot's in 4.2%
  of 11,777 real decisions: 2.1% on main turns, 8.4% when moving the robber and 27.1% when
  placing free roads. Discards were not compared.
- **Each lesson was mostly luck.** Four separate batches of 128 games taught the starting bot
  in directions that agreed by only 0.05 on average, where 1 is identical. The six pairs
  ranged from -0.02 to 0.13.
- **Who wins is hard to predict.** The win predictor explains 28% of the spread in winners.
- **Steps were small.** The average change per update stayed below 0.004 against a limit of
  0.02, and the learning rate shrank as planned. The bot had already changed as much by
  update 573 as it had at the end.

The trial does not show whether bigger steps or many more games would have done better.

## How it worked

1. **Win predictor first.** It learned from 19,200 games between copies of the teacher, with
   the bot's moves frozen. On 512 unseen games its average squared error was 0.156, against
   0.172 for the visible score and 0.217 for a constant guess. The gain over the score was
   0.016 (0.012 to 0.021), so the trial went on.
2. **Practice.** 840 updates of 128 games: half all-learner tables, three eighths against the
   current bot and one eighth against greedy. Openings came from the planner and were never
   lessons.
3. **Reminders.** Each step mixed in 256 of the teacher's decisions at a weight of 0.1.
4. **Settings.** Learning rate 1e-4 falling to 1e-5, clip 0.15, entropy bonus 0.01, three
   passes per update. The bot and the win predictor share no weights or optimizer.

## Cost and an interruption

One Colab T4 machine with 8 processor cores, 6.58 units in total. Each update took about 10
seconds.

Docker on the laptop crashed at update 263 and lost the Colab sign-in. The run continued
from the copy saved at update 252. The first three repeated updates matched the originals in
every logged number. The cause of the crash is unknown.

A test found one bug before the run: on a processor-only machine the frozen opponent shared
memory with the learning bot. It is fixed and has its own test.

## What this suggests next

The plan said to switch to simulated lessons if the trial missed. The measurements agree:
replaying one position many times removes the luck that hid the signal here. This is not yet
shown to work. [Next steps](next-steps.md) estimated about 5 points from simulating choices,
possibly none, and a taught bot would keep only part of that.

The trained bot is a reasonable starting point, because all three comparisons point the same
way. It has not been promoted.

## Files

| File | SHA256 |
|---|---|
| output/self-play-20261228/run/final.pt | 607dd6081fcae164e9c21d41727835bcee0140bc198c853114f7474a6cf7640f |
| output/self-play-20261228/final-test.json | f4af655e38662367d117216cbd8bd151cc81fc978b46608d5dd30d44e12d3b0f |

That folder also holds the protocol, logs, progress checks and diagnosis script. The code is
learning/self_play.py and scripts/self_play.py:

    python -m scripts.self_play train --output DIR --start BOT.pt --openings openings.npz
    python -m scripts.self_play examine --output FILE.json --bot BOT.pt --start BOT.pt

Seeds 9,490,000,000 to 095 and 9,500,000,000 to 287 are now used.
