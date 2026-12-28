# Teaching the bot the improved rules

December 27, 2026. The new bot wins 63.8% against greedy opponents, where even play is
28.6%. The previous bot wins 53.0% on the same boards. Both use the
[opening planner](opening-planner.md). The goal was 58%.

## Results

192 new boards, seeds 9,000,000,000 to 191, every seat, three and four players. Each bot
played 1,344 games per row, and no game was cut off. Ranges resample whole boards.

| Player | Against greedy | 95% range |
|---|---:|---:|
| New bot | 63.8% (857 wins) | 61.1 to 66.4 |
| Previous bot | 53.0% (712 wins) | 50.1 to 55.8 |
| The teacher's rules, 26,880 games | 64.8% | 63.3 to 66.2 |
| Greedy, 26,880 games | 55.1% | 53.5 to 56.7 |
| New bot choosing its own openings | 49.2% (661 wins) | 46.2 to 52.2 |

All rows but the last use planned openings. On identical boards the new bot gained 10.8
points over the previous one (7.7 to 13.9). The planner is worth 14.6 points to the new bot
(11.2 to 17.9). The new bot won all 1,344 games against random opponents.

When it samples its moves instead of taking its top choice, the new bot wins 60.1% (57.4 to
62.9) and the previous bot 45.6%.

## What changed

- **Teacher.** Greedy with the six rules from [decision losses](decision-losses.md), plus
  planned opening settlements. The previous bot copied plain greedy.
- **Card memory.** The bot gets 15 more inputs from rl/hand_tracking.py, its seat's estimate
  of each opponent's cards. They use only what that seat could see.
- **Size.** Twice as wide: 48 values per board location and 256 in the shared layer. In a
  380,000-lesson trial this copied better (68.4% against 64.7%) at the same speed.
- **More lessons.** 30.7 million decisions from 288,000 games, about seven times as many as
  before. The games used 40,000 boards, replayed with new dice.

Training took 85 minutes on a Colab T4 with 8 processor cores and used 3.4 compute units.
The opening moves were planned on the laptop first. Only code and those moves were uploaded.

## How well it copies

Share of the teacher's exact choices matched in 200 unseen games:

| Decision | Match |
|---|---:|
| Roll, or play a card first | 98.3% |
| Opening road | 98.0% |
| Main turn | 97.9% |
| Choose whom to steal from | 75.3% |
| Place a free road | 73.3% |
| Move the robber | 71.3% |
| Opening settlement | 39.8% |
| All, without discards | 89.3% |

Matching rose from 85.8% at 4.4 million lessons to 88.5% at 15 million and 89.3% at the
end. It barely moved over the last 5 million, so more of the same lessons would add little.

## Limits

- This measures play against greedy opponents, who never adapt. It is not general strength.
- The bot is now within about a point of its teacher, and their ranges overlap. Copying these
  rules further cannot add much. A higher score needs a stronger teacher or learning from
  its own games.
- One training run was made, so the spread between runs is unknown. The teacher, card memory,
  size and lesson count changed together, so their separate effects are unknown.
- Without the planner the bot loses most of its gain. It learned planned openings only partly.
- Training seeds 8,000,000,000 to 8,000,039,999, development seeds 8,900,000,000 to 199 and
  the 192 test seeds are now used.

## Reproduce

In the learning image, with output mounted at /r:

    python -m scripts.teach_rules openings --judge /r/opening-planner-20261227/judge.pt --output /r/NEW.npz --chunks 1 --games 40000 --workers 12
    python -m scripts.teach_rules train --output /r/NEW --openings /r/NEW.npz --chunks 800 --games 360 --hidden 256 --width 48 --device cuda
    python -m scripts.teach_rules examine --output /r/NEW --judge /r/opening-planner-20261227/judge.pt --boards 192 --workers 12

Add --resume to continue a stopped run. Leave out --judge to test the bot's own openings.
Results are in output/taught-rules-20261227. run/final.pt has SHA256
102483c7a94bdfd6f6257b900ef125960b2a0d8645d97a341d5dfe9ba7da1975 and run/examination.json has
db3f7588452a19d45f6ee83fd46db83e00559aca41909477566e954e5cdb8321.
