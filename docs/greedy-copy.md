# Copying greedy, December 27, 2026

A fresh model trained only to copy greedy-v1 now plays about as well as greedy.
It is the strongest saved policy so far. It is not promoted or used by the viewer.

## Result

96 new boards (seeds from 6,000,000,000), both player counts, every seat: 672 games
per row, no cutoffs. Even play against greedy opponents is 28.6%, not 50%.

| Player | Against greedy | 95% interval (whole boards) | Against random |
|---|---:|---:|---:|
| New model, top choice | 184/672 = 27.4% | 24.6% to 30.2% | 98.8% |
| New model, sampled | 165/672 = 24.6% | 21.3% to 27.8% | 99.0% |
| Earlier best recipe (Ordinary), sampled, other boards | 47/672 = 7.0% | not comparable | 85.9% |

On unseen greedy games it picks greedy's move 87.6% of the time (loss 0.30; guessing
uniformly is 1.92). Weakest areas: free roads 64%, opening settlements 80%, main turns 86%.
Some opening misses are ties that greedy breaks by position number.

## What was wrong

1. **Learning rate too low.** Recent teaching used 0.0001. On 2,048 lessons that left
   opening settlements at 0% agreement after 500 steps; 0.001 reached 40% unseen.
2. **Averaged tiles.** graph_heads averages neighboring tiles, so vertices touching one,
   two or three identical tiles look the same. graph_sum_heads adds them.
3. **Tiny inputs.** A card was 1/19 and a six 5/36 beside zero/one flags. graph_sum_heads
   rescales them. Together 2 and 3 raised unseen opening agreement from 40% to 61%.
4. **Few lessons.** Earlier fits repeated 2,048 to 4,096 positions. This run used
   4,424,192 rows once each.

The small comparison was one seed per variant. The full run changed all four things
together, so it does not measure each one's share of the win-rate gain.

## Recipe

scripts/copy_greedy.py: 128 rounds of 360 greedy self-play games, batch 512, Adam from
0.001 decaying to 0.00005, clipping at 1.0, actor only. A quarter of games replace 10% of
choices with random legal moves and a quarter replace 30%; labels stay greedy. All setup
rows and half of the others are kept. The last model is the one examined. It took 57.6
minutes on 6 training threads and 3 game workers.

    docker run --rm --network none --cpus 10 --memory 6g --mount "type=bind,source=${PWD}/output/greedy-copy-20261227,target=/results" catan-learning-checks python -m scripts.copy_greedy train --output /results/NEW --chunks 128 --threads 6
    docker run --rm --network none --cpus 12 --memory 8g --mount "type=bind,source=${PWD}/output/greedy-copy-20261227,target=/results" catan-learning-checks python -m scripts.copy_greedy examine --output /results/NEW --workers 12

Checkpoint: output/greedy-copy-20261227/run/final.pt, SHA256 45509cbc3afe288fef1104f91eafaa4917813e0416874fa41934b6ec3a93ee29.
Its critic is untrained.

## Schedule fixes made at the same time

- The default opponent schedule tied opponents to a player count when the list had an even
  length. The October hypotheses runs met greedy only in three-player games, and random and
  the frozen original only in four-player games. opponent_assignment now crosses all three.
- scripts.route_curriculum never put the learner in three-player seat 0. Reference and
  learner games now use separate counters. Regenerated data will differ from October's.

## Limits

One training seed. Copying greedy cannot by itself go much beyond greedy, and the engine
has no player trading. These exam boards are now used; choose new seeds for the next test.
