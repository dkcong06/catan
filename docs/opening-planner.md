# Opening planner, December 27, 2026

The greedy-copy bot now plans its two opening settlements. Against greedy opponents it
won 52.4%, up from 29.2% on the same boards. Even play is 28.6%.

## Result

96 new boards (seeds from 6,400,000,000), three and four players, every seat: 672 games per
cell. No game reached the action limit. Ranges are 95% intervals over whole boards.

| Bot | Against greedy | Against random |
|---|---:|---:|
| With planner, top choice | 52.4% (48.2 to 56.5) | 99.9% |
| Without planner, top choice | 29.2% (25.7 to 32.4) | 99.6% |
| With planner, sampled | 49.0% (44.9 to 53.0) | 99.9% |
| Without planner, sampled | 25.7% (22.6 to 28.9) | 99.1% |

The top-choice gain is 23.2 points (18.3 to 28.1), comparing the same boards and seats.
The target set beforehand was 40%.

**Openings alone:** with greedy playing everything else, planned openings won 54.9% (52.4 to
57.4) over 200 replays of each of 420 roles, on the first 60 boards. Choosing by full
simulation won 56.9% on other boards. A plan takes about 18 ms for the first settlement and
2 ms for the second. Full simulation took about a minute of processor time per choice.

## How it works

1. Nominate eight spots with the rules from [simulated openings](opening-search.md).
2. Play the rest of setup forward for each, assuming every opponent opens like greedy. A
   first settlement also tries eight second settlements, so up to 64 finished openings.
3. A small judge, eight averaged networks, estimates each finished opening's win rate.
4. Take the first step toward the best one. The greedy-copy model makes every other choice.

The planner rebuilds the position from the ordinary Decision, which is all public during
setup. Tests compare it with the real game at every setup choice of 80 games.

## Training the judge

The examples are 2,415 simulated roles (4,830 choices, seeds from 6,300,000,000). The last 210
roles were held out. On those, the judge's favorite first settlement won 47.1% in simulation,
against 29.0% for greedy's and 53.5% for the best spot tried. For second settlements: 55.4%,
52.8% and 59.9%. "Best tried" is flattered by luck, because it picks the highest noisy rate.

Judge settings came from an earlier experiment on 420 of the training roles. They were not
tuned on the held-out roles or the final boards.

**Rejected first:** teaching the network the simulated choice directly. In a pilot its loss
stayed near uniform guessing over the eight nominated spots (about 2.1, where ln 8 is 2.08),
and its choices won no more than greedy's. A first settlement's value depends on what follows.

**Missing part:** 2,520 roles were planned. One Colab machine hung on part 6 (roles 630 to
734), and a logging error then stopped its retry. The loss was unrelated to the results.

## Limits

- The planner, its examples and the test all assume greedy opponents. Expect a smaller gain
  against anyone who opens differently.
- Only settlements are planned. Opening roads and all later play still copy greedy.
- The planner is a wrapper around the network, so its choices must not be used as PPO data.
- One judge was trained and tested. These boards are now used.

## Reproduce

    docker run --rm --network none --cpus 10 --memory 6g -e OMP_NUM_THREADS=1 --mount "type=bind,source=${PWD}/output,target=/r" catan-learning-checks python -m scripts.opening_planner fit --examples /r/opening-examples-20261227/parts --output /r/NEW

Then run the examine command with the same --output and
--checkpoint /r/greedy-copy-20261227/run/final.pt. Fitting takes about one minute and the
test about seven. Results are in output/opening-planner-20261227:

- judge.pt SHA256 bc917a5f2942e107be39ad07a324dcdf42a6da731ab73946a1292bc04a366424
- examination.json SHA256 3671e0643abfbfa22b5e62ff6f5968ffde05f0bceff739c7c7590071bd366b76
