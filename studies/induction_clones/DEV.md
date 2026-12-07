# Development record (width 32, seeds 0-7): exploratory

Everything here was measured on the development seeds and used to fix [`PREREG.md`](PREREG.md). None of it is a held-out result. Runs: [`dev32/`](dev32/EXPERIMENT.md) (240 SGD arm runs, CPU worker) and [`devfc32/`](devfc32/EXPERIMENT.md) (16 forecasts and the timing, A40 GPU). Summary file: `dev32/dev_summary.json` (`python -m studies.induction_clones.analyze dev`).

## Fork rule

On the saved development trunks (a checkpoint every 100 updates), selection-bank D first reaches 0.25 D* at update 800 for seeds 0, 1 and 3-7 and at 900 for seed 2, with D between 0.26 and 0.37 D* there (`results/dev_fork.json`). The checkpoint before is at 0.10-0.21 D*, so selection-bank D gains 0.12-0.17 D* per 100 updates around the fork and the window [0.25 D*, D*) can't be stepped over at this spacing and width.

## Learning rate

Plain SGD from each fork, arms gamma = 1/2, 1, 2 and the rotation, stream 1, at LR 0.05, 0.1 and 0.2 (horizon t = 250); streams 2-4 at 0.05 and 0.1. The stability criterion was fixed before the runs (held-out cross-entropy never more than 0.05 nats above its fork value). Largest excess per arm:

| LR | gamma = 1/2 | gamma = 1 | gamma = 2 | rotation | stable everywhere |
|---|---|---|---|---|---|
| 0.05 | 0.000 | 0.000 | 0.000 | 0.000 | yes |
| 0.1 | 0.010 | 0.019 | 0.033 | 0.011 | yes |
| 0.2 | 0.074 | 0.080 | 0.518 | 0.080 | no (6 runs, 3 seeds) |

The pre-stated rule (half the largest fully stable grid LR) gives eta = 0.05. At gamma = 2 the root's step is four times larger, and at seed 0's fork the restricted sharpness of the nine-coordinate model reaches 19 (gradient-flow units), so eta x lambda would be 1.9 at LR 0.1, close to plain SGD's stability edge; the unstable LR 0.2 runs are mostly gamma = 2.

## Crossing definition and its spread

SGD noise in D is large near D* (the follow-up's stage 3 saw D fall back below D* in 140 of 150 runs), so the raw first crossing is noisy. Over 8 seeds x 4 streams at LR 0.05, the pooled within-seed SD of the ordinary arm's crossing across streams is 53 updates for the raw first crossing, 49, 35, 26, 24 and 24 updates for centered moving averages over t +- 2, 5, 10, 15 and 20, and the SD of the paired delay T_1/2 - T_2 is 68, 42, 34, 26, 18 and 15. The gain in the ordinary arm's spread stops at t +- 10, which is the locked window. delta_min = 2 x 25.7, rounded to 50 updates.

## The clones separate, in the opposite order to their initial slopes

At LR 0.05, crossings (updates after the fork, mean over 4 streams) and the paired delay per stream:

| seed | fork | T_1/2 | T_1 | T_2 | Delta = T_1/2 - T_2 (streams 1-4) |
|---|---|---|---|---|---|
| 0 | 800 | 957 | 1020 | 1160 | -206, -193, -208, -204 |
| 1 | 800 | 803 | 892 | 1047 | -257, -207, -242, -270 |
| 2 | 900 | 819 | 851 | 919 | -102, -89, -128, -80 |
| 3 | 800 | 917 | 982 | 1134 | -228, -230, -216, -196 |
| 4 | 800 | 990 | 1130 | 1389 | -396, -371, -416, -413 |
| 5 | 800 | 1202 | 1375 | 1766 | -509, -558, -565, -626 |
| 6 | 800 | 1077 | 1174 | 1401 | -338, -352, -277, -328 |
| 7 | 800 | 1230 | 1354 | 1551 | -318, -330, -311, -324 |

The clone with the fourfold step on A (gamma = 1/2) reaches D* first and the one with the fourfold step on the root (gamma = 2) last, on every seed and stream, by 80-626 updates, 9-36% of the ordinary time. The stream-to-stream spread of a seed's delay is small beside the delay itself. At LR 0.1 and 0.2 the order is the same on every seed (stream-1 delays -50 to -525 and -115 to -329). The rotation arm's D stays within 1e-6 of the ordinary arm's and its crossing within 0.01 update.

The exact initial rates point the other way: at seed 0's fork dD/dt(0) is 0.106, 0.111 and 0.154 for gamma = 1/2, 1 and 2 (stage 0, 4,096-draw bank), so the initial-slope extrapolation predicts gamma = 2 first. The root's term S_B is larger than A's term S_A on every development seed but seed 3 (rate bank, table below), so multiplying it by four speeds the start but not the onset.

## Reduced model: it never reaches D*

Forecasts from the eight fork checkpoints (`devfc32/results/forecasts/s<seed>_n8192_rtol1e-06.json`; 8,192-draw prediction bank, LSODA rtol 1e-6, t = 0-250, float64 on the A40, CPU agreement 1e-11). Every flow, nonlinear and linearized, for every gamma on every seed levels off well below D*: the nonlinear flow's largest D is 0.29-0.43 D* (seed by seed 0.33, 0.36, 0.40, 0.43, 0.40, 0.38, 0.31, 0.29), reached by t of about 20-50, and the linearized flow's is within 0.012 D* of it. The three clones end at the same D to within 0.003 D*: with any positive diagonal preconditioner, the flow descends to the same restricted minimum of the prediction-bank loss in the nine-dimensional slice, so M_gamma changes only the transient. In the transient (t = 2) gamma = 2 is ahead and gamma = 1/2 behind, the opposite of the actual SGD order. With three coordinates per group the subspace holds the directions that change D at the checkpoint, but the loss is minimized within it after a few gradient-flow units, long before the ordinary arm's crossing at t of about 50.

Convergence (seeds 0 and 1, nonlinear flow, t = 0-100):

| seed | bank, rtol | largest D / D* (gamma = 1/2, 1, 2) | gradients per gamma |
|---|---|---|---|
| 0 | 2,048, 1e-6 | 0.374, 0.374, 0.373 | 448-544 |
| 0 | 8,192, 1e-5 | 0.331, 0.331, 0.330 | 372-448 |
| 0 | 8,192, 1e-6 | 0.331, 0.331, 0.330 | 524-707 |
| 0 | 8,192, 1e-7 | 0.331, 0.331, 0.330 | 637-774 |
| 0 | 16,384, 1e-6 | 0.329, 0.329, 0.329 | 429-589 |
| 1 | 2,048, 1e-6 | 0.378, 0.379, 0.380 | 441-724 |
| 1 | 8,192, 1e-5 | 0.361, 0.361, 0.361 | 332-410 |
| 1 | 8,192, 1e-6 | 0.361, 0.361, 0.361 | 577-797 |
| 1 | 8,192, 1e-7 | 0.361, 0.361, 0.361 | 525-663 |
| 1 | 16,384, 1e-6 | 0.352, 0.352, 0.352 | 435-672 |

The solver tolerance changes nothing at 4 decimals, so rtol 1e-5 is locked (fewest gradients). The level the flow reaches falls slowly as the bank grows (a small bank lets the slice overfit it), and in every case it stays near a third of D*, so no bank size within reach changes the forecast of no crossing. The flow keeps 8,192 draws, affordable at width 64.

## The initial rates are dominated by bank noise

On the 8,192-draw prediction bank, dD/dt(0) for gamma = 1 is negative on 6 of 8 development seeds (for example -0.053 at seed 1), and seed 0's is 0.018 against 0.111 on a 4,096-draw bank (stage 0). Sampling 48 chunks of 1,024 fresh draws at seed 0 shows why: the per-chunk SD of the gamma = 1 rate is 0.078 (0.071 with Bayes-posterior targets instead of sampled labels, so label noise is not the cause), almost all of it in the shared S_rest term (chunk SD 0.073), against means of S_A = 0.002 and S_B = 0.015 with chunk SDs of 0.002 and 0.008. An 8,192-draw estimate of the rate therefore has an SD of about 0.027 around a mean of about 0.10. A 262,144-draw rate bank brings that to about 0.005 and costs one gradient, so the slope baseline uses it (`results/dev_rates_large_s<seed>.json`):

| seed | dD/dt(0), gamma = 1/2, 1, 2 (rate bank) | S_A | S_B | S_rest |
|---|---|---|---|---|
| 0 | 0.097, 0.102, 0.145 | 0.0018 | 0.0145 | 0.0861 |
| 1 | -0.018, -0.012, 0.024 | 0.0011 | 0.0123 | -0.0257 |
| 2 | 0.010, 0.014, 0.032 | 0.0001 | 0.0062 | 0.0078 |
| 3 | 0.013, 0.016, 0.008 | -0.0017 | -0.0031 | 0.0207 |
| 4 | 0.075, 0.084, 0.114 | -0.0004 | 0.0098 | 0.0744 |
| 5 | 0.022, 0.029, 0.038 | -0.0014 | 0.0026 | 0.0275 |
| 6 | -0.008, -0.005, 0.004 | -0.0003 | 0.0031 | -0.0078 |
| 7 | 0.041, 0.048, 0.080 | 0.0004 | 0.0107 | 0.0374 |

Even with the rate bank, gamma = 2 has the largest initial rate on 7 of 8 seeds, and the slope extrapolation gets the sign of Delta right on 1 of 8 (seed 3, where S_B < 0), while SGD's D rises from the first logged step on every seed, including seeds 1 and 6 whose population rate for gamma = 1 is negative. Within the first t = 1 (20 updates) of SGD, gamma = 2 is already the lowest of the three on seeds 0, 1 and 6. The instantaneous gradient-flow rate describes only the first few updates.

## Scoring dry run

`score.py` on these development runs, relabelled as seeds 8-15 (a code check, not a result): the reduced and linearized models give no crossing, so they predict no Delta on any seed and the quantitative timing claim fails; the slope baseline predicts Delta on 6 seeds (2 have a non-positive rate) with a median absolute error of 712 updates and the right sign on 1 of 8; the shared-onset baseline's median absolute error is 287 updates.

## Hardware

Measured (`devfc32/results/timing/`): on the A40 a width-32 SGD update takes 8 ms, a scoring-bank evaluation 0.03 s and a float64 reduced-model gradient on 8,192 draws 0.07 s; at width 64 an update takes 6 ms alone and 13 ms with four processes sharing the GPU, an evaluation 0.05-0.1 s, the float64 gradient 0.44 s (1.9 s with four sharing, so float64 throughput is the limit). On 4 CPU threads, width 64 takes 74 ms per update, 1.5 s per evaluation and 5 s per float64 gradient. On the development CPU worker under load, evaluations (about 1.5 s each) dominated the arm runs, and single-thread float64 forecasts did not finish one gamma in 95 minutes. Stages 2 and 3 therefore run on one GPU.
