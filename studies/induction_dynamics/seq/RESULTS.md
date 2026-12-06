# Experiment 6 results (fact sheet)

Across all 9 (seed, checkpoint) cases, block nomination transfers to held-out prompts: the nominated block has the largest held-out response every time, and signs and ranks agree almost perfectly. It doesn't predict later learning, though. The pulse along the nominated block's ∇C gives a one-step rise in D that fades or reverses, and the D* crossing moves by a few updates at most: a shift of 0 on the 50-update grid in 27/27 nominated pairs, with 0 of 54 runs censored. All step-4 dynamics are under Adam (PLAN.md section 4), so this is a weaker test of the brief's gradient-flow mechanism than steps 2-3.

The plan, the nomination rule, D*, the branch-point rule, the pulse norm and the horizon are as preregistered in `PLAN.md` (commit 3d5a265, section 8 and the amendments). Every number below comes from `results/summary.json` (`python -m studies.induction_dynamics.seq.summarize`), which is computed only from `results/{regen,nomination,pulse,branch}_s{0,1,2}.json`. Figures come from `plot.py`: `../figures/fig5_seq_regen.pdf`, `fig6_seq_step3.pdf` and `fig6_seq_step4.pdf`.

## Runs

| seed | where it ran | regen wall time | checkpoints |
|---|---|---|---|
| 0 | coordinator CPU, 1 torch thread | 297 s | regenerated |
| 1 | worker CPU, 22 threads, on an H100 pod (the CPU timed faster than the GPU: 6.4 against 8.7 ms/update) | 72 s | regenerated |
| 2 | worker CPU, 22 threads, on an H100 pod (5.6 against 9.4 ms/update) | 76 s | regenerated |

- **Configuration.** Retrieval TreeTN, r = 32, peak LR 3e-4, 60,000-update cosine schedule stopped at 6,000, float32 training, float64 analysis, CPU data generator.
- **Device records.** Seeds 1 and 2 record device, threads and dtypes in every results file. Seed 0's nomination, pulse and branch files predate those fields; its `regen_s0.json` records `device: cpu, threads: 1`.
- **Pod spend.** Seeds 1 and 2 ran on H100 pods the coordinator launched, but on the pods' CPUs; no Experiment 6 computation used a GPU. The pod spend is recorded in the study's `STATUS.md`, not here.

## Reproduction gate (`regen_s*.json`, `gate`)

| seed | t90 (window 1,777-2,588) | loss points inside the raw original envelope | inside envelope ± 0.05 | smallest margin to the widened edge | gate |
|---|---|---|---|---|---|
| 0 | 2,150 | 7/8 | 8/8 | 0.049 | passed |
| 1 | 2,050 | 6/8 | 8/8 | 0.044 | passed |
| 2 | 2,250 | 7/8 | 8/8 | 0.048 | passed |

The original seeds reached t90 at 2,091-2,250. In all three regenerated runs copying is learned first: held-out C rises to about 1.1-1.2 by update 300-400, while D is still at 0.01-0.02. D then crosses D* = 1.2576 at update 1,200, 1,150 and 1,250 for seeds 0, 1 and 2 (the first crossing in the 50-update regen log). D at update 6,000 is 3.31, 3.17 and 3.16, above the Bayes D of 2.5152, so the model's margins on these probe families are more confident than Bayes. C peaks at 6.46, 6.67 and 6.20 (`fig5_seq_regen`).

## Branch checkpoints and nominations (`nomination_s*.json`)

| seed | update | discovery D | primary nominee (largest P_b) | primary control | secondary nominee (largest P_perp) | secondary control |
|---|---|---|---|---|---|---|
| 0 | 400 | 0.023 | C | W1_7 | C | W2_3 |
| 0 | 800 | 0.384 | C | W2_3 | C | W1_7 |
| 0 | 1000 | 0.804 | C | W1_7 | C | W1_7 |
| 1 | 500 | 0.045 | C | W2_3 | C | W2_3 |
| 1 | 800 | 0.404 | C | W1_7 | C | W2_3 |
| 1 | 900 | 0.663 | C | W1_7 | C | W2_3 |
| 2 | 500 | 0.032 | C | W2_3 | C | W2_3 |
| 2 | 900 | 0.420 | A_15 | A_14 | A_15 | A_6 |
| 2 | 1000 | 0.684 | A_15 | A_14 | A_15 | A_6 |

- **No fourth arm ran.** The two rules name the same nominee in all 9 cases.
- **A_15 is the blank-token leaf on the query side.** It is the nominee at seed 2, updates 900 and 1,000. Its block feeds a constant input into the query's level-1 node, so it acts mainly as a gain on the right half. Its control is the query leaf A_14, the other member of the leaf class.
- **Most candidate products are positive, but not all.** The non-positive ones are:
  - seed 0 at 400: W1_7 (P = −5.4e-5), which is that checkpoint's control;
  - seed 1 at 500: W1_7 (−1.8e-3) and W2_3 (−8.7e-4);
  - seed 1 at 800 and 900: W1_7 (−3.8e-3 and −7.7e-3).

  All candidates are positive at the other four checkpoints. The coupling is spread across most of the network: at most 2 of 31 blocks are non-positive at any checkpoint.
- **The radial part of the nominee's product is small.** For C, the logit-scale share P_rad/P is 0.08-0.17.

## Step 3: held-out response to block-restricted discovery pulses (`pulse_s*.json`)

**Finite-difference check.** The central difference J_b(α) agrees with ⟨∇_b D_held, ∇_b C_disc⟩ to a relative error of 1.7e-11 to 7.9e-11, the maximum over candidates at any α, so every α in {1e-3, 1e-2, 1e-1} is "stable". This check can't detect a bad step size. The network is multilinear, so D is exactly linear along any single block's direction, and the central difference is exact up to rounding at any α. It confirms the implementation only. The summaries below use the smallest α, 1e-3.

| seed | update | sign agreement, J_b vs P_b (31 blocks) | Spearman, 11 candidates | Spearman, 31 blocks | nominee has the largest held-out equal-norm response | \|control\| < \|nominee\| (equal norm) | nominee / control equal-norm response |
|---|---|---|---|---|---|---|---|
| 0 | 400 | 30/31 | 1.000 | 0.999 | yes (C) | yes | 0.0268 / −0.0006 |
| 0 | 800 | 31/31 | 0.991 | 0.999 | yes (C) | yes | 0.342 / 0.0026 |
| 0 | 1000 | 31/31 | 0.991 | 0.999 | yes (C) | yes | 0.620 / 0.0147 |
| 1 | 500 | 31/31 | 1.000 | 0.994 | yes (C) | yes | 0.0497 / −0.0010 |
| 1 | 800 | 31/31 | 1.000 | 1.000 | yes (C) | yes | 0.352 / −0.0020 |
| 1 | 900 | 31/31 | 1.000 | 1.000 | yes (C) | yes | 0.532 / −0.0034 |
| 2 | 500 | 31/31 | 0.991 | 0.998 | yes (C) | yes | 0.0354 / 0.0003 |
| 2 | 900 | 31/31 | 1.000 | 0.998 | yes (A_15) | yes | 0.353 / 0.0317 |
| 2 | 1000 | 31/31 | 1.000 | 1.000 | yes (A_15) | yes | 0.557 / 0.0564 |

- **Totals:** sign agreement in 278 of 279 block-checkpoint pairs; nominee largest in 9/9; control smaller in 9/9.
- **The one disagreement** is seed 0 W2_3 at update 400, a small product either way: its discovery P is +2.4e-4 and its held-out J is −5.4e-4, against 0.041 for the nominee.
- **Units.** Responses are in units of D on this model's logit scale (Bayes D = 2.5152); there's no factor of 4. Equal-norm responses are the change in D per unit parameter-update norm along the unit ∇_b C_disc.

## Step 4: paired training branches (`branch_s*.json`)

Each (seed, checkpoint) runs ordinary, nominated-pulse and control-pulse arms on 3 shared continuation streams to update 4,000. The pulse norm is ε, chosen so the nominated pulse raises discovery C by 0.25 to first order; the control gets the same ε. Adam state and the LR schedule are carried over. Each cell gives the median over the 3 streams and [min, max].

- **Jump** is ΔD(0) = D_arm − D_ordinary right after the pulse, on the same stream.
- **Ratio(τ)** is ΔD(τ)/ΔD(0). A ratio that decays toward 0 or goes negative means a one-step jump. A ratio above 1 that stays there would mean a sustained increase in growth.

| seed | update | ε | nominee | jump ΔD(0) | ratio +50 | ratio +200 | ratio +500 | ratio +1000 | ΔD(+1000) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 400 | 0.160 | C | +0.0043 | 0.47 [0.45, 0.48] | 2.40 [2.39, 2.47] | 5.64 [5.51, 6.10] | −2.32 [−2.44, −1.65] | −0.0100 [−0.0105, −0.0071] |
| 0 | 800 | 0.118 | C | +0.0403 | 0.061 [0.041, 0.069] | 0.163 [0.130, 0.175] | −0.303 [−0.314, −0.257] | −0.706 [−0.723, −0.671] | −0.0284 [−0.0291, −0.0270] |
| 0 | 1000 | 0.086 | C | +0.0533 | 0.003 [−0.000, 0.013] | −0.057 [−0.065, −0.053] | −0.217 [−0.231, −0.207] | −0.295 [−0.296, −0.275] | −0.0157 [−0.0157, −0.0146] |
| 1 | 500 | 0.143 | C | +0.0071 | 0.51 [0.48, 0.51] | 1.61 [1.58, 1.68] | 2.78 [2.65, 3.09] | −2.97 [−3.36, −2.96] | −0.0210 [−0.0238, −0.0210] |
| 1 | 800 | 0.105 | C | +0.0368 | 0.132 [0.128, 0.140] | 0.135 [0.132, 0.150] | −0.459 [−0.471, −0.403] | −0.609 [−0.643, −0.606] | −0.0225 [−0.0237, −0.0223] |
| 1 | 900 | 0.091 | C | +0.0481 | 0.047 [0.037, 0.069] | −0.074 [−0.085, −0.073] | −0.340 [−0.340, −0.272] | −0.388 [−0.422, −0.387] | −0.0187 [−0.0203, −0.0186] |
| 2 | 500 | 0.139 | C | +0.0049 | 0.38 [0.38, 0.40] | 1.29 [1.26, 1.36] | 6.78 [6.19, 7.37] | −0.59 [−0.61, −0.29] | −0.0029 [−0.0030, −0.0014] |
| 2 | 900 | 0.101 | A_15 | +0.0356 | 0.187 [0.183, 0.204] | 0.268 [0.265, 0.290] | 0.350 [0.345, 0.370] | 0.414 [0.405, 0.454] | +0.0147 [+0.0144, +0.0161] |
| 2 | 1000 | 0.082 | A_15 | +0.0458 | 0.122 [0.106, 0.127] | 0.105 [0.103, 0.112] | 0.202 [0.198, 0.223] | 0.195 [0.181, 0.210] | +0.0089 [+0.0083, +0.0096] |

- **The jumps are small on this scale.** The nominee raises D by 0.004-0.053, at most about 4% of D*. The nominee's held-out C rises by 0.247-0.252 at the branch, close to the first-order 0.25 on discovery.
- **Copy-plateau checkpoints (400 or 500).** In all 3 seeds the nominated root pulse's advantage grows for a few hundred updates, to ΔD ≈ +0.03 at about τ = 400-500 (ratio 2.8-6.8 at +500). It then reverses to a deficit by +1000, about −0.003 to −0.021.
- **Rise checkpoints (800-1000).** At the six rise checkpoints the root pulse's jump has mostly decayed by +50 (ratio 0.003-0.13). It turns negative by +200 to +500, with the deficit largest, about −0.02 to −0.03, around +800 to +1000.
- **The blank-leaf A_15 pulse is the only sustained positive effect** (seed 2, updates 900 and 1,000): ΔD stays +0.006 to +0.016 for about 1,000-1,500 updates (ratio 0.20-0.41 at +1000), then returns to 0 (`fig6_seq_step4`).
- **Control pulses are equal in norm but barely move D at the branch.** Their jumps range from −3e-4 to +4.6e-3, while held-out C changes by +0.11 to +0.33 (ΔC(0) in the table). At the plateau checkpoints (fusion controls W1_7 and W2_3) they cause a later dip of −0.02 to −0.035 around +500 to +800, which recovers by about +2,000. Because the control jumps are near 0, their ratios are meaningless (|ratio| up to 631).

| control arm (block) | jump ΔD(0) | ΔC(0) | ΔD(+500) | ΔD(+1000) |
|---|---|---|---|---|
| s0 400 (W1_7) | −9.6e-5 | 0.176 | −0.0181 | −0.0243 |
| s0 800 (W2_3) | +3.1e-4 | 0.260 | −0.0005 | +0.0018 |
| s0 1000 (W1_7) | +1.3e-3 | 0.330 | +0.0004 | +0.0049 |
| s1 500 (W2_3) | −1.4e-4 | 0.176 | −0.0189 | −0.0091 |
| s1 800 (W1_7) | −2.1e-4 | 0.276 | −0.0035 | +0.0019 |
| s1 900 (W1_7) | −3.1e-4 | 0.300 | −0.0018 | +0.0037 |
| s2 500 (W2_3) | +4.0e-5 | 0.162 | −0.0253 | −0.0195 |
| s2 900 (A_14) | +3.2e-3 | 0.108 | −0.0014 | −0.0002 |
| s2 1000 (A_14) | +4.6e-3 | 0.116 | −0.0011 | +0.0005 |

Medians over the 3 streams; the ranges are in `summary.json` (`step4_table`).

### Crossing of D* (preregistered threshold 1.2576)

- **Ordinary arm.** It crosses at 1,164-1,193 (seed 0), 1,120-1,142 (seed 1) and 1,191-1,236 (seed 2), interpolated, over streams and checkpoints. On the 50-update grid that's 1,200, 1,150 and 1,250, with seed 2 at 1,200 on one stream.
- **Grid shift t*_ordinary − t*_arm.** It is 0 in 27/27 nominated pairs. For control pairs it is 0 in 26/27; the other, seed 0 at 400, crossed 50 updates later.
- **Censoring.** 0 of 54 pulsed runs and 0 of 27 ordinary runs are censored; all crossed before the update-4,000 horizon.
- **Interpolated shift**, median [min, max] over 3 streams, in updates (positive means the pulsed arm crossed earlier):

| seed, update | nominated | control |
|---|---|---|
| 0, 400 | +0.05 [−2.51, +1.20] | −14.3 [−15.2, −8.9] |
| 0, 800 | −3.50 [−6.57, −1.60] | −0.43 [−0.66, −0.27] |
| 0, 1000 | −1.01 [−2.29, −0.56] | −0.64 [−1.09, −0.48] |
| 1, 500 | −3.88 [−5.55, −2.41] | −6.19 [−8.24, −3.53] |
| 1, 800 | −3.08 [−3.76, −2.61] | −1.72 [−1.96, −1.54] |
| 1, 900 | −2.57 [−2.79, −2.32] | −1.15 [−1.23, −1.02] |
| 2, 500 | +1.48 [+1.18, +2.27] | −8.94 [−10.2, −6.12] |
| 2, 900 | +3.01 [+2.13, +3.63] | −0.30 [−0.42, −0.25] |
| 2, 1000 | +1.98 [+1.79, +2.04] | −0.12 [−0.23, −0.04] |

The nominated pulse's shift falls between −3.9 and +3.0 updates. A shift that small is under one 50-update grid step and amounts to about 0.3% of the time to threshold.

## Checks and what went wrong

- **Correctness checks.** `checks.py` passed before each stage: bank structure and exact counts, the projection identity (1e-17), the Bayes reference, finite difference against product (1e-10), block locality and partition, the Euler identity (2e-16), the nomination rule, bitwise branch resume, and the CPU default reproducing `regen_s0` for its first 100 updates. For the latter, commit 58163d0 added a cross-machine tolerance for runs on other CPUs.
- **Seed 0 gate added afterwards.** The seed-0 regeneration process started before `train.gate` existed, so its gate was computed afterwards from the saved `compare` and written into `regen_s0.json` before the commit.
- **Seed 0 branches ran on the older code.** The seed-0 branch process ran on the code from before device support (commit 8202215). That code is identical on CPU: a new-code branch from `ckpt_400` reproduces the regenerated C and D exactly.
- **Results the plan didn't anticipate.**
  - The model overshoots the Bayes D on these families (3.2-3.3 against 2.52).
  - The secondary (P_perp) rule never differed from the primary, so no fourth arm ran.
  - A_15, the blank leaf, was nominated in one seed. That's a block whose input never varies.
- **Not done.** No step-4 run under SGD or gradient flow, which would test the brief's mechanism without Adam's normalization. No second pulse size. No probe bank at another source distance.
