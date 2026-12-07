# Function-identical clones of the retrieval TreeTN: identical logits, different times to induction

**For the theory agent; the brief is [`BRIEF.md`](BRIEF.md), the preregistration [`PREREG.md`](PREREG.md), development [`DEV.md`](DEV.md).**

The answer is yes for the first half of the question and no for the second. Two retrieval TreeTNs with identical logits on every prompt do have different, reproducible times to induction: rescaling the bond between the left eight-leaf subtree and the root (A -> gamma A, root -> root / gamma) moves the D* crossing under plain SGD by hundreds of updates, with gamma = 1/2 first and gamma = 2 last on every held-out seed at both widths. But nothing computed from the checkpoint predicted it. The nine-coordinate reduced model levels off at a third of D* and forecasts no crossing at all, at width 32 and at width 64; the exact initial slope, which the chain rule fixes, points the wrong way (gamma = 2 starts fastest and arrives last). Of the three separately scored claims, the initial slope holds as the exact check it is, the finite-time forecast fails, and the width transfer fails with it.

WIDTH64_SUMMARY

## Scorecard

| claim (PREREG section 7) | width 32, seeds 8-15 | width 64, seeds 0-7 |
|---|---|---|
| 1. initial slope dD/dt(0), dC/dt(0) = gamma^-2 S_A + gamma^2 S_B + S_rest (exact check) | **holds** at 8/8 forks, worst error 2.6e-10 of the terms' summed magnitudes | W64_CLAIM1 |
| 2./3. finite-time forecast of Delta = T_1/2 - T_2 (quantitative timing claim) | **fails**: the reduced model predicts a crossing on 0 of 8 seeds | W64_CLAIM3 |
| ordering claim (sign of the predicted Delta) | **not earned**: no predicted Delta | W64_ORDER |
| curve ordering (sign of D_1/2 - D_2 at t = 54, secondary) | **fails**: right on 1/8 (linearized 4/8), a constant sign gets 8/8 | W64_CURVE |
| slope baseline's own timing claim (secondary) | **fails**: 5/8 predicted, wrong sign on all 5, median error 501 updates against 252 for "Delta = 0" | W64_SLOPE |

The sentence the brief tests, "from one early checkpoint, a nine-coordinate model predicted how a function-preserving change of weights shifted induction onset, and the same rule transferred from 471K to 3.71M parameters", is not supported in any part except the exact initial-slope identity, which was a check and not a prediction of onset.

## What was run

Everything below followed `PREREG.md` (final at `ad67798`, reviewed by an independent subagent before any held-out trunk was trained; one amendment, a chunked Jacobian with identical numbers, after a GPU out-of-memory error).

- **Model and bond.** Untied 16-leaf `TreeTN` on the retrieval task, r = 32 (471,552 parameters) and r = 64 (3,712,000). A = `model.W[2][0]`, B = `model.C`. Clones gamma = 1/2, 1, 2 and an orthogonal rotation on the same bond.
- **Trunks.** The first round's Adam configuration (peak LR 3e-4 at r = 32, 1e-4 at r = 64) to the online fork rule: the first 100-update checkpoint with selection-bank D in [0.25 D*, D*). Every held-out trunk triggered: update 800 at width 32 (D = 0.26-0.34 D*), update 700 at width 64 (D = 0.33-0.47 D*).
- **Forecasts, committed before any arm.** From the fork checkpoint alone, in float64: exact initial rates (on the 8,192-draw prediction bank and on a 262,144-draw rate bank), the reduced model of BRIEF.md section 3 (U built once from grad L, grad C, grad D per group, k = 9, LSODA to t = 250), its linearized-logit variant, and the initial-slope extrapolation. Width 32 at `4076d9b`, width 64 at `W64_FC`.
- **Arms.** Plain SGD at eta = 0.05 (no momentum or weight decay) from the fork, four arms (ordinary, gamma = 1/2, gamma = 2, rotation) on identical minibatches, 5,000 updates. Onset T_gamma = first crossing of D* by a centered 21-log moving average of scoring-bank D (+- 200 updates). Width 32 at `ea60c86`, width 64 at `W64_RES`.
- **Why these settings** (development, seeds 0-7 at width 32, `DEV.md`): LR 0.2 destabilized gamma = 2 and 0.1 did not, so the pre-stated rule took half; the moving average cut the stream-to-stream spread of the ordinary crossing from 53 to 26 updates; delta_min = 50 updates is twice that spread.

## The clones separate, reproducibly, in the direction the initial slope gets wrong

Width 32 (updates after the fork; T_gamma observed, Delta = T_1/2 - T_2; slope = the initial-slope extrapolation's Delta; the reduced and linearized models gave no crossing on any seed):

| seed | T_1/2 | T_1 | T_2 | Delta observed | slope Delta | dD/dt(0), gamma = 1/2, 1, 2 (rate bank) | S_A, S_B, S_rest |
|---|---|---|---|---|---|---|---|
| 8 | 1127 | 1274 | 1534 | -406 | +231 | 0.038, 0.046, 0.076 | -0.0001, 0.0099, 0.036 |
| 9 | 970 | 986 | 1072 | -102 | +86 | 0.070, 0.076, 0.104 | 0.0002, 0.0092, 0.067 |
| 10 | 1084 | 1184 | 1379 | -295 | +59 | 0.103, 0.111, 0.156 | 0.0012, 0.0155, 0.094 |
| 11 | 1137 | 1240 | 1463 | -326 | none (rate <= 0 or past horizon) | -0.004, 0.001, 0.026 | 0.0007, 0.0086, -0.009 |
| 12 | 971 | 1018 | 1126 | -156 | +63 | 0.067, 0.070, 0.090 | 0.0008, 0.0068, 0.062 |
| 13 | 855 | 897 | 1039 | -184 | none | -0.019, -0.015, -0.005 | -0.0005, 0.0031, -0.017 |
| 14 | 1063 | 1127 | 1281 | -218 | none | -0.058, -0.049, -0.023 | -0.0009, 0.0085, -0.057 |
| 15 | 839 | 938 | 1125 | -286 | +78 | 0.081, 0.087, 0.125 | 0.0014, 0.0131, 0.072 |

Every held-out seed has gamma = 1/2 first and gamma = 2 last, Delta from -102 to -406 updates (median -252), 10-32% of the ordinary time from the fork, against a development stream-to-stream SD of 26 updates for Delta. No run was censored or unstable, and the rotation control crossed within 0.0002 updates of the ordinary arm on every seed, as Euclidean invariance requires. The slowdown of gamma = 2 (T_2 - T_1, median +171) is about twice the speed-up of gamma = 1/2 (T_1/2 - T_1, median -81).

W64_TABLE

The root term S_B is positive on every held-out seed at both widths and is the larger bond term, so multiplying the root's step by four (gamma = 2) gives the largest initial rate on every seed where the rates are positive. That advantage is not what SGD does even at the start (preregistered secondary readout, width 32): after 20 updates (t = 1) gamma = 2 is *behind* the ordinary arm on all 8 seeds, by 0.005-0.024 D*, where the initial rate puts it ahead by 0.008-0.036 D*; between t = 5 and t = 20 it leads by at most 0.014 D*, a twentieth to a fortieth of the initial-rate extrapolation; by t = 30 (600 updates) it trails on 7 of 8 seeds, and at the crossing it is 86-260 updates late. The gamma = 1/2 clone stays within 0.021 D* of the ordinary arm over the same window. The exact identity is right about dD/dt at t = 0 and says nothing useful about even the first 20 updates; its population value (the rate bank) is negative for gamma = 1 on 2 width-32 seeds (and 0.001 on a third) whose D nevertheless rises from the first logged update.

**Matched held-out cross-entropy (figure 2; exploratory beyond the preregistered plot).** Plotted against held-out cross-entropy, the three clones' D curves lie on top of each other, and the cross-entropy at each clone's own crossing differs by 0.003-0.018 nats across the three clones (width 32), against a fall of about 0.23 nats from the fork to D*. So gamma = 1/2 does not acquire selective copying earlier at a given loss; it descends the same loss-versus-D path faster, and gamma = 2 slower. W64_MATCHED

## Why the forecast misses

The reduced model's flow descends the prediction-bank loss inside the nine-dimensional slice theta_0 + U z and reaches the slice's minimum within a few gradient-flow units. All three clones reach the same minimum, because a positive diagonal preconditioner (M_gamma) changes the path to a minimum and not the minimum itself, and at that minimum D is 0.29-0.37 D* (width 32) and WIDTH64_DMAX (width 64). The linearized variant does the same, within 0.01 D*. Bank size and solver tolerance don't change this (DEV.md: 2,048-16,384 draws, rtol 1e-5 to 1e-7).

**Subspace diagnostic (figure 3, measured after scoring, never used by a forecast).** Along the actual SGD runs, the share of the full-batch velocity M_gamma grad L that lies in span(U) drops from 1 at the fork to a median of 4-15% from update 200 on, and the share of the accumulated displacement inside span(U) is 3-29%. Yet the in-subspace part of the velocity carries a median of 92-100% of dD/dt throughout. The frozen directions are the right ones for reading D, but what keeps D growing is motion outside them: the 85-96% of the update that the reduced model discards keeps renewing the loss gradient inside the subspace, which the frozen model has already exhausted. W64_SUBSPACE

## Figures

**Figure 1** ([PDF](figures/fig1_clones.pdf)) ![](figures/fig1_clones.png)
*Width 32 (left, seed 8) and width 64 (right, seed 0), the preregistered figure seeds. Top: selective copying D/D* against SGD updates after the fork for the three clones (gamma = 1/2 orange, 1 black, 2 blue): thin lines the logged scoring-bank D, thick lines the preregistered moving average, dots its D* crossings (values in the corner); dashed lines the reduced model's forecast D(t) (discovery bank, t / eta), which levels off and never crosses; the diamond marks the shared starting function. Bottom: predicted against observed paired delay T_1/2 - T_2 for every held-out seed; the nine-coordinate model (filled circles) and seeds where a predictor gave no crossing sit on the dashed "no crossing forecast" line; open squares the strongest timing baseline (the preregistered zero delay at width 32, the width-32 median delay at width 64); triangles the initial-slope extrapolation; grey quadrants have the wrong sign; dotted line the identity. All 16 seeds triggered and none was censored.*

**Figure 2** ([PDF](figures/fig2_matched.pdf)) ![](figures/fig2_matched.png)
*D/D* against held-out cross-entropy along the actual runs, every held-out seed (thin) and the figure seed (bold); the x axis runs from the fork's loss towards lower loss.*

**Figure 3** ([PDF](figures/fig3_subspace.pdf)) ![](figures/fig3_subspace.png)
*Medians over held-out seeds, per clone, of the share of the arm's full-batch velocity inside the checkpoint's nine-direction subspace (solid), of the displacement since the fork (dashed), and of dD/dt carried by the in-subspace velocity (dotted). Diagnostic only.*

## Preregistered tests and exploratory observations

Preregistered and scored as written (`score.py`, `held/results/score_r{32,64}.json`): the three claims, the slope baseline's claim, the ordering and curve-ordering counts, every predictor's errors, the rotation tolerance, the counting of untriggered, void and censored seeds. Exploratory: the cross-entropy at each clone's crossing (added to `score.py` after the width-32 arms, before any width-64 arm), the reading of figure 2, the asymmetry of the gamma = 2 slowdown against the gamma = 1/2 speed-up, and the mechanism read off the subspace diagnostic. The development finding that the reduced model never crosses was known before the held-out runs and was stated in PREREG.md section 7 as the expected outcome; the held-out seeds confirm it rather than discover it.

## Paired uncertainty and errors against every baseline

At width 32 the reduced and linearized models predict no Delta on any seed, so their errors are unbounded and the paired error differences against them are undefined. Against the shared onset (Delta = 0, median error 252 updates), the slope extrapolation's error is larger by a mean of 103 updates (90% t-interval 34 to 173, n = 5 seeds where it predicts). W64_ERRORS

## What was checked and what wasn't

Checked: stage 0 on development checkpoints (bit-identical clone logits and SGD for powers of two; rotation to float32 rounding; slope identity to 1e-10); the same clone checks at every held-out fork on CUDA (`held/results/slopes_r{32,64}.json`); CPU and CUDA forecasts agree to 1e-11; the CUDA arms reproduce a CPU development crossing to 0.01 updates; the chunked Jacobian equals the unchunked one exactly; bank-size and solver convergence of the reduced model on development seeds. Not done: one bond, one task, one LR and one minibatch stream per held-out seed (development showed the stream-to-stream spread of Delta to be about 26 updates); no tree depth other than 16 leaves; no forecast model other than the brief's (a model that keeps updating its subspace would use future gradients, which the brief rules out for this test).

## Handoff

| commit | what |
|---|---|
| `dac11f3` | stage 0 checks and code |
| `5783c53`, `2ec54d7`, `ad67798` | development results, PREREG.md drafted, reviewed, final (before any held-out trunk) |
| `4076d9b` | width-32 forecasts, before any width-32 arm |
| `ea60c86` | width-32 arms and scores |
| W64_FC | width-64 forecasts, before any width-64 arm |
| W64_RES | width-64 arms and scores, figures, this README |

Workers: `dev32/` (32-vCPU CPU, development arms), `devfc32/` (A40, development forecasts and timing), `held/` (A40, held-out trunks, forecasts, arms). Spend: SPEND.

**Reproduce** (repository root, project environment; held-out steps on a CUDA GPU; full commands in `held/EXPERIMENT.md`):

```bash
python -m studies.induction_clones.checks --ckpts 0:800 2:900 5:800                       # stage 0
python -m studies.induction_clones.driver heldout trunks --r 32 --seeds 8 9 10 11 12 13 14 15 --out studies/induction_clones/held/results
python -m studies.induction_clones.driver heldout forecasts --r 32 --seeds 8 9 10 11 12 13 14 15 --out studies/induction_clones/held/results
python -m studies.induction_clones.driver heldout arms --r 32 --seeds 8 9 10 11 12 13 14 15 --out studies/induction_clones/held/results --forecast_commit 4076d9b
python -m studies.induction_clones.score --r 32 --res studies/induction_clones/held/results
python -m studies.induction_clones.plot
```

## The sentence the evidence earns

Tested: *"From one early checkpoint, a nine-coordinate model predicted how a function-preserving change of weights shifted induction onset, and the same rule transferred from 471K to 3.71M parameters."*

Earned: EARNED_SENTENCE
