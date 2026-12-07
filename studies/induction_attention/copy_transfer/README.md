# Does learning to copy accelerate later induction in the two-layer attention model?

Yes, and by a lot, but the per-seed forecast of how much missed. Removing only the copy term from the final head's V/O
update for 20 time units while copying is being learned (t of about 3 to 23) delays the onset of selective copying
(D = 0.05, about 1,000 time units later) by a median of 527 time units on 20 fresh seeds (range 276-947, all 20
positive, none censored). An equal-norm sham in the same weights, orthogonal to the copy and induction gradients, moves
onset by at most 33. The intervention leaves the matching head's gain 28-56% below the ordinary run's, and that deficit
persists until onset, which is the TTN's shared-gain mechanism. The preregistered TTN-derived forecast, built from each
seed's checkpoint and three constants calibrated on development seeds, beat the zero-delay and fixed-geometry overlap
baselines (median error 227 against 527 and 548) but **not** the constant baseline that predicts the development
seeds' median effect for every seed (median error 96), and it put 13 of 20 seeds within 40% of their forecast where 14
were required. So the population-level effect was predicted; the seed-to-seed variation was not. The failure sits in
one link: predicting each seed's gain deficit from the checkpoint (r = 0.27 on fresh seeds). Given the deficit measured
at the window's end, the reduced rule R = (1 - delta)^(-p) with the development exponent puts all 20 fresh seeds within
0.15 of their observed ratio, but that is a post hoc observation.

Part 3 (exploratory): layer 1's state at the later value position records which keys have appeared, not their order.
Swapping the two keys moves D by at most 2.7% of D up to onset, while a third key at the same site removes 36-45%.

Code: `../copy_transfer.py` (task, copy term, arms, checks), `../copy_forecast.py` (reduced dynamics, calibration,
forecasts, scoring), `../copy_transfer_analysis.py` (onsets, paired delays), `../copy_keyswap.py` (part 3), `plot.py`.
Commits: development definition `5ab7b48` (before any arm), development results `83d2844`/`b35f74d`, part 3 `129a075`,
forecast rule `2538437` (before any fresh seed trained), per-seed forecasts `d133c3b` (before any fresh arm), fresh
results `d4f4ffe`, scoring `07774e2`.

## Setup

Pilot 2's model and task: attn2 (two attention-only layers, one head each, d = 64, d_h = 32, 20,480 parameters,
float64), init scale 1, the exchangeable two-source task, plain SGD at lr 0.1 on batches of 128, t = lr x steps. C and D
are the projections of the margin on X = v_m + v_o and Z = v_m - v_o, read on balanced banks (every layout with both
query choices and all four value assignments). On such a bank the half-MSE is exactly
L = (C - 1/2)^2 + (D - 1/2)^2 + R (checked to 6e-17, gradient to 8e-16, `checks.json`), so the copy term contributes
u_{C,b} = 2 (1/2 - C) grad_b C to the gradient-flow update of parameter group b.

Three arms fork from the same checkpoint with the data stream restored, so they see identical minibatches:

- **ordinary**: plain SGD (it replays the trunk exactly);
- **sub**: during [t0, t0 + 20), final V/O's update is theta_b <- theta_b - lr (g_batch,b + u_{C,b}), with u_{C,b}
  computed at every step on a fixed balanced intervention bank (4141 for development, 5151 for fresh seeds), because
  the decomposition is exact only on a balanced bank; so the arm removes the copy term in expectation over minibatches;
- **sham**: the same, with u_{C,b} replaced by a fixed random direction in final V/O, re-orthogonalized at every step
  against grad_b C and grad_b D and rescaled to |u_{C,b}|.

The implemented updates were verified against a direct calculation: the sub arm's update equals the ordinary one minus
lr u to 9e-17, with u computed independently as the autograd gradient of -(C - 1/2)^2; the sham has the same norm to
1e-15 and cosines below 1e-15 with both gradients; nothing outside final V/O moves; grad C matches a central finite
difference to 1e-8 (`checks.json`, rerun on both workers). Onset is the first log with D >= 0.05, interpolated in
log D.

## Stage 2a: development (seeds 0-9), exploratory

All of this is in `DEV_NOTES.md` with per-seed tables. The steps, in order:

1. **When copying is learned.** C rises from 0 to 0.25 at t = 3-4 and to within 0.03 of 0.5 by t0 + 20, while D stays
   below 2e-4, three orders of magnitude before onset. The online rule (C >= 0.25 on the intervention bank, rising at the
   two previous logs, D below 0.05) fires at t0 = 3 or 4 in every seed.
2. **The nominated group: final V/O.** In the TTN the shared value encoder u sits between the value token and both
   readouts. In the two-layer model the final head is the matching head: its Q/K play the private induction factors,
   with gain g = sigma_1(dD/dM)/sqrt(d_h), and its V/O carry the attended value to the output in both unconditional and
   selective copying. At the branch point final V/O carries a third of the copy learning (copy rate 0.045 of 0.18 in
   total), and per unit of copying it raises g more than any other copy-carrying group (median 4.3 against 3.4 for
   embeddings + readout and 2.0 for layer 1). Its immediate response <grad_b D, u_{C,b}> has no consistent sign
   (-2.5e-5 to 2.4e-5), so an account built on the immediate response predicts nothing.
3. **The development arms.** Sub delays 270-1041, median 429, 10/10 positive; sham median |delay| 6.9, largest 43; the
   gain deficit at the window's end 0.30-0.53, flat from t0 + 20 to t of about 300; C at the window's end the same in
   all arms to 0.005, because the other groups take over the copying and final V/O never receives the copy feature
   afterwards.

![Development arms](figures/fig1_dev_arms.png)

*Development seeds 0-9. (a) D on the selection bank for the three arms. (b) The matching head's gain relative to the
ordinary arm, shown until 0.7 of the ordinary onset (logs at t0, t0 + 20 and every 50 time units). (c) Paired onset
delays.*

## Stage 2b: the preregistered fresh-seed test (seeds 200-219)

**The forecast** (`fresh/PREDICTION.md`). The TTN mechanism transcribed into four steps, each a stated assumption:

1. The copy flow through final V/O raises log g at the checkpoint rate T_b, and it decays as e_C does, so removing it
   removes P = T_b e_C / (total copy rate) from log g to first order; the deficit is delta = 1 - exp(-c P).
2. The relative deficit persists until onset (in the TTN nothing restores the shared gain once e_C = 0).
3. The log-growth rate of D scales as g^p, so the remaining time to onset is multiplied by R = (1 - delta)^(-p).
4. The ordinary arm's onset is T_ord = t0 + K/g0.

From each checkpoint: t0, T_b, e_C, the total copy rate, g0. Calibrated on development seeds: c = 2.50, p = 0.665 (the
TTN's p = 1 overpredicts every development delay), K = 0.518. Leave-one-out on development gave a median delay error
of 74 (14%). The tolerances and the scoring rule were reviewed and tightened before any fresh seed trained: every
item had to reach 14/20 and beat the constant baseline too.

**Outcome.** 20/20 trunks triggered, 60/60 arms finished, none censored or missing (`fresh_result.json`).

| criterion (preregistered) | model | baselines | verdict |
|---|---|---|---|
| paired delay within 40% of forecast, >= 14/20 | 13/20 | constant 14/20 | missed by one seed |
| median abs. error of paired delay | 227 | zero 527, overlap 548, constant 96 | beats zero and overlap (95% intervals of the difference [-445, -244], [-478, -250]); not the constant (+130, [-44, +186]) |
| R within 0.15, >= 14/20 and more than the constant | 11/20 | constant 17/20 | not supported |
| gain deficit within 0.10, >= 14/20 and more than the constant | 16/20 | constant 17/20 | not supported |
| absolute onset T_ord, median abs. error | 138 | constant 143, slope: no finite forecast on 16/20 | no reliable difference from the constant; beats slope |
| absolute onset T_sub, median abs. error | 309 | constant 252 | no reliable difference |
| sham delay (forecast 0) | median abs. 6.0, largest 33.0 | | 0/20 exceed the smallest forecast sub delay (230) |

Observed: sub delays 276-947 (median 527); R 1.29-1.80 (median 1.44, against the development median 1.45); gain deficit
0.28-0.56 (median 0.43, development median 0.43); sham gain within -3.7% to +1.7% of the ordinary arm's. The effect itself replicated almost
exactly at the population level, which is why the constant baseline is so good. The forecasts underpredicted on
average (median forecast 406 against observed 527) and their per-seed spread was uncorrelated with the observed one
(r = 0.26 for the delay, -0.01 for R, 0.27 for the deficit). The absolute onset forecast K/g0 correlates with the
observed onset (r = 0.65) but is no more accurate than the constant.

![Fresh seeds](figures/fig2_fresh.png)

*Fresh seeds 200-219. (a-c) Preregistered forecasts against observations, dotted: the constant baseline. (d) Post hoc:
observed R against the reduced rule applied to the deficit measured at t0 + 20.*

**Post hoc, not preregistered** (`fresh_posthoc.json`). The chain breaks at its first link. Applying step 3 with the
development p to the gain deficit measured in each fresh sub arm at t0 + 20 gives R within 0.15 for 20/20 seeds (median
error 0.049, against 0.081 for the constant and 0.29 for the TTN's p = 1), and with the observed T_ord a median delay
error of 62 (constant 94). So, in this model, the deficit in the matching head's gain right after the window determines
the lasting delay through a TTN-shaped law with a weaker exponent; what the checkpoint quantities could not do is
predict that deficit seed by seed (r = 0.27). On development seeds the same predictor gave r = 0.89, which was
in-sample on ten seeds and did not generalize.

## Part 3 (exploratory): what layer 1 computes at the later value position
Swapping the two source keys changes layer 1's state at the later value position almost nowhere that D can see. At
onset, patching the swapped state into the clean run moves D by 1.5% of D (median over ten seeds, range 1.0-2.7%), while
replacing the predecessor key with a third key at the same site removes 38.5% (36-45%). Before onset the swap effect is
smaller still (0.0-0.2% of D at D = 0.0005 and 0.002). So the layer-1 state that selective copying reads at the later
value position records which keys have appeared before it, not which of them came immediately before. This matches
pilot 2's finding that type-matched predecessor routing stays at 0.50 through onset, and it is evidence about one site
in one model, with no preregistered prediction.

**Procedure** (`../copy_keyswap.py`, `keyswap.json`). On pilot 2's saved checkpoints of the exchangeable-sampler runs
(attn2, lr 0.1, init 1, development seeds 0-9), at the first checkpoint with D_sel >= 0.0005, 0.002, 0.01 and 0.05, for
every prompt of the selection bank (2121; 1024 layouts x 2 query choices x 4 value assignments): exchange the two source
keys, keeping positions, values and the query token fixed; run the model on that prompt; patch the residual stream after
layer 1 at the later value position j = max(p_m, p_o) + 1 into the clean run at j only. At j the swapped prompt's
visible prefix holds the same two key identities as the clean one, and only their order differs. The reference patch
replaces the key at j - 1 by a third key (pilot 2's patching, moved to the later value position); a self-patch gives
exactly zero, which checks the patching path.

The change in D by cell, as each cell's contribution to the whole-bank change in units of the whole-bank D (so the four
order cells add up to the total; median [range] over seeds):

| D level | swap, query = later source | swap, query = earlier source | third key, query = later | third key, query = earlier | swap, all | third key, all |
|---|---|---|---|---|---|---|
| 0.0005 | -0.000 [-0.004, 0.010] | 0.001 [-0.005, 0.009] | 0.475 [0.270, 0.566] | -0.002 [-0.022, 0.020] | 0.000 [-0.006, 0.019] | 0.481 [0.261, 0.559] |
| 0.002 | 0.001 [-0.001, 0.009] | 0.001 [-0.002, 0.008] | 0.444 [0.371, 0.479] | -0.004 [-0.016, 0.010] | 0.002 [-0.003, 0.017] | 0.435 [0.361, 0.489] |
| 0.01 | 0.004 [0.002, 0.011] | 0.004 [0.002, 0.010] | 0.417 [0.396, 0.456] | -0.009 [-0.023, 0.004] | 0.008 [0.004, 0.021] | 0.409 [0.377, 0.461] |
| 0.05 | 0.008 [0.006, 0.015] | 0.006 [0.005, 0.012] | 0.396 [0.366, 0.450] | -0.011 [-0.033, 0.006] | 0.015 [0.010, 0.027] | 0.385 [0.360, 0.454] |

Within each query choice the two source orders give the same numbers to within 0.016 (`keyswap.json`, cells "a first"
and "b first"): the swap effect does not depend on which source came first. The third-key effect sits entirely in
prompts whose query matches the later source, where the later value is the one to copy; when the query matches the
earlier source, the later value position's state does not matter to D, in line with a computation that marks a value
by the set of keys that precede it. (The earlier value's prefix holds only its own key, so "the query's key precedes
this value" singles out the later value only when the query matches the later key.)

## What was checked, and what was not

- Checked: the decomposition, the implemented updates and grad C (above); the ordinary arms replay the trunks (to 0 on
  the coordinator; the development ordinary arms reproduce pilot 2's logs to their printed precision); every arm's
  per-step diagnostics (`mod.jsonl`: sham cosines below 1e-15, norm ratio 1 to 1e-15).
- One group, one window, one sham, as fixed in advance; no other group or window was tried, and the intervention was not
  tuned. Embeddings + readout, which has the largest absolute gain transfer, was not tested.
- The forecast's constants were fitted on ten seeds; the constant baseline used the same ten. The slope baseline is
  pilot 2's rule applied at t of about 3, where D is at the bank's noise level, and fails as expected.
- The part-3 patching is one site at four values of D, on pilot 2's development checkpoints.
- Spend: two 32-vCPU CPU workers, about $0.19 (development) and $0.43 (fresh) by orch's estimates, $0.62 in all; everything else
  ran on the coordinator.
