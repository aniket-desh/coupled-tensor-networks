# Preregistration: function-identical clones of the retrieval TreeTN, held-out widths 32 and 64

This file fixes, before any held-out trunk is trained, everything the brief ([`BRIEF.md`](BRIEF.md)) asks to lock on the development seeds. Code that implements it: `clones.py` (bond, clones, rotation, exact rates), `reduced.py` and `forecast.py` (reduced model, baselines), `arms.py` (trunks, SGD arms), `analyze.py` (crossing), `score.py` (scoring), with every number in `prereg.py`. Changes after this file is committed go under "Amendments" with a time and a reason, before acting on them. Development evidence for each choice is in [`DEV.md`](DEV.md) (exploratory, seeds 0-7 at width 32 only).

## 1. Model, bond and clones

- Untied 16-leaf `TreeTN` on the retrieval process (V = 8, `seq/train.py` `cfg`), identity init (eps 0.1), float32 training. Width 32 has 471,552 parameters, width 64 has 3,712,000.
- Bond: the one joining the left eight-leaf subtree to the root. A = `model.W[2][0]` (32^3 or 64^3 entries), B = `model.C` (8 x r x r). The designated source pair of the probes (leaves 6-7) is on A's side and the query (leaf 14) on the other.
- Clones: A -> gamma A, B -> B / gamma for gamma in {1/2, 1, 2}. Rotation control: A_{abc} -> sum_a' Q_{aa'} A_{a'bc}, B_{oab} -> sum_a' B_{oa'b} Q_{aa'}, with Q the Haar-random orthogonal matrix from seed 80,001 (QR with signs fixed).

## 2. Held-out trunks and the fork rule

- Seeds: width 32, init and data seeds 8-15; width 64, seeds 0-7 at r = 64. None has been trained in these configurations in this study.
- Trunk training (the first round's configuration): Adam, batch 256, 100-update warmup then cosine to 0.1 x peak over a 60,000-update schedule, peak LR 3e-4 (r = 32) and 1e-4 (r = 64, the width sweep's pilot choice for every r = 64 seed), online data from the generator seeded 7,000,000 + 1000 s, on CUDA (an A40; the generator is the CUDA one, so batches differ from a CPU run, which only matters for bit-reproduction).
- Fork rule (online): at every 100th update from update 100, selection-bank D is evaluated (probe families at m* = 3, bank seed 70,001). The fork checkpoint is the first with 0.25 D* <= D < D*, saved with its Adam state, and the trunk stops there. If a checkpoint first shows D >= D*, or none qualifies by update 4,000, the trunk is **untriggered**: no forecast, no arms, counted in every denominator. The spacing of 100 updates is the development trunks' spacing; on those trunks selection-bank D rose by 0.12-0.17 D* per 100 updates around 0.25 D*, so the window [0.25 D*, D*) can't be skipped at width 32; at width 64 it can, and that would be recorded as untriggered.
- D* = D_Bayes / 2 = 1.2576 (identical on every bank; the Bayes margin doesn't depend on the fillers).

## 3. Continuation rule (identical at both widths)

- From the float32 fork checkpoint, four arms: ordinary (gamma = 1), clones gamma = 1/2 and 2, rotation control. Fresh `torch.optim.SGD` with **constant LR eta = 0.05**, no momentum, no weight decay, batch 256, cross-entropy on online draws. Minibatches from a CPU generator seeded 9,100,000 + 1000 seed + 1 (stream 1), identical across the four arms. On CUDA.
- Horizon: **5,000 updates** after the fork (t = eta k = 250). An arm stops early once 20 consecutive logged D are >= 1.25 D*.
- Why 0.05 (development, `DEV.md`): at LR 0.2 the gamma = 2 arm was unstable on 3 of 8 seeds (held-out cross-entropy up to 0.52 nats above its fork value); at 0.1 every arm on every seed and stream stayed within 0.05 nats (largest excess 0.033, gamma = 2). The pre-stated rule took half the largest fully stable grid LR, a twofold margin for the clones' fourfold block steps and for width 64. At 0.05 the ordinary arm crossed D* on all 8 seeds and 4 streams, 832-1407 updates after the fork (all arms 782-1806).
- Logged: scoring-bank (seed 70,003) C and D every 20 updates (t = 1); held-out cross-entropy on the process's 20,000-example diagnostic set every 100 updates (t = 5); the minibatch loss averaged per 20 updates; and every 200 updates (t = 10) the subspace diagnostic of section 6, which no forecast uses.
- Stability of an arm: every logged held-out cross-entropy finite and at most 0.05 nats above its value at the fork. Unstable arms are reported and scored as measured; they are not rerun.

## 4. Observed onset

T_gamma = the first crossing of D* by the centered moving average of the logged scoring-bank D over 21 consecutive logs (t +- 10, +- 200 updates), linearly interpolated between logs, in updates after the fork. The average is defined only where the whole window exists, so a crossing within 200 updates of the end of a run is **censored**, as is no crossing by the horizon. Development: this window gave a pooled across-stream SD of the ordinary crossing of 25.7 updates (35 with t +- 5, 53 for the raw first crossing); the rotation arm crossed within 0.01 update of the ordinary arm on all 8 seeds.

## 5. Forecasts, computed from the fork checkpoint alone and committed before any arm runs

All in float64 on CUDA (agreement with CPU float64 checked to 1e-11 on development, `devfc32/results/check/`).
- Banks: prediction bank, 8,192 draws (x, y) from the training process (CPU generator seed 70,004); rate bank, 262,144 draws (seed 70,005), used only for the initial rates of the slope baseline; discovery bank, the 2,688 probe families at m* = 3 with bank seed 70,002; scoring bank seed 70,003 (section 4); selection bank seed 70,001 (section 2). No bank serves two roles.
- Exact initial rates: S_b = -<grad_b X, grad_b L> per group b in {A, B, rest} for X = C, D (C and D on the discovery bank), and dX_gamma/dt(0) = gamma^-2 S_A + gamma^2 S_B + S_rest, computed twice: with L on the prediction bank (the reduced flow's own initial velocity) and with L on the rate bank (the baseline). Development showed why both: on 8,192 draws the shared S_rest term carries sampling noise of SD about 0.027 against a mean of about 0.10 (seed 0), enough to flip the sign of dD/dt(0) on 6 of 8 development seeds, while the clone differences (S_A, S_B) are better determined. On the rate bank that SD is about 0.005. The flow keeps 8,192 draws because each flow needs about 1,500-2,000 float64 gradients, which at width 64 already takes about 15 min per seed on the A40; the rate bank needs one gradient.
- Reduced model (BRIEF.md section 3, unchanged): within each group, Gram-Schmidt (applied twice) of grad_b L, grad_b C, grad_b D in that order, dropping a vector whose residual norm is below 1e-6 of its own norm; U is the stack of the survivors (k <= 9), built once and shared by every clone. dz/dt = -(U^T M_gamma U) grad_z L_pred(theta_0 + U z), z(0) = 0, with the actual TreeTN contraction and softmax cross-entropy. Solver: scipy LSODA, rtol 1e-5, atol 1e-8, to t = 250 (on development, rtol 1e-5, 1e-6 and 1e-7 gave the same curves to 4 decimals, and 1e-5 needed about 30% fewer gradients). Readout of C, D on the discovery bank and the prediction-bank loss every 0.5 to t = 50 and every 2.5 after. Forecast crossing: the first readout with D >= D*, linearly interpolated; none by t = 250 is **no crossing**. Updates = t / eta.
- Baselines, from the same checkpoint and banks:
  - *shared onset*: every clone crosses at the same time, SHARED_T = 1,080 updates (the median ordinary crossing over the 32 development runs at eta = 0.05), so every paired delay is 0;
  - *initial-slope extrapolation*: t_gamma = (D* - D_0) / dD_gamma/dt(0) with the rate-bank rates (no prediction if the rate is <= 0); the same with the prediction-bank rates is reported, not scored;
  - *linearized reduced model*: the same flow with logits on both banks replaced by their first-order expansion in z at theta_0 (so D(z) = D_0 + (U^T grad D) . z);
  - *width-32 median delay* (width 64 only): every width-64 seed gets the median observed width-32 held-out delay (T_1/2 - T_2, and T_gamma - T_1), taken from the committed width-32 scores.
- Saved per seed in `forecasts/r<r>_s<seed>.json`: rates, basis, full C, D, loss curves and crossing times for all three gammas, flow and linearized, and the slope extrapolations. Committed and pushed before the arms of that width start; the commit id is reported.

## 6. Endpoints

- **Primary**: the signed separation Delta = T_1/2 - T_2 in updates, per held-out seed.
- Secondary: each clone's absolute crossing T_gamma; the delays T_1/2 - T_1 and T_2 - T_1; the rotation check |T_rot - T_1|; D against held-out cross-entropy (plotted, D interpolated to the cross-entropy logs) to separate earlier selective copying from faster motion along the same loss curve; the time ratio T_gamma / T_1 beside the initial-rate ratio dD_1/dt(0) / dD_gamma/dt(0), and the observed early differences D_gamma - D_1 at t = 1, 2 and 5 beside t (dD_gamma/dt(0) - dD_1/dt(0)) (both descriptive, added by this session, not part of the tested sentence).
- Post hoc, never used by a forecast: the subspace diagnostic along each arm (with v = -M_gamma grad L_pred the arm's current full-batch velocity in original coordinates: the fraction of |v|^2 inside span(U), the fraction of dD/dt it carries, and the fraction of the displacement theta - theta_0 inside span(U)).

## 7. Scoring: three claims, scored separately

**Smallest timing difference worth claiming: delta_min = 50 updates**, twice the development pooled across-stream SD of the ordinary crossing time (25.7 updates, 8 seeds x 4 streams, section 4). The paired delay's own development across-stream SD is also 25.7 updates; it is the per-seed uncertainty quoted for an observed Delta.

1. **Initial slope (an exact check, not a discovery).** At every triggered held-out fork, the predicted dC/dt(0) and dD/dt(0) of each clone agree with central differences along an actual gradient step of that clone (step 1e-4, float64, `checks.py --slopes_only`) to relative error <= 1e-6. It holds if every checkpoint passes.
2. **Finite-time forecast at width 32 (seeds 8-15).** Scored on the seeds whose observed Delta is defined (triggered, both clones crossed). A predictor that gives no crossing for a clone makes no prediction of Delta there; that counts as an infinite error.
   - *Quantitative timing claim* holds only if (a) Delta is defined on at least 6 seeds; (b) the reduced model predicts Delta on at least 75% of them (rounded up); (c) against each timing baseline (shared onset, initial slope, linearized model) its absolute error on Delta is smaller on at least 75% of the scored seeds (rounded up) **and** its median absolute error is smaller.
   - *Ordering claim* holds if, on the seeds with |observed Delta| >= delta_min (at least 5 needed), the sign of the predicted Delta is right on all but at most one. A correct ordering earns only the ordering claim.
   - Reported beside the criteria: per-seed predictions and observations, the error of every predictor, the paired difference of absolute errors (baseline minus reduced model) with a 90% t-interval over seeds, and the same ordering count for each baseline.
3. **Width transfer to 64 (seeds 0-7 at r = 64), nothing refitted.** The same criteria as claim 2 at width 64, with the width-32 median delay added to the baselines. The only width-specific inputs are those the frozen algorithm computes from each checkpoint (rates, U, flows). If the continuation rule is unstable or the ordinary arm does not reach D* on width-64 seeds, that is the transfer result for the continuation rule: reported, and no other LR is tried in this round. The transfer claim is scored even if claim 2 fails, but a transfer of a forecast that failed at width 32 earns no sentence about transfer.

**Counting.** Untriggered trunks: listed with their reason, no forecast or arms, counted in every denominator (n triggered of 8). Uncrossed thresholds: a censored T_gamma leaves Delta (or the delay that needs it) undefined; the seed is listed and leaves the error comparisons; the reduced model's own "no crossing" is a prediction (scored as above), not a censoring.

## 8. Figure seeds

The trajectory panels show **seed 8 at width 32 and seed 0 at width 64**; if either is untriggered, the next triggered seed in order is shown and the substitution is stated.

## 9. Order of work

Per width: trunks to the fork (one GPU worker), the slope checks, the forecasts, commit and push of the forecasts (the commit id proves they preceded the arms), then the arms, then `score.py`. Width 64 starts only after the width-32 scores are committed (its last baseline needs them).

## Review

(Independent review before commit: findings and changes recorded here.)

## Amendments

None.
