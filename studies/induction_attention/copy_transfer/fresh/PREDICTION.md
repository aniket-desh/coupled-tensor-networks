# Stage 2b: preregistered forecast for the copy-specific transfer test on fresh seeds

Written after stage 2a was committed and pushed (definition `5ab7b48`, development results `b35f74d`) and before any
fresh seed (200-219) has trained. This file, `prereg.json`, `calibration.json` and `../../copy_forecast.py` are committed
together first; the per-seed numbers (`forecast.json`, `spec.json`) follow in a second commit after the fresh trunks have
trained to their branch points and before any arm trains past them. Those two commit ids are the proof that the forecast
came first.

## What is being forecast

From each fresh seed's branch checkpoint (the first log with C >= 0.25 and rising, at t0 of about 3-4), three arms with
identical minibatches, as on the development seeds (`../dev/EXPERIMENT.md`): ordinary SGD; **sub**, the copy term
u_{C,b} = 2 (1/2 - C) grad_b C subtracted from final V/O's update (W_V, W_O of the second layer) during [t0, t0 + 20),
computed on the balanced intervention bank at every step; **sham**, an equal-norm update in final V/O orthogonal to
grad_b C and grad_b D over the same window. Afterwards all arms train normally to t = 6000.

## The reduced dynamics

The TTN's mechanism, transcribed. In the TTN, D = a r_D b_D and C = a r_C b_C share the value gain a, the copy residual's
gradient grows a, and the private induction factors grow at a rate proportional to a. Here the matching head (the
second layer's head) plays the role of the induction subsystem: its Q/K are the private factors, and the gain they see
is g = sigma_1(dD/dM)/sqrt(d_h), M = W_Q W_K^T/sqrt(d_h) (pilot 1's estimator). Final V/O plays the role of a.

1. **Gain deficit at the window's end (a gradient response).** At the checkpoint, the copy flow through final V/O
   raises log g at the rate T_b = (1/g) <grad_b g, u_{C,b}> per unit time (central difference along +-u_{C,b},
   `copy_transfer.transfer`). The copy flow decays with e_C = 1/2 - C, which falls at the rate k = (total copy rate)/e_C,
   where the total copy rate is sum_b <grad_b C, u_{C,b}> over all groups. Removing final V/O's copy flow therefore removes
   P = T_b e_C / (total copy rate) from log g to first order. Forecast: **delta = 1 - exp(-c P)**.
2. **How the shared gain evolves afterwards (the dynamical assumption).** The relative deficit delta persists unchanged
   until onset: once e_C is near 0, nothing restores final V/O's copy feature, as in the TTN, where a's only other source,
   the induction residual, is negligible until induction is large. (On the development seeds the deficit stayed within a
   few hundredths of its window-end value from t0 + 20 to t of about 300.)
3. **Onset delay.** The log-growth rate of D is a function of D times g^p (the TTN has p = 1). A persistent relative
   deficit then multiplies the remaining time to D* by **R = (1 - delta)^(-p) = exp(p c P)**, whatever the shape of the
   rate along the way.
4. **Absolute onset of the ordinary arm.** The growth law makes the time to onset inversely proportional to the gain:
   **T_ord = t0 + K / g0**, with g0 the gain at the checkpoint.

So **T_ord = t0 + K/g0, T_sub = t0 + R (T_ord - t0), T_sham = T_ord**, and the paired delays are
**(R - 1) K/g0** (sub) and **0** (sham: orthogonal to grad C and grad D, so it moves g only at second order).

**From each seed's checkpoint**: t0, T_b, e_C, the total copy rate, g0, all on the fresh intervention bank 5151.
**Calibrated on the development seeds** (medians of per-seed ratios, `calibration.json`, which also holds the constant
baseline's medians R = 1.4455, T_ord - t0 = 1031.8 and delta = 0.434): c = 2.502 (observed log
deficit / P; the TTN-style first-order estimate would be c = 1, and the excess absorbs the nonlinearity of the copy flow
over the window and the other groups' compensating copy learning), p = 0.665 (log R / log deficit; the TTN's p = 1 would
overpredict every development delay), K = 0.5178 (time to onset times g0).

**Leave-one-out on the development seeds** (calibrate on nine, forecast the tenth): median absolute error of the paired
delay 74 time units (median relative error 14%), of R 0.089, of delta 0.056, of T_ord 101. 9/10 seeds within the delay
tolerance below, 8/10 within the R tolerance, 10/10 within the delta tolerance.

## Baselines, given the same information

- **zero**: paired delay 0 for both arms.
- **slope**: pilot 2's recent log-slope extrapolation from the trunk's last 10 logs up to the branch point (D on bank
  5252): T = t0 + log(D*/D0)/r0 for every arm, no finite forecast if r0 <= 0 or D0 <= 0; paired delay 0. (D at t0 is
  at the bank's noise level, so this is expected to fail; it is the baseline the brief names.)
- **overlap**: the gradient-overlap forecast with the checkpoint geometry held fixed: the sub arm loses the immediate
  response J1 = <grad_b D, u_{C,b}> for the 20-unit window while D grows at the checkpoint's gradient-flow rate
  dD/dt = -<grad D, grad L>, so its paired delay is 20 J1/(dD/dt); 0 for the sham. (Leave-one-out median error 497.)
- **constant**: the development median effect without per-seed information: T_ord - t0 = 1031.8, R = 1.4455, paired
  delay 459.6 for every seed. This asks whether the per-seed checkpoint coefficients add anything over the population
  average. (Leave-one-out median error 212.)

## Protocol

- Fresh model seeds **200-219**, stream seed * 1000 + 1, the same model, sampler, optimizer and branch rule. New banks:
  intervention **5151** (256 layouts x 8), evaluation **5252** (1024 layouts x 8); neither has been used before. Seeds
  0-9 (development), 100-119 and bank 3131 (freeze test), 10-99 and bank 303 (pilot 1) are not touched.
- Each fresh trunk trains on the coordinator from initialization and stops at the first log where the rule fires
  (`copy_transfer trunk --seeds 200-219 --interv interv_fresh --score eval_fresh`); a trunk that has not fired by
  t = 60 is untriggered and gets no forecast. The checkpoint quantities come from `copy_transfer.measure` at that
  checkpoint on bank 5151; the forecasts from `copy_forecast forecast`.
- The arms run on a worker from `spec.json` with horizon t = 6000 and early stop once D on bank 5252 has stayed >= 0.1
  for 5 logs. **Raw trajectories shown in the figure: seed 200**, chosen now (the first fresh seed; no reason to prefer
  another).

## Scoring rule (`copy_forecast score`, D on bank 5252)

Every one of the 20 seeds is counted. An untriggered trunk, a missing arm, or an ordinary arm stopped by the worker's
cap before crossing is a miss for the forecast and for every baseline (error 1e18 in the medians, outside every
tolerance). A sub or sham arm that has not crossed is scored at its censoring time (the horizon t = 6000, or its last
log if the cap stopped it), a lower bound, and flagged. A baseline with no finite forecast (the slope baseline when
r0 <= 0 or D0 <= 0) has error 1e18 for that seed. Bootstrap: 10,000 paired resamples of the 20 seeds, 95% interval of
the difference of median absolute errors (model minus baseline).

1. **Lasting delay (primary).** The forecast paired delay of the sub arm against the observed one. **Supported** if at
   least **14 of 20** seeds are within **40%** of the forecast delay (|forecast - observed| <= 0.40 x forecast) **and**
   the median absolute error is below that of **each** of the zero, overlap and constant baselines, with the bootstrap
   interval entirely below 0 for each. Beating the constant baseline is what shows that the per-seed checkpoint adds
   predictive value; beating only zero and overlap (also reported) would mean that only the population-level effect was
   predicted. Also reported: how many seeds the constant baseline puts within 40% of its own forecast.
2. **Ratio.** At least 14 of 20 seeds with |R_obs - R_forecast| <= 0.15, **and** more such seeds than the constant
   R = 1.4455 achieves under the same tolerance.
3. **Gradient response.** The gain deficit at the window's end, 1 - g_sub/g_ord on bank 5151 at t0 + 20: at least 14 of
   20 seeds within 0.10 of the forecast delta, **and** more than the development median delta = 0.434 achieves.
4. **Absolute onset from early weights.** Median absolute errors of T_ord and of T_sub against the slope and constant
   baselines, with bootstrap intervals; "beats" a baseline only if the interval lies entirely below 0.
5. **Sham.** The forecast is 0; reported: the median and largest |sham delay| and how many exceed the smallest forecast
   sub delay.

On the development seeds the constant baselines reach 6/10 (delay within 40%), 7/10 (R) and 7/10 (delta), which is why
items 1-3 require beating them as well as reaching 14/20. The overlap baseline gets no calibration constant; with one
fitted on the development seeds (a scale of 22.4) its median development error would still be 405, because J1 changes
sign between seeds.

A miss is reported as a miss with its size. One group, one window, one sham: no second attempt in this round.
