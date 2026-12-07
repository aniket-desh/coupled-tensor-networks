# Pilot 2, step 4: preregistered prediction for the layer-1 freeze branch

Written after steps 1-3 (`../STATUS.md`, commit `172c681`) and before any branch has run. The commit that adds this
file is the proof that the prediction came first. Numbers are in `prediction_dev.json` and the branch points in
`spec_dev.json`, both written by `python -m studies.induction_attention.pilot2_step4 prereg` and committed with this
file.

## The branch and why

Freeze layer 1 (its W_Q, W_K, W_V, W_O; parameter names `WQ.0`, `WK.0`, `WV.0`, `WO.0`). Step 3's path attribution
assigns the growth of D before onset to four groups, and their shares are stable from D = 0.001 to D* = 0.05:
final Q/K 0.25, layer 1 0.23, final V/O 0.15 to 0.10, embeddings+readout 0.37 to 0.46. Layer 1 is chosen over the
larger embeddings+readout group because its share is the most constant through the approach (0.22, 0.23, 0.23, 0.25,
0.23 in five windows of D; the rule below assumes a constant share), because step 2 shows that D depends entirely on
layer 1's output at the value position (patching it from a run with a different predecessor key removes 1.25-1.53
times D at D = 0.002), and because it is the theory agent's example. Embeddings+readout mixes the token embeddings
of every position with the readout and its share drifts upward, so a constant-share prediction for it would be weaker.
One branch only; if this prediction misses, no second branch is tried in this round.

## Protocol

- Development seeds: attn2, lr 0.1, init 1, exchangeable sampler, seeds 0-9 (the retrain run's trunks).
- Branch point: the first saved checkpoint with D_sel >= 0.002 (selection bank 2121); t0 = 540 to 1460, D0 =
  0.0020 to 0.0022 (`spec_dev.json`).
- Two arms from that checkpoint with its data-stream state restored, so both see identical minibatches: control (all
  parameters train) and frozen (layer 1 fixed). Plain SGD, lr 0.1, batch 128, as the trunk. Light logging every 50
  steps (5 time units): C, D on the selection bank, D on the discovery bank, the gain. Horizon t0 + 1500; an arm stops
  early once D_sel >= 0.4 has held for 10 logs.
- Onset: the first log with D_sel >= D* = 0.05, interpolated linearly in log D from the previous log. An arm that
  never crosses within its horizon has an infinite onset time.

## Prediction

The rule: the log-growth rate of D is a sum of group contributions (step 3), and freezing layer 1 removes layer 1's
contribution and leaves the others unchanged at the same D. Then from (t0, D0) the frozen arm takes 1/(1 - s) times
as long as the control to reach D*:

    R = (T_frozen - t0) / (T_control - t0) = 1 / (1 - s),

with s = 0.2326, the median over the development seeds of layer 1's share of the growth of D along the replayed
path from D = 0.002 to D = 0.05 (per seed 0.219-0.273). So:

- **R_pred = 1.303**: the frozen arm's mean log-growth rate of D between D0 and D* is 0.767 times the control's.
- Delay: about 0.30 times the control's remaining time to onset, so about 60-75 time units (the trunks cross D*
  195 to 235 time units after their branch points; per seed in `prediction_dev.json`).
- Not predicted: onset that never happens. The rule says layer 1 accelerates induction but is not required for it.

## Tolerance and outcomes

The prediction is **right** on the development seeds if both hold:
1. the median over the 10 seeds of R_obs is within 0.10 of R_pred (1.203 to 1.403), with a frozen arm that never
   crosses counted as R = infinity; and
2. at least 7 of the 10 seeds have R_obs within 0.15 of R_pred (1.153 to 1.453).

Otherwise it **misses**. The two readings it is meant to separate: R near 1 (other groups take over layer 1's role,
so its share measures correlation rather than necessity) and R far above 1.4 or no onset (layer 1's growth gates the
other groups' contributions, so the additive rule fails). Also reported, not scored: the ratio of early log-slopes
(first 50 time units after the branch), the control arm's crossing against the trunk's (the control replays the
trunk), and the frozen arm's C (layer 1 does not carry copying, so C should stay near 0.5).

## Fresh-seed forecast (runs only if the development prediction is right)

The rule above is then frozen. Fresh model seeds 100-119 (never trained before), the same model, sampler and
optimizer; D for scoring on the fresh evaluation bank, seed 3131 (1024 layouts x 8 prompts, never used before). In
order:

1. Train each fresh trunk from initialization to its first log (every 50 steps) with D_sel >= 0.002, checkpoint
   there and stop (`trunk_horizon` t = 5000; a trunk that never triggers is reported as such and gets no forecast).
2. From each trunk's logs up to its trigger only, compute (`pilot2_step4 forecast`):
   - the baseline, an extrapolation of the recent log-slope of D: r0 = least-squares slope of log D_sel over the
     last 10 logs (50 time units), T_base = t0 + log(D*/D0) / r0, for both arms (the baseline knows nothing about
     the freeze, so it predicts R = 1);
   - the forecast: control T_ctrl = T_base (no claim beyond the baseline for the control) and frozen
     T_frozen = t0 + R_pred (T_base - t0), so R = 1.303 and delay (R_pred - 1)(T_base - t0).
   Commit and push the numerical forecasts (`forecast_fresh.json`) before either arm trains past the trigger.
3. Run both arms from each trigger checkpoint as on the development seeds, with D also logged on bank 3131.
4. Score with D on bank 3131, at the model-seed level, counting every seed (untriggered trunks, arms that never cross
   and missing runs are reported, never dropped): the number of seeds with R_obs within 0.15 of R_pred; the number
   where R_obs is closer to R_pred than to the baseline's 1; the number where the forecast frozen onset is closer to
   the observed one than the baseline's; median absolute onset errors of forecast and baseline for the frozen arm,
   and the baseline's error for the control. The forecast counts as supported if the median R_obs is within 0.10 of
   R_pred and at least 14 of 20 seeds have R_obs within 0.15 of R_pred.

My reading of "commit the numerical forecasts for the fresh seeds, and only then train them": a forecast from an
early checkpoint needs that checkpoint, so the trunks train to the trigger first, and the forecasts are committed
before anything trains past it.
