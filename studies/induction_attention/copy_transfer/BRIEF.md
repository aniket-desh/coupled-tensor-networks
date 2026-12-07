# Theory agent's brief for the copy-specific transfer test and the post figure (verbatim)

Received from the user on 2026-12-07 at about 00:25 UTC, with: "Utilize /paper-writing for writing tips and plotting
aesthetics. Tmux everything (closing mac lid soon)". The text below is unedited. Everything after "Paste this into the
experiment agent" is the task.

---

The post I’d aim for is **“From the weights before induction, we predicted which training intervention would delay it, and by how much.”** You already have the most striking opening figure for that post: three TTNs give identical answers on every prompt, yet their weights predict three different induction times. The experiment that would earn the transformer part of the headline is a **prospective, copy-specific intervention**. The layer‑1 freeze is a valuable intermediate result because it tests whether a gradient measurement can predict a lasting change in behavior. [TTN clone experiment](https://github.com/aniket-desh/coupled-tensor-networks/blob/ca0e7526/studies/induction_dynamics/README.md) · [Registered transformer freeze](https://github.com/aniket-desh/coupled-tensor-networks/blob/ca0e7526/studies/induction_attention/pilot2/step4/PREDICTION.md)

**Paste this into the experiment agent:**

---

Work in `aniket-desh/coupled-tensor-networks` on `induction-followup`. Finish the registered attention experiment, then run one new experiment that directly tests whether the feature-sharing mechanism derived for the TTN predicts induction in the ordinary two-layer attention model. Produce the figures, numerical forecasts, and a short Zulip draft supported by the results. Reconcile the current branch, active workers, and remaining compute before launching anything. The sequence-TTN agent has its own runs; incorporate its final results without duplicating them. [Repository branch](https://github.com/aniket-desh/coupled-tensor-networks/tree/induction-followup)

### 1. Finish the prediction already on record

Run and score `pilot2/step4/PREDICTION.md` exactly as committed. The forecast is that freezing layer 1 at \(D\simeq0.002\) multiplies the remaining time to \(D_*=0.05\) by **1.303**. Follow the existing development gate and fresh-seed protocol. Report the observed ratio, paired delays, absolute onset errors, comparison with recent-slope extrapolation, and every missing or censored seed. Preserve the original verdict if it misses. The new copy-specific experiment below asks a separate question and can proceed on its own merits. [Frozen protocol](https://github.com/aniket-desh/coupled-tensor-networks/blob/ca0e7526/studies/induction_attention/pilot2/step4/PREDICTION.md)

### 2. Run the decisive transfer test: does learning to copy accelerate later induction?

In the exact TTN, blocking **only the unconditional-copy gradient into the shared value encoder** moved the predicted induction half-time from **47.44 to 182.07**. Raw-prompt training reproduced it. Construct the closest controlled intervention in the ordinary two-layer attention model. Derive the transformer prediction from its own checkpoint. The TTN’s factor of 3.84 belongs to the toy model. [Exact intervention and controls](https://github.com/aniket-desh/coupled-tensor-networks/blob/ca0e7526/studies/induction_dynamics/README.md)

- **Start while copying is being learned.** Use the exchangeable two-source task, plain SGD, and the existing \(C,D\) normalization. On development seeds, choose an online checkpoint rule where \(C\) is still rising and \(D\) is below onset. Measure the copy gradient there. The freeze experiment’s \(D=0.002\) trigger may come after most of the copy-learning signal has disappeared.
- **Identify the shared parameters.** On a balanced bank the half-MSE decomposes as \(L=(C-\tfrac12)^2+(D-\tfrac12)^2+L_{\rm residual}\). The copy term therefore contributes \(u_{C,b}=2(\tfrac12-C)\nabla_b C\) to the gradient-flow update of parameter group \(b\). Use development seeds to nominate one group and explain why the TTN mechanism implicates it. Measure both the immediate response \(\langle\nabla_bD,u_{C,b}\rangle\) and whether a copy update changes the model’s subsequent ability to learn \(D\). A shared feature can accelerate later learning even when the immediate movement in \(D\) is small.
- **Fork identical checkpoints into three arms.** Continue ordinary training. In the second arm, subtract only \(u_{C,b}\) from the nominated group’s update during a fixed early window. In the third, apply an equal-norm sham modification in the same group, orthogonal to the local copy and induction gradients. Pair the minibatches across arms, verify the implemented updates numerically, then return all arms to ordinary training. Record \(C(t)\), \(D(t)\), and the remaining time to \(D_*=0.05\). The primary endpoint is the **lasting paired shift in onset after the intervention ends**.
- **Write the forecast before the test.** Specify the reduced dynamics, which coefficients come from the early checkpoint, which are calibrated on development seeds, and how the equations yield a numerical onset time for each arm. State what is assumed about how the shared gain evolves. A one-step gradient identity gives an initial slope; obtaining a timing prediction requires an additional dynamical assumption. If the data support only a short-horizon prediction, commit that narrower forecast and score it at its stated horizon.
- **Give the theory real competition.** Use fresh model seeds disjoint from development and the registered freeze test. Commit the seed list, per-seed forecasts, thresholds, tolerances, horizon, and scoring rule before any arm trains past its branch point. Compare against zero paired delay, recent behavioral-slope extrapolation, and a gradient-overlap forecast that holds the checkpoint geometry fixed. Score paired delay and absolute time separately, with uncertainty across model seeds. Report whether the TTN-derived model adds predictive value over those baselines.

### 3. Check what computation the transformer learned

Use saved checkpoints for one inexpensive test. Swap the two source-key identities while holding positions, values, and query fixed. Patch the resulting layer‑1 state **only at the later value position** into the clean run. Its visible prefix contains exactly the same two key identities, but its immediate predecessor has changed. Measure the downstream \(D\) effect for each query choice and source order. This distinguishes sensitivity to key order from an account based solely on which keys have appeared. Report the result as evidence about the computation at that site. [Existing patching code](https://github.com/aniket-desh/coupled-tensor-networks/blob/ca0e7526/studies/induction_attention/tf2.py#L94)

### 4. Make the figure the post would stand on

Build one figure with three panels from saved data:

1. **Identical behavior, different futures.** Overlay the exact TTN forecasts and raw-GD trajectories for the function-matched clones. Mark their common starting output and their distinct predicted crossing times.
2. **Where the theory transfers.** Show the TTN, factored shifted-key head, and direct-score control against their predicted small-seed delays of **1.45054, 2.30259, and 0**. Alongside them, show the ordinary transformer’s observed departure from the fixed-gain law. [Bridge experiment](https://github.com/aniket-desh/coupled-tensor-networks/blob/ca0e7526/studies/induction_attention/README.md)
3. **The prospective causal test.** Plot predicted versus observed **paired onset delay** for each held-out transformer seed, with the identity line, zero-delay baseline, sham results, and censored counts. Include one seed chosen in advance whose raw trajectories show when the intervention ended and when induction emerged.

Finish with the strongest sentence the evidence earns. Distinguish **predicting a gradient response**, **predicting an intervention’s lasting delay**, and **predicting absolute onset from early weights**. State which succeeded, which missed, and by how much. Include the sequence-TTN timing result even if it stays null. Give me the Zulip draft, figure, forecast and result commits, reproduction commands, and total spend. Prioritize the causal test and its baselines over adding transformer depths.
