# Theory agent's brief for the function-identical clone experiment (verbatim)

Received from the user on 2026-12-07 as "your official instructions", with: "continue to use /paper-writing for
plotting and /research-code". The text below is unedited. The theory agent's earlier answer that motivates it is in
`CONTEXT.md`.

---

I’d have the agent test **two predictions**. The first is exact at any width: how cloning changes the initial induction slope. The second is the research result: whether a small dynamical model built from the checkpoint weights can predict the **whole trajectory to onset**, first at 471K parameters and then at 3.71M without refitting. The prompt below gives the agent a concrete model for that second prediction.

---

## Prompt for the experiment agent

**Can two retrieval TTNs give identical logits on every prompt, yet have predictably different times to induction?** Test this at bond dimension 32 (**471,552 parameters**), then transfer the frozen forecasting method to bond dimension 64 (**3.71M parameters**). The strongest result would be an advance numerical prediction of **how many SGD updates separate the clones’ induction onsets**, including at the unseen width.

Work from `induction-followup`. Reuse the untied 16-leaf `TreeTN`, retrieval task, checkpoint generation, and matched-prompt \(C,D\) probes. Preserve the existing experiment records. Check available checkpoints and compute before regenerating runs. [Tree implementation](https://github.com/aniket-desh/coupled-tensor-networks/blob/c6f4950e/ctn/tree.py) · [Training and checkpoint code](https://github.com/aniket-desh/coupled-tensor-networks/blob/c6f4950e/studies/induction_dynamics/seq/train.py) · [Probes](https://github.com/aniket-desh/coupled-tensor-networks/blob/c6f4950e/studies/induction_dynamics/seq/probes.py) · [Width sweep](https://github.com/aniket-desh/coupled-tensor-networks/blob/c6f4950e/studies/lang/lang-induction/README.md)

### 1. Construct function-identical clones

Use the bond connecting the **left eight-leaf subtree to the root**. With the existing indexing, \(A=\texttt{model.W[2][0]}\) is the top-left fusion core and \(B=\texttt{model.C}\) is the root. This bond is fixed in advance: the designated source is on its left, and the query is on its right.

Fork at the first checkpoint where selection-bank \(D\) crosses \(0.25D_*\) while still below \(D_*\). Use the existing retrieval threshold \(D_*=D_{\rm Bayes}/2\approx1.2576\). Construct three clones with \(\gamma\in\{1/2,1,2\}\):
\[
A_\gamma=\gamma A,\qquad B_\gamma=B/\gamma.
\]
Multilinearity guarantees identical logits for every input. Verify this numerically on raw prompts, including held-out layouts. Make an additional control by applying an orthogonal rotation on this bond and its inverse at the root. [Existing onset and checkpoint definitions](https://github.com/aniket-desh/coupled-tensor-networks/blob/c6f4950e/studies/induction_dynamics/seq/run.py#L34)

Resume every arm with **fresh, plain SGD**, identical minibatches, and no momentum or weight decay. Existing Adam-trained trunks are fine. The earlier width-32 continuation used SGD learning rate 0.1. Check stability on development runs, then lock the continuation rule for both widths. Report time in updates and in \(t=\eta k\). [Previous SGD protocol](https://github.com/aniket-desh/coupled-tensor-networks/blob/c6f4950e/studies/induction_dynamics/followup/PLAN.md#L79)

### 2. Verify the exact prediction before testing onset

In the original checkpoint coordinates, clone training is exactly equivalent to multiplying the SGD updates to \(A\), \(B\), and all remaining weights by \(\gamma^{-2},\gamma^2,1\), respectively. Call this block-diagonal multiplier \(M_\gamma\). For \(S_b=-\langle\nabla_bD,\nabla_bL\rangle\), the initial gradient-flow prediction is
\[
\dot D_\gamma(0)=\gamma^{-2}S_A+\gamma^2S_B+S_{\rm rest}.
\]
Check the corresponding prediction for \(C\) too. Verify the slope using small steps on a common batch. As an end-to-end implementation check, run several identical minibatches through an actual clone and through the original parameterization with the blockwise learning rates above. Their logits should agree to numerical precision. The orthogonal control should track ordinary SGD.

### 3. Forecast onset with a nonlinear reduced model built from the weights

Use the following as the **primary finite-time forecasting hypothesis**. It has at most nine evolving coordinates, at either width.

1. At the **original** checkpoint \(\theta_0\), compute \(\nabla L\) on a fixed prediction bank sampled from the actual retrieval training distribution with the actual cross-entropy objective. Compute \(\nabla C,\nabla D\) on a separate discovery probe bank. Reserve a third probe bank for scoring the real runs.
2. Split parameters into three disjoint groups: \(A\), \(B\), and the rest. Within each group, orthonormalize the three restricted vectors \(\nabla_bL,\nabla_bC,\nabla_bD\), dropping numerically redundant directions under a fixed tolerance. Stack them into a block-supported orthonormal basis \(U\). **Build it once per checkpoint and use it for every clone.**
3. Restrict future weights to \(\theta(z)=\theta_0+Uz\), starting at \(z=0\). For each \(\gamma\), integrate
   \[
   \dot z
   =-(U^\top M_\gamma U)\,\nabla_z L_{\rm pred}(\theta_0+Uz).
   \]
   Evaluate the **actual nonlinear TTN contraction and softmax cross-entropy** at each reduced state. This lets a change in one core alter how the other cores learn. All three clones therefore start with the same function, but their predicted rates can change differently over time.
4. Read \(C(z(t))\) and \(D(z(t))\) on the discovery bank. Forecast the first crossing of \(D_*\), or record no crossing by the fixed horizon. **Save the full predicted curves, numerical crossing times, and paired delays before running the actual clone branches.**

The approximation is explicit: future training is assumed to stay sufficiently close, for predicting \(D\), to the directions identified at the checkpoint. Including each group’s loss gradient makes the initial velocity exact on the prediction bank. **It gives no guarantee about the eventual crossing.** On development seeds, check bank-size and integration-step convergence. After scoring, diagnose a miss by measuring how much of the actual gradient leaves the frozen subspace over time. Keep those future gradients out of the forecast.

### 4. Give the forecast a serious test at both widths

- **Baselines:** compare against a shared onset time for the three behaviorally identical clones, the exact initial-slope extrapolation \((D_*-D_0)/\dot D_\gamma(0)\), and the same reduced model with logits linearized at the checkpoint. The last comparison tells us whether evolving tensor interactions add predictive value. At width 64 also compare against simply reusing the **width-32 median clone delay**.
- **Primary endpoint:** predict the signed separation \(T_{1/2}-T_2\) in updates. Also score each clone’s absolute crossing time and its delay relative to \(\gamma=1\). Plot **\(D\) at matched held-out cross-entropy**. This distinguishes a clone acquiring selective copying earlier from one that just runs faster along the same loss curve.
- **No-refit transfer:** use width-32 development seeds to lock the bond, checkpoint rule, basis construction, tolerances, banks and sample sizes, solver, learning-rate rule, horizon, baselines, and success criteria. Then test on untouched width-32 and width-64 seeds. Computing \(U\) from a new checkpoint’s weights is part of the frozen algorithm. Fitting a width-64 time multiplier or selecting different directions after seeing its trajectories would be a new experiment.
- **Scoring:** preregister the minimum timing difference worth claiming using ordinary-run variability on development seeds. Report per-seed predictions and observations, errors against every baseline, paired uncertainty, untriggered trunks, and uncrossed thresholds. A correct ordering alone earns an ordering claim. A quantitative timing claim requires beating the timing baselines on held-out seeds.

### 5. Deliver the figure that would justify the claim

Make one figure with **width 32 and width 64 side by side**. For a seed chosen in advance at each width, show the common starting behavior, the three forecast \(D(t)\) curves, actual SGD trajectories, and forecast versus observed threshold crossings. Underneath, plot predicted versus observed **paired delays for every seed**, with the identity line and the strongest baseline. Include the forecast commit, result commit, and one reproduction command.

The sentence we are testing is: **“From one early checkpoint, a nine-coordinate model predicted how a function-preserving change of weights shifted induction onset, and the same rule transferred from 471K to 3.71M parameters.”** Score the initial slope, the finite-time forecast, and the width transfer separately so we know exactly which part holds.
