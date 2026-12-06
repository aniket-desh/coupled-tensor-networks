# When does a tree tensor network learn induction?

> **Errata (follow-up audit, 2026-12-06).** The text below is the first round's write-up as published. Corrections are recorded with their old and new values in [`followup/STAGE0.md`](followup/STAGE0.md): the reproduction gate now uses each seed's own Bayes accuracy (seed 1's t90 is 2,100, not 2,050; all gates still pass); "within 0.1%" holds for E2 and E5 at η = 0.005 but not for the E3 clones, whose largest error at that step is 0.220%; "59 checks" were 57 asserted comparisons; and the statement that Adam "cancels" the mechanism is a hypothesis, not a measurement. The follow-up's results are in [`followup/README.md`](followup/README.md).

Every numerical forecast in Experiments 2 to 5 of [`BRIEF.md`](BRIEF.md) held. Each forecast was computed from the weights by the factor ODE and committed before the raw-prompt training it forecast. Float64 gradient descent on the raw prompts then crossed every threshold within 0.1% of the forecast time. At η = 0.005 the largest gap was 0.023 time units, and halving η roughly halved it. The central interpretability result also held. Three clones give the same output on every prompt to 1.1e-16, yet they reach I = 1 at times 5.3, 10.2 and 19.0, within 0.05% of the forecasts from their factor weights. A forecast that sees only the input-output function has to give all three the same time, and it misses by −46% to +95%. The response of induction to a copy reward sits entirely in the shared value encoder u. Pulsing R and B, or any block of the structurally unshared model, gives zero to rounding (at most 2.2e-12).

These results test a model whose aligned factor flow is exactly its gradient flow, on an eight-prompt population with no sampling noise. They show that the derivation, the forecasts and two independent implementations agree, and that the parameterization carries information the behavior does not.

Experiment 6 asks whether the block-level reading transfers to a trained sequence TTN, and the answer splits in two. It transfers at a checkpoint and fails over training. On a regenerated retrieval TreeTN (width 32, three seeds), the block with the largest discovery-bank product ⟨∇_b C, ∇_b D⟩ is also the block whose copy pulse moves held-out selective copying most, at all 9 (seed, checkpoint) cases. Signs agree in 30 or 31 of 31 blocks, and the rank correlation between discovery products and held-out responses is at least 0.99. That block is the root core in 7 cases and the blank query-side leaf in the other 2. But the pulse doesn't make selective copying arrive earlier. Its jump in D is under 0.06, against a threshold D* = 1.26. In the 7 cases that pulse the root, the gain is gone or negative within 1,000 updates of Adam training. The threshold crossing moves by zero 50-update grid steps in all 27 paired runs. In this model the coupling is spread over many blocks and the gain doesn't persist ([below](#experiment-6-transfer-to-a-sequence-ttn)).

Code: `model.py` (raw-prompt cell, readouts, factor flows), `checks.py` (Experiment 1), `experiments.py` (forecasts `f2 f3 f4 f5`, runs `e2 e3 e4 e5`), `plot.py` (figures and the tables below, from saved results only). Forecasts are in `results/forecasts/`, training and intervention outputs in `results/`, and a source snapshot in `results/source/`. The code base is `e802c31` plus the brief commit `5028577`. The forecast files went in at `d864ccf` (Experiments 2, 3, 5) and `e0819b2` (Experiment 4), each before the run it forecast.

## Conventions

These follow the brief exactly. The teacher strengths s = (s_C, s_D) = (0.5, 0.5) are passed explicitly; the repo's usual s_1 = 1 is not used. The value basis is x_v = (v, 1), x_k = (1, k), x_q = (1, q), with the value in coordinate 0, matching g = (1, 0). Every initialization has zero balance constants unless it is a γ ≠ 1 clone. Time is gradient-flow time, t = η × steps.

ODE crossings are exact event times on the DOP853 dense interpolant (rtol 1e-12, atol 1e-14, maximum step 0.5). GD crossings are reported as the first sampled step with C ≥ 0.25 (or I ≥ 1), the brief's convention, and also interpolated linearly between steps. The copy half-time is the first upward crossing of C = 0.25, and the induction half-time is the first upward crossing of I = 4D = 1.

C, D and I are always read from model outputs through the swap differences Δ_± of Section 5, never from the weights. `checks.py` confirms that they equal the projections E[vf] and E[qkvf], and the repo's `coeffs`, to 1e-16.

## Three kinds of evidence

- **Deterministic identities** (Experiment 1, the block responses of Experiment 4, the clone and two-source identities). These are exact statements about the eight-prompt or sixteen-tuple population, checked to rounding.
- **Independent raw-training checks** (Experiments 2, 3, 5). Torch autograd on a three-core forward pass over raw tokens, against factor-ODE forecasts computed and committed beforehand. The two routes share only the definition of the task.
- **New sequence runs** (Experiment 6). These have no numerical forecast.

## Experiment 1: the raw-prompt interface

All 59 checks in `results/checks.json` pass, and `python -m studies.shared_feature.checks` passes first. Over five random dense seeds at scale 0.7 in each model, the explicit scalar forward pass agrees with the repo's einsum network. The scalar half-MSE matches `SHARED.loss` to 8.9e-16, the autograd gradient matches `SHARED.grad` to 1.8e-15, and the output-derived C and D match `SHARED.coeffs` to 1.1e-16; the unshared `CONTROL` agrees equally well. An independent central-difference gradient (step 1e-5) matches autograd to 8.3e-11. `pack` and `unpack` round-trip exactly.

The teacher reproduces the label on all eight prompts, with I = 2 and Δ_- = 0, and the zero predictor gives I = 0. All four per-query swap differences of the teacher are 2 on a match and 0 on a mismatch, and reversing the swap order flips their sign. On an asymmetric aligned state the readout gives C = 0.324 and D = 0.081, equal to the factor products. Re-expressing that state in the alternative basis x_v = (1, v), with u's value coordinate swapped, leaves every output unchanged. The full truth table is in `results/checks.json`.

`checks.py` also checks what the later experiments rely on:

- The factor ODE equals the dense parameter flow for the shared, blocked and unshared arms (largest coefficient gap 1.4e-11 over t ≤ 120), and the aligned sector stays exactly closed.
- At a checkpoint, the raw blocked update of u equals ȧ = r_D b_D e_D to 6e-18.
- Clones give identical outputs (1.1e-16).
- For dense random weights, 4⟨∇_u D, ∇_u C⟩ = 4M₀₀M₁₁, the R,B and unshared cross products are zero, and the two-source loss and gradient match the residual-weighted factor flow.

## Experiment 2: the full trajectory, and blocking the shared copy update

**Figure 1** ([PDF](figures/fig1_single_source.pdf), ![](figures/fig1_single_source.png)). Left: Δ_+, Δ_- and I in the shared model, ODE forecast as lines and raw GD (η = 0.005) as circles. Middle and right: C and I for the four arms.

Half-times against the forecasts (the brief's table and the forecast agree to every printed digit). The deviation column is GD first sampled minus ODE:

| Arm | | ODE forecast | GD η = 0.01 | GD η = 0.005 | GD η = 0.0025 | deviation at η = 0.005 |
|---|---|---:|---:|---:|---:|---:|
| shared | copy | 37.84444 | 37.870 | 37.860 | 37.850 | +0.016 (+0.041%) |
| shared | induction | 47.43825 | 47.480 | 47.460 | 47.450 | +0.022 (+0.046%) |
| blocked copy grad into u | copy | 148.89164 | 148.920 | 148.905 | 148.898 | +0.013 (+0.009%) |
| blocked copy grad into u | induction | 182.06664 | 182.110 | 182.090 | 182.078 | +0.023 (+0.013%) |
| unshared control | copy | 37.84984 | 37.880 | 37.865 | 37.858 | +0.015 (+0.040%) |
| unshared control | induction | 182.06664 | 182.110 | 182.090 | 182.078 | +0.023 (+0.013%) |
| symmetric seeds | copy = induction | 38.28900 | 38.320 | 38.305 | 38.298 | +0.016 (+0.042%) |

At η = 0.005 the first sampled crossings for the shared and blocked arms are 37.860, 47.460, 148.905 and 182.090, identical to the earlier GD numbers quoted in the brief. Every onset error is below the brief's 0.05 implementation bar. The error is first order in η, as Euler steps on a smooth flow should give: at η = 0.0025 the gaps are 0.006 to 0.012. In the symmetric arm C(t) = D(t) at every step, so the two half-times are equal at every η (38.289 by ODE). The brief predicted their equality but gave no value.

Blocking only the copy residual's update of u delays induction by a factor of 3.84, from 47.44 to 182.07, and the copy half-time by 3.93. The unshared control has the same induction half-time as the blocked arm, 182.07, as the brief explains: on this initialization both arms run the same induction subsystem. Its copy half-time, 37.85, equals the shared model's to within 0.006. So in the unshared model, removing the shared value encoder costs induction the same 134.6 time units that blocking costs, while copying itself is untouched. This control separates "copying helps induction through u" from "copying and induction compete".

The wrong-source peak, an independent prediction:

| | ODE | GD η = 0.01 | GD η = 0.005 | GD η = 0.0025 |
|---|---:|---:|---:|---:|
| max Δ_- | 0.9844104 | 0.9846352 | 0.9845231 | 0.9844668 |
| time of max | 42.33868 | 42.360 | 42.350 | 42.3425 |
| symmetric arm, max abs Δ_- | 4e-16 | 0 | 0 | 0 |

The GD peak height converges to the forecast at first order in η (the error is 1.1e-4 at η = 0.005), and the trained peak time is within 2.3 sampling intervals of the forecast. A fit to the loss curve alone would not have produced this transient. The shared model transiently copies the mismatched source almost as strongly as the matched one, then unlearns it as D catches up. The blocked arm has a larger and later mismatch peak (forecast 1.3901 at t = 176.81, GD 1.3901 at 176.83), because copy finishes long before induction starts. In the unshared arm Δ_- rises to 0.9999986 by t = 52, stays above 0.99 until t ≈ 170, and falls to zero as induction arrives around t = 182.

## Experiment 3: different futures from identical behavior

**Figure 2** ([PDF](figures/fig2_clones.pdf), ![](figures/fig2_clones.png)). Left and middle: I(t) after cloning, on a log scale. The lines are factor-ODE forecasts, the circles are raw GD at η = 0.001, and the dotted line is the behavioral baseline. Right: the finite-interval GD slope log[I(τ)/I(0)]/τ relative to the exact initial slope, for both step sizes.

Clones u' = γu, R' = R/√γ, B' = B/√γ of the balanced checkpoint with C = 0.5 and D = d produce the same outputs on all eight prompts (largest difference 1.1e-16). Each run resumes with plain GD and no optimizer state.

| D(0) | γ | exact initial slope | GD slope, τ = 0.01, η = 0.001 | ODE time to I = 1 | GD η = 0.001 | deviation | GD η = 0.005 | behavioral baseline | baseline error |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e-4 | 0.5 | 0.397115 | 0.397074 | 19.02813 | 19.030 | +0.002 (+0.010%) | 19.040 | 10.22209 | −8.81 (−46.3%) |
| 1e-4 | 1 | 0.793674 | 0.793516 | 10.22209 | 10.224 | +0.002 (+0.019%) | 10.235 | 10.22209 | 0 |
| 1e-4 | 2 | 1.587209 | 1.586578 | 5.31547 | 5.318 | +0.003 (+0.048%) | 5.325 | 10.22209 | +4.91 (+92.3%) |
| 1e-6 | 0.5 | 0.396853 | 0.396814 | 30.63023 | 30.634 | +0.004 (+0.012%) | 30.650 | 16.02430 | −14.61 (−47.7%) |
| 1e-6 | 1 | 0.793700 | 0.793543 | 16.02430 | 16.028 | +0.004 (+0.023%) | 16.040 | 16.02430 | 0 |
| 1e-6 | 2 | 1.587399 | 1.586769 | 8.21693 | 8.220 | +0.003 (+0.037%) | 8.235 | 16.02430 | +7.81 (+95.0%) |

All six exact slopes and ODE times equal the brief's table to its printed digits. The GD slopes were estimated over intervals τ from 2 down to 0.01 at η = 0.001 and 0.005. For τ ≤ 0.1 they sit 0.01% to 0.2% below the exact initial slope, and that offset is the Euler bias. Each step multiplies r_D and b_D by about 1 + η a e_D, so the discrete log-rate of D = a r_D b_D is lower by a relative ηλ/4, where λ is the exact slope. That predicts −0.20% at η = 0.005 and γ = 2, as observed, and −0.04% at η = 0.001. At larger τ the d = 1e-4, γ = 2 clone bends away because I is no longer small (Figure 2, right).

The behavioral baseline is the reduced balanced-branch flow from the current (C, D), which is the only forecast a model of the input-output function can make; the brief asks for the γ = 1 forecast to stand in for it. The baseline issues one time per d. Run independently from (C, D) with `solve_reduced`, it reproduces the γ = 1 forecast to 5e-8. It is right for γ = 1 and wrong by roughly a factor of two in each direction for the other two clones, because γ changes the balance between the shared value gain a and the private factors. The factor weights determine that balance; the outputs don't.

## Experiment 4: localizing the copy-to-induction response

**Figure 3** ([PDF](figures/fig3_block_response.pdf), ![](figures/fig3_block_response.png)). Left: measured J_b against the prediction 4 r_C b_C r_D b_D from the checkpoint weights. Middle: the zero controls on a log scale. Right: dense random shared weights against the signed prediction 4M₀₀M₁₁.

The checkpoints are the parameters of the ordinary shared GD run (η = 0.005) at t = 30, 38, 42, 47 and 55. The predictions were computed from those weights and committed (`results/forecasts/e4.json`) before any pulse was applied. The unshared control is each checkpoint with u cloned into both rows of the value encoder, so its outputs are identical. J_b(h) is the symmetric difference of I along ∇_b C, with ∇_b C computed once at the checkpoint.

| t | I | predicted J (u, all) | J_u, h = 1e-2 | J_u, h = 1e-3 | J_u, h = 1e-4 | abs error, h = 1e-3 | J_all, h = 1e-3 | J_u on two-source bank | largest abs J, R,B only | largest abs J, unshared (all, U, R,B) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 1.3e-5 | 2.51026e-6 | 2.51026e-6 | 2.51026e-6 | 2.51026e-6 | 7e-16 | 2.51026e-6 | 2.51026e-6 | 1.7e-15 | 0 |
| 38 | 7.1e-4 | 4.57597e-4 | 4.57597e-4 | 4.57597e-4 | 4.57597e-4 | 5e-15 | 4.57597e-4 | 4.57597e-4 | 5.6e-13 | 0 |
| 42 | 0.0175 | 0.0138106 | 0.0138106 | 0.0138106 | 0.0138106 | 9e-14 | 0.0138106 | 0.0138106 | 5.6e-13 | 5.6e-13 |
| 47 | 0.772 | 0.505355 | 0.505355 | 0.505355 | 0.505355 | 8e-14 | 0.505355 | 0.505355 | 5.6e-13 | 0 |
| 55 | 1.999 | 1.00016 | 1.00016 | 1.00016 | 1.00016 | 6e-14 | 1.00016 | 1.00016 | 1.1e-14 | 2.2e-12 |

The u-only pulse accounts for the whole response at every checkpoint. The R,B-only pulse and every block of the unshared model give zero to rounding, as the brief predicts. The response grows by almost six orders of magnitude, from 2.5e-6 at t = 30 to 1.0 at t = 55, because it is proportional to the private induction factors r_D b_D, which are still near their seed early on.

All three step sizes are stable, for a structural reason. Along ∇_u C (and along ∇_all C, whose R,B part touches only row 0 of R and column 0 of B), D = (g·u)M₁₁ is linear in the step, so the central difference has no truncation error. What remains is cancellation, which grows as h shrinks: on dense weights the error goes from about 1e-14 at h = 1e-2 to about 1e-12 at h = 1e-4.

The prospective out-of-sample check uses the separate sixteen-tuple two-source bank, where I = 4E[ZF]/2. It gives the same response to all printed digits, as the tied-cell identity of Section 8 requires. On five dense random shared weights the signed prediction 4M₀₀M₁₁ ranges over −3.92 to +2.20, and J_all and J_u match it with error at most 1.4e-12. J_RB is at most 1.1e-13 there too.

## Experiment 5: two sources and a data-driven head start

**Figure 4** ([PDF](figures/fig4_two_source.pdf), ![](figures/fig4_two_source.png)). Left: two independent sources with a tied cell, against the single-source curves at 2t (grey band). Middle and right: the symmetric start at p = 0.8 and p = 0.2, with p held fixed (solid) or switched to 0.5 at t = 40 (dashed). C and D are always read on the p = 0.5 probe.

| Arm | | brief | ODE forecast | GD η = 0.005 | deviation |
|---|---|---:|---:|---:|---:|
| independent sources | copy | 18.92222 | 18.92222 | 18.935 | +0.013 (+0.068%) |
| independent sources | induction | 23.71913 | 23.71913 | 23.740 | +0.021 (+0.088%) |
| p = 0.2 fixed | copy / induction | 62.86765 / 53.05489 | 62.86765 / 53.05489 | 62.895 / 53.075 | +0.027 / +0.020 |
| p = 0.2, switch at 40 | copy / induction | 61.52234 / 60.24140 | 61.52234 / 60.24140 | 61.550 / 60.265 | +0.028 / +0.024 |
| p = 0.5 fixed or switched | copy = induction | 69.86033 | 69.86033 | 69.880 | +0.020 (+0.028%) |
| p = 0.8 fixed | copy / induction | 53.05489 / 62.86765 | 53.05489 / 62.86765 | 53.075 / 62.895 | +0.020 / +0.027 |
| p = 0.8, switch at 40 | copy / induction | 60.24140 / 61.52234 | 60.24140 / 61.52234 | 60.265 / 61.550 | +0.024 / +0.028 |

With independent sources the forecast two-source coefficients equal the single-source ones at 2t to 1.6e-11. GD at η = 0.005 behaves like single-source GD at η = 0.01, and its deviations (+0.013, +0.021) are close to that run's (+0.026 and +0.042 single-source time units, halved). The p = 0.2 and p = 0.8 arms are exact C ↔ D mirror images, as the symmetric initialization and equal strengths require, and they are mirror images in training too.

The p arms rank induction times in a way the brief warned about, and the conflict fraction alone would not predict it. At p = 0.8 only 20% of examples have conflicting values, yet induction reaches I = 1 at 62.87, earlier than at p = 0.5 (69.86), where half the examples conflict. The copy mode, favored at p = 0.8, grows the shared value gain a that induction also uses. With the symmetric start at p = 0.5 neither mode gets a head start, and both wait. Switching to p = 0.5 at t = 40 brings the lagging mode forward and pushes the leading one later: at p = 0.2, induction moves from 53.05 to 60.24 and copy from 62.87 to 61.52.

The brief asks for unconditional copying, selective copying and agreement and conflict margins to be reported separately. In this exact aligned model they are not independent. On agreeing tuples Z = 0 and yF = 2C. On conflicting tuples X = 0 and yF = 2D, so the conflict accuracy is 1 as soon as D > 0. The saved margins (`results/e5.npz`) equal 2C and 2D throughout, ending at 1.0 in every arm.

## Experiment 6: transfer to a sequence TTN

This experiment has no numerical forecast, and its evidence is of the third kind: new training runs of a sequence model. The design, the nomination rule, the threshold and the held-out summaries were committed before any regenerated checkpoint existed ([`seq/PLAN.md`](seq/PLAN.md) at `3d5a265`, decisions in its section 8). One dated amendment, at `d321557`, moved seeds 1 and 2 to workers before either existed. Each seed's nomination file was committed before that seed's pulses ran (`0678b78` for seed 0, `6c55376` for seeds 1 and 2). The per-seed fact sheet is [`seq/RESULTS.md`](seq/RESULTS.md).

**Model and checkpoints.** `studies/lang/lang-induction/` kept no weights, so the retrieval tree at width 32 was regenerated with checkpoints every 100 updates. The configuration is unchanged from the original: 471,552 parameters, Adam at peak LR 3e-4 on the original cosine schedule, batch 256 and online data. It is an untied TreeTN over 16 leaves, holding seven key-value pairs and a query, with eight output logits and no nonlinearity, so the logits are linear in every core.

- Seed 0 ran on the coordinator CPU with one thread.
- Seeds 1 and 2 ran on two H100 pods. On each pod a timing step found the 22-thread CPU faster per update than the GPU (6.4 and 5.6 ms against 8.7 and 9.4 ms), so by the preregistered rule they also trained on CPU.
- Every seed passed the reproduction gate against the original run's curves. The update at which each first reached 90% of Bayes accuracy lay in the window [1,777, 2,588], and every diagnostic-loss point lay inside the original seeds' envelope widened by 0.05 nats.

**Figure 5** ([PDF](figures/fig5_seq_regen.pdf), ![](figures/fig5_seq_regen.png)). Left: held-out C (dashed) and D (solid) for the three regenerated seeds, with the branch checkpoints marked. Right: the regenerated diagnostic accuracy over the original runs.

The curves show the brief's staging. Diagnostic accuracy sits on a 0.33 plateau, which is exactly what a key-blind copier scores. During that plateau held-out C rises while D stays near zero (0.01 at update 300 in seed 0). D then crosses D* = 1.258 at about update 1,190 in seed 0.

**Probes and readout.** Each family places a designated key-value pair 7 leaves before the query, where it meets the query only at the root. Match and mismatch swap the designated key with a competitor key, so the token multiset and the query stay fixed. Within each, the designated value swaps B ↔ E.

The margin is m = z_E − z_B at the root. C and D are the brief's (Δ_+ ± Δ_−)/4 over a bank, and Bayes gives C = D = 2.515 on this logit scale. Two banks of 2,688 families are exactly counterbalanced over key identity, competitor position (three before and three after the source) and the (B, E) pair. They use the same cells with independent fills: discovery (seed 60,001) and held-out (seed 60,002).

**Steps 2 and 3: nomination generalizes to held-out prompts.**

**Figure 6a** ([PDF](figures/fig6_seq_step3.pdf), ![](figures/fig6_seq_step3.png)). Held-out response J_b against discovery product P_b, each scaled by its largest value, for all 31 blocks at each branch checkpoint. The stars are the nominees.

 At three branch checkpoints per seed, chosen by rule from the ordinary run's D (plateau, early rise, mid rise), the nominated block is the candidate with the largest discovery product. The control is the same-size candidate with the smallest |product|.

| seed | update | D (discovery) | nominated | control | sign agreement, 31 blocks | Spearman, 11 candidates | Spearman, 31 blocks | nominated has the largest held-out equal-norm response | nominated beats control |
|---:|---:|---:|---|---|---:|---:|---:|---|---|
| 0 | 400 | 0.023 | root C | W1_7 | 30/31 | 1.000 | 0.999 | yes | yes |
| 0 | 800 | 0.384 | root C | W2_3 | 31/31 | 0.991 | 0.999 | yes | yes |
| 0 | 1000 | 0.804 | root C | W1_7 | 31/31 | 0.991 | 0.999 | yes | yes |
| 1 | 500 | 0.045 | root C | W2_3 | 31/31 | 1.000 | 0.994 | yes | yes |
| 1 | 800 | 0.404 | root C | W1_7 | 31/31 | 1.000 | 1.000 | yes | yes |
| 1 | 900 | 0.663 | root C | W1_7 | 31/31 | 1.000 | 1.000 | yes | yes |
| 2 | 500 | 0.032 | root C | W2_3 | 31/31 | 0.991 | 0.998 | yes | yes |
| 2 | 900 | 0.420 | blank leaf A_15 | A_14 | 31/31 | 1.000 | 0.998 | yes | yes |
| 2 | 1000 | 0.684 | blank leaf A_15 | A_14 | 31/31 | 1.000 | 1.000 | yes | yes |

The responses are held-out common-step responses at α = 1e-3, reported as ⟨∇_b D_held, ∇_b C_disc⟩ with no factor of 4, since D is read directly from the margin. The secondary rule nominates by the product with the logit-scale part removed. It named the same block in all 9 cases, so the preregistered fourth arm never ran.

The coupling isn't concentrated in one block. Nearly every candidate has a positive product, and the top three are always the root C, the blank leaf A_15 and the designated value leaf A_7, in some order. The non-positive candidates are all small level-1 or level-2 query-side cores. W1_7 is negative at seed 0 update 400 (−5.4e-5) and at all three seed-1 checkpoints (down to −7.7e-3), and W2_3 is negative at seed 1 update 500. The one sign disagreement over the 279 block-checkpoint pairs is W2_3 at seed 0 update 400, whose product is +2.4e-4 on discovery and −5.4e-4 held out, against 0.041 for the nominee.

The finite-difference responses match the gradient products to between 1e-13 and 8e-11 relative at every α. That only checks the implementation: D is exactly linear in each single block, so the check can't detect a badly chosen step.

**Step 4: the pulse doesn't make selective copying arrive earlier.** From each branch checkpoint, ordinary training, the nominated pulse plus training and the control pulse plus training ran to update 4,000. They used three minibatch streams shared across arms, with the Adam state carried over unchanged. Both pulses have the same update norm, sized so the nominated one raises discovery C by 0.25 to first order. Gaps are the arm's held-out D minus ordinary D on the same stream, as the median over the three streams:

| seed | update | nominated jump | gap at +500 | gap at +1000 | control jump | control gap at +1000 | crossing shift, nominated (grid steps) | crossing shift, control |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 400 | +0.0043 | +0.024 | −0.010 | −0.0001 | −0.024 | 0, 0, 0 | −1, 0, 0 |
| 0 | 800 | +0.040 | −0.012 | −0.028 | +0.0003 | +0.002 | 0, 0, 0 | 0, 0, 0 |
| 0 | 1000 | +0.053 | −0.012 | −0.016 | +0.0013 | +0.005 | 0, 0, 0 | 0, 0, 0 |
| 1 | 500 | +0.0071 | +0.020 | −0.021 | −0.0001 | −0.009 | 0, 0, 0 | 0, 0, 0 |
| 1 | 800 | +0.037 | −0.017 | −0.023 | −0.0002 | +0.002 | 0, 0, 0 | 0, 0, 0 |
| 1 | 900 | +0.048 | −0.016 | −0.019 | −0.0003 | +0.004 | 0, 0, 0 | 0, 0, 0 |
| 2 | 500 | +0.0049 | +0.033 | −0.003 | +0.0000 | −0.020 | 0, 0, 0 | 0, 0, 0 |
| 2 | 900 (A_15) | +0.036 | +0.013 | +0.015 | +0.0032 | −0.000 | 0, 0, 0 | 0, 0, 0 |
| 2 | 1000 (A_15) | +0.046 | +0.009 | +0.009 | +0.0046 | +0.001 | 0, 0, 0 | 0, 0, 0 |

**Figure 6b** ([PDF](figures/fig6_seq_step4.pdf), ![](figures/fig6_seq_step4.png)). Held-out D of each pulsed arm minus ordinary training on the same stream, against updates after the pulse, with one line per stream.

There are two patterns:
- **Plateau checkpoints.** The root-C gain grows for a while, to 3 to 7 times its jump at +500, then disappears or reverses by +1000.
- **Later checkpoints.** The root-C gain is gone within about 50 updates and negative by +500.

After a root pulse, D falls 0.02 to 0.03 below ordinary training around 1,000 updates later and recovers by about +2,500 (Figure 6b), and the plateau controls dip by a similar amount. The one partly persistent gain is seed 2's blank-leaf pulse, which keeps 20% to 40% of its jump at +1000. All of these gaps are below 0.035, under 3% of D*. Every one of the 54 pulsed runs crossed D*, so nothing is censored. On the 50-update grid the crossing moved by zero steps in all 27 nominated pairs. Among the 27 control pairs, 26 didn't move and one crossed a step later. Interpolated shifts are a few updates either way, and are in `seq/RESULTS.md`.

The paired branches train with Adam, as the original run did, and Adam normalizes each coordinate's step, which cancels the mechanism the theory relies on: a larger shared gain speeding the private factors' growth. So the step-4 null is a weaker test of the three-core theory than the step-3 agreement, and it says nothing about gradient flow. It does answer the brief's empirical question for this model and optimizer. A block nominated by its gradient product predicts the held-out response at that checkpoint. It doesn't predict later learning.

## What was checked, and what wasn't

All forecasts were computed from weights and committed before the training or intervention they forecast. No strength, switch time or tolerance was adjusted after seeing training output, and no prediction failed. The checkpoint times for Experiment 4 and the step sizes are the brief's. The exact study has no sampling uncertainty and no seeds apart from the five dense random weight draws in Experiments 1 and 4, so the spread over seeds is not a meaningful quantity here.

Experiments 1 to 5 test the exact three-core model, which the derivation describes completely. Their agreement shows that the theory, the forecasts and the raw-prompt implementation are mutually consistent, and that the factor weights determine future learning in a way the outputs don't. They say nothing about whether a learned sequence model has a block that plays the role of u.

In Experiment 6 the nomination rule, the control rule, the threshold, the branch-point rule and the held-out summaries were fixed before any outcome. The only change made after launch was to `seq/checks.py`, before seeds 1 and 2 were regenerated. Its bit-for-bit comparison with the coordinator's seed-0 log failed on the worker CPUs, by a relative 7e-7 (float32 rounding on different hardware), so off the coordinator it now uses a 1e-5 tolerance. That change is recorded in both worker definitions. The sequence results come from n = 3 seeds of one model and one probe distance, with Adam as the optimizer.

Several things were not tested:
- whether gradient flow or SGD would make the pulse persist;
- whether other source distances or widths behave the same way;
- whether a transformer's value-writing blocks would.

The nominated root is shared by every path in the tree, so it is the TreeTN's nearest analogue of the shared value encoder u. That reading was not preregistered and should be treated as an interpretation.

Spend for the whole brief was about $4.28 by orch's estimate: two H100 pods for about 30 minutes each, used as CPU machines. Experiments 1-5 and seed 0 cost nothing.
