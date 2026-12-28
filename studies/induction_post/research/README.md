# Coupled features and induction | coding-agent handoff

**Next question.** Can restoring the final attention head's matching gain after an early copy-gradient intervention rescue the time to selective copying?

Start with the [research memo](induction-dynamics.pdf), especially pp. 10–16. The [technical appendix](proofs.pdf) gives the derivations. The [LessWrong draft](lesswrong-draft.pdf) is the proposed narrative for Aniket and Zach. These documents describe [the December 22 snapshot](https://github.com/aniket-desh/coupled-tensor-networks/tree/9baf6cdfbe21bd7a835c9a782f14c5efe4e5e4fe) and additional exploratory work. The original [post notes](../README.md) remain intact.

## What is established

- In the aligned tree, the shared value factor lets copying speed up learning which value to select. The exact comparison concerns relative selectivity. An increase in the raw selective coefficient alone can be misleading.
- In the constrained softmax model, an initially zero lag bias gives a reciprocal waiting time in the small private scale. A fixed nonzero bias gives a logarithmic waiting time under the initial conditions in appendix 4. These asymptotic results apply to the specified population flows.
- In the two-block attention + MLP pilot, suppressing the early final V/O copy gradient delayed selection in 16/16 seed pairs. The median delay was 157.3 updates against ordinary training and 150.7 against the matched control. After restarting AdamW in all arms, the corresponding delays were 104.1 and 98.8. On the mixed task the median delay against control was 114.7 updates on 16 fresh seeds.
- The transformer experiments support a directional effect. They leave open both gain mediation and a quantitative timing law. The archived attention-only forecast lost to the development-set constant. Keep this negative result visible.

## Where to start in the repository

| Source | Use |
|---|---|
| [Three-core cell](../../induction_dynamics/model.py) and [sequence follow-up](../../induction_dynamics/followup/README.md) | Check the observable and the local-pulse null |
| [Function-preserving clones](../../induction_clones/README.md) | Understand why an exact initial slope can miss the later crossing |
| [Attention-only study](../../induction_attention/copy_transfer/README.md) | Original causal intervention and timing forecast |
| [Copy ablation](../../induction_attention/copy_transfer.py) and [forecast](../../induction_attention/copy_forecast.py) | Reuse the balanced-bank construction and audit the gain definition |
| [Routing plan](route-plan.md), [copy intervention plan](transfer-plan.md), [mixed task plan](mixed-plan.md) | Historical protocols for the additional exploratory MLP runs. These are completed studies, not a fresh preregistration. |

The three plan files refer to script names in the separate December 22 research archive. This directory is a documentation handoff. The older repository attention-only model and the new MLP pilot have different architectures and timing conventions.

## Suggested first experiment

1. **Reproduce the baseline.** Use the matched-set task on memo p. 11 and the [transfer plan](transfer-plan.md). Start with a small development check on previously used seeds. Save both models immediately after update 25 and the exact minibatch stream for continuation. Confirm that the subtraction, ordinary and sham arms agree before the first update.
2. **Define gain precisely.** For the final score form M = W_Q W_Kᵀ / √d_head in row-vector convention, the previous study uses g = σ_max(∂D/∂M) / √d_head. Check the transpose and scaling for the new implementation. Verify the derivative by finite differences and test bank-to-bank stability before attempting to restore it.
3. **Separate a block swap from a gain rescue.** Try both directions of a full final V/O transplant. Separately find a minimum-distance V/O change restoring ordinary g in the subtraction model while keeping its own C, D and output RMS fixed within predeclared tolerances. Use independent calibration and evaluation banks. Include an equal-distance control satisfying the behavioral constraints. Report infeasible edits and achieved residuals.
4. **Continue matched runs.** Reset optimizer state in every arm at the fork. Keep an unedited reset baseline. Compare the time to D = .05 and .25, training and probe loss, and the source-specific patch response. The original control matched pre-Adam gradient norm. For the weight edit match actual parameter displacement.
5. **Decide what would count as success before fresh seeds.** The primary contrast is the paired delay recovered by gain restoration versus the equal-distance control. Check whether the learned route also stayed the same. If the full transplant works and scalar restoration fails, investigate the residual covariance term on memo p. 10. A change in route complicates a within-circuit explanation.

### Reproduction details for the MLP pilot

The sequence has two four-token blocks, two blanks distributed across the three gaps, and a final query. Draw three distinct identities from 12. Each block contains all three in random order subject to distinct adjacent keys, followed by an independent signed value. The query equals one of the two adjacent keys. The mixed variant exchanges only those keys on 25% of examples and recomputes the target. Include both query choices, both assignments of key identity to source and all four value combinations in each balanced probe layout.

Use two pre-LN causal residual blocks, width 32, one head per block, learned absolute position embeddings, learned relative logit biases and width-64 GELU MLPs. Use scalar output on the final token, half-MSE, batch 96 and AdamW with learning rate .003 and no weight decay. The first block's initial lag-one bias is +.5 in the timing study. For the original transfer seeds 301–316, use training generator seed + 800. The intervention, timing and final banks use seeds 5105, 5403 and 5404 and 32, 32 and 128 layouts respectively.

On a balanced bank with signed values, let X = v₁ + v₂, Z = v_match − v_other and F be the scalar model output. Compute C = mean(X F) / 2 and D = mean(Z F) / 2. For updates 0–24 add (1 − 2C) ∇C to the ordinary loss gradient on final V/O alone before AdamW. This removes the copy descent contribution. Measure first crossings every five updates by linear interpolation. Keep all seeds and mark non-crossings as censored.

Follow the repository's [experiment rules](../../../EXPERIMENT_RULES.md). Keep new experiments and regenerated results separate from this historical handoff. The next priorities after the rescue are a prospective timing forecast against the constant baseline and a three-block architecture check, described on memo p. 16.
