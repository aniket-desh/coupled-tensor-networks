<!--
Draft for the training-dynamics channel; not posted. Zulip conversion: $...$ -> $$...$$ for inline math, upload
figures/fig_post.png in place of the relative image link, and replace repository paths with GitHub links at the commit
named in ../induction_post/README.md. The sequence-TTN lines use that session's final results (stage 2a at 98e714d,
stage 3 at 05c3ed6).
-->

*TL;DR: in a two-layer attention-only transformer, taking away the copy term's update to the final head's value/output
weights for 20 time units, while copying is being learned, delays induction about 1,000 time units later by a median of
527 time units on 20 fresh seeds. An equal-norm sham does nothing. That is the feature-sharing mechanism we derived for
the TTN, and it transfers. Our preregistered per-seed forecast of the delay did not beat a constant, though.*

**The mechanism.** In the three-core TTN the copy and induction coefficients share a value gain, $C = a\,r_C b_C$ and
$D = a\,r_D b_D$. The copy gradient grows $a$, and the induction factors grow at a rate proportional to $a$, so learning
to copy speeds up induction. Blocking only the copy gradient into $a$ moves the induction half-time from 47.44 to 182.07.
Three function-matched clones give identical outputs on every prompt, yet their weights predict induction at 5.3, 10.2
and 19.0, and gradient descent lands within 0.05% of each (panel a).

**The transformer test.** On a balanced bank the half-MSE splits exactly as
$L = (C-\tfrac12)^2 + (D-\tfrac12)^2 + L_{\rm res}$, so the copy term's share of the update to a parameter group $b$ is
$u_{C,b} = 2(\tfrac12 - C)\nabla_b C$. We forked each run at the point where $C$ is half learned ($t \approx 3$, onset
is at $t \approx 1000$) into three arms with identical minibatches: ordinary SGD; $u_{C,b}$ subtracted from the final
head's $W_V, W_O$ for 20 time units; and a sham of equal norm in the same weights, orthogonal to $\nabla C$ and
$\nabla D$.

![post figure](figures/fig_post.png)

- **a.** TTN clones with one function and three futures: exact forecasts (lines) against GD on raw prompts (circles).
- **b.** The bridge reproduces the TTN, factored-head and direct-score delays 1.45054, 2.30259 and 0 exactly. The
  ordinary transformer grows $D$ 2.8-4.0 times faster than its fixed-gain law $\lambda = 2g$.
- **c.** Preregistered forecast against observed paired delay on fresh seeds 200-219, with seed 200's trajectories on
  the right.

Numbers:
- The copy-removed arm reached onset 276-947 time units late (median 527, all 20 seeds, none censored). Shams moved
  onset by at most 33.
- The induction head's gain ended the window 28-56% below the ordinary arm's and stayed there until onset. That is the
  TTN's shared-gain picture: once $C \approx \tfrac12$, nothing puts the copy feature back into those weights.
- Given that measured deficit $\delta$, the rule $R = (1-\delta)^{-0.665}$ (exponent fitted on development seeds; the
  TTN has 1) puts all 20 fresh ratios within 0.15. That check is post hoc.
- In the sequence TTN, the nominated pulse still shifts the crossing by about nothing: -1.96 updates [-8.1, 4.2] on
  seeds 0-2 and -1.24 [-5.2, 2.7] on seeds 3-7, located to the single update (positive would be earlier). Swapping Adam
  for SGD doesn't change that at the rise checkpoint (-0.1 [-0.4, 0.1]) and is too noisy to call at the plateau. A pulse
  four times larger, or the same total spread over 200 updates, delays the plateau crossing by 35 and 31 updates.

**Caveats.** The registered layer-1 freeze missed: we predicted $R = 1.303$ and observed 1.48, with 2 of 10 seeds in
tolerance. For the copy test, the forecast computed from each seed's checkpoint with three development-calibrated
constants beat zero-delay and fixed-geometry gradient-overlap forecasts (median error 227 against 527 and 548). It lost
to simply predicting the development median effect for every seed (96), and it had 13 of 20 seeds within 40% where we
required 14. The step that failed is predicting each seed's gain deficit from its checkpoint ($r = 0.27$). One model,
one task, one nominated group.

So far, from early weights we can predict a gradient response exactly in the TTN but only on average in the
transformer: the per-seed gain deficit missed, at $r = 0.27$. We predicted an intervention's lasting delay at the
population level, where the fresh-seed ratio of 1.44 matched development's 1.45 and the forecast beat the no-effect
baselines by 300 time units, but not seed by seed, where it lost to a constant by 130. We did not predict absolute onset
from early weights any better than the population median (errors 138 and 143).
