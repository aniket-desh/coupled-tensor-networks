# From the TTN growth law to attention

The TTN growth law carries over exactly to a shifted-key softmax head, but this round could not test it on an
ordinary two-layer attention-only transformer, because that model never offers the checkpoint the test needs. On
the sixteen two-source prompts all three small-seed limits reproduce (1.45054, 2.30259 and 0 in gradient-flow units
for the TTN, the factored head and the direct-score head). In the transformer pilot, the two-layer model learns
selective copying in all four runs that start from the standard initialization, but its predecessor routing grows
together with selective copying instead of before it. At every log where selective copying is still small and
growing, the routing index is at most 0.62, against 0.5 for position-blind attention and 0.8 required, and routing
reaches 0.8 only after D has passed the onset threshold. So no checkpoint qualifies, the gate fails, and stage 4b
(the prospective forecast, the weakened-matching branches and the copy-only intervention) did not run. Neither of
the brief's two questions is answered for the transformer: whether the TTN law forecasts the onset of selective
copying, and whether learning unconditional copying causes lasting acceleration. In the pilot's shifted-key
control at the smaller initialization, where routing is built in and the factors start small, the local rate
$\lambda=2g$ matches the measured growth rate of D to within a factor of about 1.4 (median ratio 0.69 to 1.01
across four runs). That observation is post hoc, on pilot seeds, and not a test.

This study covers sections 3 and 4 of the follow-up brief (`studies/induction_dynamics/followup/BRIEF.md`): the exact
bridge between the three-core TTN and a softmax head on the two-source task (stage 1), and the first prospective test
of the TTN learning law on an ordinary two-layer attention-only transformer (stage 4a, a gate, and stage 4b if the
gate passes).

## Stage 1: the TTN-to-attention bridge

**Setup.** Every model sees the sixteen two-source prompts $(k, q, v_1, v_2)\in\{\pm1\}^4$ as the raw sequence
$(k, v_1, -k, v_2, q)$, so exactly one key matches the query, and is trained on the half-MSE against the matching
value. Writing $X=v_1+v_2$ and $Z=qk(v_1-v_2)$, the label is $y=X/2+Z/2$; since $E[X^2]=E[Z^2]=2$ and $XZ=0$ on
every prompt, any model whose output is $F=CX+DZ$ has loss $e_C^2+e_D^2$ with $e=(0.5,0.5)-(C,D)$. Three models
start from identical outputs on all sixteen prompts, $C(0)=0.5$ and $D(0)=D_0$:

- the three-core TTN of the first round, tied across the two sources, at the balanced checkpoint
  $a=(0.5+D_0)^{1/3}$, $r_m=b_m$;
- a shifted-key softmax head that scores each value position by its predecessor,
  $F=a\sum_j \mathrm{softmax}_j(\beta\,q\,x_{j-1})\,x_j$ with $\beta=w_Qw_K$, $a=1$ and
  $w_Q=w_K=\sqrt{\operatorname{artanh}(2D_0)}$;
- the same head with $\beta$ trained directly, $\beta(0)=\operatorname{artanh}(2D_0)$.

On these prompts the head's output is exactly $F=\tfrac a2X+\tfrac a2\tanh(\beta)Z$, so $C=a/2$ and
$D=\tfrac a2\tanh\beta$. The forecasts integrate each model's reduced gradient flow (the TTN factor flow with
two-source residual weights $(2,2)$; for the heads, three or two scalar ODEs) and record the first time $D$ reaches
the seeded early-onset threshold $D_*=0.05$. The toy half-strength threshold $D=0.25$ is recorded separately and is
not used for the decade differences. The forecasts were committed in `1f986a5` before any gradient descent ran.

**Why the limits are what they are.** For a selective-copy coefficient of the local form $D\simeq g\,u\,w$ with
balanced small factors, the half-MSE above gives $\dot u=2e_Dg\,w$ and $\dot w=2e_Dg\,u$, so $u+w$ grows at
$2s_Dg$ and $D$ at $\lambda=4s_Dg$. The TTN has $g=a_*=0.5^{1/3}$ and $\lambda=1.5874$; the factored head has
$g=a/2=1/2$ and $\lambda=1$; the direct-score head has $D$ linear in $\beta$, so $\dot D\to a^2s_D/2=1/4$ as
$D\to0$ and the onset time depends on $D_0$ only additively. Hence $T(D_0/10)-T(D_0)\to\log(10)/\lambda$, which is
$1.45054$, $2.30259$ and $0$.

**Result.** All three limits reproduce. The table gives $T(D_0/10)-T(D_0)$ at the smallest decade,
$D_0=10^{-8}$, in gradient-flow units; "GD" is plain gradient descent on the raw prompts with the crossing
interpolated linearly between steps.

| Model | Brief's limit | ODE forecast | GD, $\eta=0.01$ | GD, $\eta=0.005$ | Richardson $2T_{\eta/2}-T_\eta$ |
|---|---:|---:|---:|---:|---:|
| Three-core TTN | 1.45054 | 1.450538 | 1.456290 | 1.453414 | 1.450538 |
| Head, $\beta=w_Qw_K$ | 2.30259 | 2.302585 | 2.308339 | 2.305462 | 2.302585 |
| Head, trained $\beta$ | 0 | $3.6\times10^{-8}$ | $3.6\times10^{-8}$ | $3.6\times10^{-8}$ | $3.6\times10^{-8}$ |

The gradient-descent offset is the expected first-order Euler bias and halves with the step: each of the two
factors grows by $(1+\eta\lambda/2)$ per step, so the decade difference is inflated by about $\eta\lambda/4$
relative, which is $+0.0058$ (TTN) and $+0.0058$ (factored head) at $\eta=0.01$, as measured. Richardson
extrapolation from the two steps recovers the ODE values to within $4\times10^{-5}$ in every absolute onset time
across $D_0=10^{-2}$ to $10^{-9}$. The largest absolute error of a single GD onset time against its forecast is
0.022 at $\eta=0.005$ (0.044 at $\eta=0.01$), and 0.023 for the half-strength crossings $D=0.25$, which occur at
2.21 to 12.36 (TTN), 3.83 to 19.95 (factored head) and 1.40 to 1.44 (direct head) over the same seeds.

![Stage 1](figures/fig1_bridge.png)

*Left: time from $D_0$ to $D_*=0.05$ (lines: ODE forecast; circles: GD at $\eta=0.005$). Right: the decade
difference against $D_0$ with the small-seed limits dotted.*

**Checks.** Raw-prompt autograd gradients match the reduced flows to $7\times10^{-12}$ (TTN, in factor coordinates)
and $2\times10^{-12}$ (heads), and central finite differences to the same order; at $t=0$ the three models' outputs
agree on all sixteen prompts to $6\times10^{-17}$ (`results/bridge/checks.json`).

**What this establishes.** The bridge is an exact calculation, not evidence about transformers: on this task the
shifted-key head with a factored score is the TTN's growth law with a different gain, and the direct-score control
shows that the logarithmic dependence on the seed comes from the factorization, not from softmax attention.

**Reproduce.** `python -m studies.induction_attention.bridge checks forecast train summary`, then
`python -m studies.induction_attention.plot bridge`. Stage 1 imports `studies/induction_dynamics/model.py` as of
`8731746` (the functions it uses, `factor_rhs`, `checkpoint_init`, `two_source`, `theta_of`, `to_torch`, were not
changed by the other session's edits).

## Stage 4a: the transformer pilot (a gate)

**Model, task and training.** The definition, committed with the code and the analysis script before the run, is
`pilot/EXPERIMENT.md` (`b3bd828`). Each sequence holds $L=12$ tokens: two key-value sources at random
non-overlapping positions, so order and lag are random, fillers everywhere else, and a final query equal to one of
the two keys. Keys come from 24 key tokens (the two keys differ), fillers from 24 filler tokens, and values from
$\{B,E\}=\{-1,+1\}$ independently per source. The label is the matching value. The scalar output is the margin
$F=z_E-z_B$ at the last position, trained on the half-MSE. With $X=v_m+v_o$ and $Z=v_m-v_o$ this is exactly the
bridge's normalization: $C=E[XF]/2$ measures unconditional copying, $D=E[ZF]/2$ measures selective copying, and the
loss is $e_C^2+e_D^2+\tfrac12E[r^2]$, so the TTN law predicts $\lambda=4s_Dg=2g$. C and D are read on families of
four prompts that share everything except the two values, so value-independent parts of $F$ cancel exactly.

| Model | What it is | Parameters |
|---|---|---:|
| attn2 | two attention-only layers on raw tokens, one head each (the model under test) | 20,480 |
| shift1 | one layer whose input at position $j$ also embeds token $j-1$ (routing supplied; positive control) | 15,552 |
| attn1 | one attention-only layer (comparator; cannot read a value's predecessor) | 12,288 |

All three use $d_{\rm model}=64$, $d_{\rm head}=32$, learned positions, causal softmax, no MLP, no LayerNorm, and
float64. Every matrix starts from $N(0,1/\text{fan-in})$, with the attention matrices multiplied by an init scale
in $\{1, 0.3\}$. Training is plain SGD at a constant learning rate in $\{0.1, 0.25\}$ (0.5 diverged in 3 of 4 seeds
in a short check) with no momentum or weight decay, on 128 fresh prompts per step, so time is $t=\text{lr}\times
\text{step}$. Training, discovery (gain estimation) and selection (readouts) prompts come from separate seeds; the
evaluation bank reserved for stage 4b was never used. The grid was pilot seeds 0 and 1 for every (model, lr, init),
24 runs, to $t=10{,}000$ for attn2 and $3{,}000$ for the others. All 24 finished; none diverged.

**What the gain estimator measures.** The matching head is the last layer's head. Its score form is
$M=W_QW_K^\top/\sqrt{d_h}$, and $G=\partial D/\partial M$ is computed by autograd at the current weights. Under
gradient flow the top singular pair of $G$ grows at $2s_D\sigma_1/\sqrt{d_h}$ per factor, so
$g=\sigma_1(G)/\sqrt{d_h}$ is the gain per unit Euclidean norm of a rank-one pair of $W_Q$, $W_K$ directions. It
agrees with the mixed second difference of D under normalized perturbations of $W_Q$ and $W_K$ along that pair to
0.3% (`results/tf_checks.json`). The routing index $\rho$ resamples either the key just before the matching value or
an earlier filler and compares the change in layer 1's output at the value position: 0.5 means position-blind
attention and 1 a pure predecessor head.

**Outcome: the gate fails.** A log is eligible only if it passes all five preregistered criteria: copying at its
plateau; routing present ($\rho\ge0.8$); D small, positive and growing ($3\,\mathrm{SE}<D\le0.01$, rising over the
last five logs); small, comparable factors with the top singular mode of $G$ carrying at least 75% of D; and a
matching-weakening intervention that preserves routing and C. No log of any run passed the first four, so the
intervention test was never reached.

| attn2 setting | Reaches $D_*=0.05$ at | $\rho\ge0.8$ at | $\rho$ when D first passes $D_*$ | D when $\rho$ first reaches 0.8 | Max $\rho$ while D is small and growing |
|---|---|---|---|---|---|
| lr 0.1, init 1 | 1200, 1180 | 1300, 1250 | 0.72, 0.70 | 0.23, 0.20 | 0.61, 0.62 |
| lr 0.25, init 1 | 1500, 1600 | 1600, 1650 | 0.72, 0.74 | 0.20, 0.16 | 0.62, 0.62 |
| lr 0.1, init 0.3 | not by 10,000 (2/2) | never | | | |
| lr 0.25, init 0.3 | not by 10,000 (2/2) | never | | | |

*Seeds 0 and 1 in each cell, times in gradient-flow units.*

The two-layer model fails for two independent reasons depending on its initialization. At the standard
initialization it learns selective copying in all four runs, reaching $D=0.25$ at $t=1290$ to $1725$, but routing
does not come first. D rises from its plateau level of about $10^{-3}$ while $\rho$ moves from 0.53 to 0.6, and
the two then grow together, so routing crosses 0.8 50 to 100 time units after D has crossed $D_*$
(lower-left panel below). There is no window in which the model has a predecessor head and still has little
selective copying, so the local form, which assumes fixed routing and a fixed gain, has nothing to apply to. At
init 0.3 the model never reaches onset within $t=10{,}000$ (4 of 4 censored, $|D|\le0.003$, $\rho$ between 0.42 and
0.51 at the end). The one-layer comparator behaves as it should, with $|D|\le4\times10^{-4}$ in all eight runs, and
the shifted-key control learns selective copying in all eight (D* at $t=210$ to 250 at init 1 and 810 to 850 at
init 0.3).

**A defect in one preregistered criterion.** The background criterion failed in every run, including the positive
control, for a reason unrelated to the model. Asking the top singular mode of $G$ to carry 75% of D assumes that one
mode dominates, but $G$'s spectrum is nearly flat (for example $\sigma_{1..4}=0.017, 0.013, 0.012, 0.011$ in
shift1 seed 0 at lr 0.1, init 0.3, at $t=320$ with $D=0.001$), so D is spread over many modes of the score form. The whole bilinear form
$D_{\rm lin}=\langle G,M\rangle$ does account for D: it is within 25% of D at 67 to 78% of the small-and-growing logs
of attn2 and 81 to 100% of those of shift1, so other channels contribute little. The fixed rules say a criterion
found to be ill-posed is reported and the pilot counts as not passed; I have not rerun the gate with a corrected
criterion. The correction would not change the verdict for attn2, because no attn2 log passes the routing criterion
while D is small (`results/pilot_posthoc.json`, column `pass_1to4_bg_lin`: 0 in all eight attn2 runs).

**Post hoc: the local rate in the pilot runs.** These numbers come from pilot seeds after the gate was decided,
and they test nothing; they say where the law looks usable. At every log with $0.001<D<0.05$ before onset I
compare the measured log-slope of D over the next five logs with $\lambda=2g$, and the forecast
$\log(D_*/D)/\lambda$ with the actual time to $D_*$.

| Runs | Median measured slope / $2g$ | Median forecast / actual time to $D_*$ |
|---|---|---|
| shift1, init 0.3 (4 runs) | 0.69 to 1.01 | 1.11 to 1.44 |
| shift1, init 1 (4 runs) | 2.0 to 2.5 | 1.7 to 2.6 |
| attn2, init 1 (4 runs) | 2.7 to 3.6 | 5.2 to 7.2 |

In the positive control with small initial factors the instantaneous rate agrees with the law, and the forecast
runs late by 10 to 45% because $g$ itself roughly triples during the approach to onset (from 0.0029 to 0.0089 in
shift1 seed 0, lr 0.1), which a constant-gain forecast ignores. With factors of order one from the start (init 1), D grows two to three times faster than $2g$;
the law assumes small, balanced factors, so it is not expected to hold there. In the two-layer
model the law underestimates the rate by about threefold and the onset time by five- to sevenfold, consistent with
routing growing alongside the score form.

![Stage 4a](figures/fig2_pilot.png)

*Top: selective copying D on the selection bank for every pilot run (solid seed 0, dashed seed 1; dotted line
$D_*=0.05$). Bottom left: routing index against D for the four attn2 runs that reach onset; the shaded band is
$D\le0.01$, where an eligible checkpoint would have to sit. Bottom middle and right (post hoc): measured growth rate
against $\lambda=2g$, and forecast against actual time to $D_*$, for shift1 (circles) and attn2 (triangles), colored
by setting.*

**Compute.** One A40 worker for 22 minutes, about $0.22 (orch estimate). On that pod, seven single-thread CPU
processes ran 314 steps/s in aggregate against 211 on the GPU, so the grid ran on its CPUs.

## Stage 4b: not run

The gate failed, so none of stage 4b's frozen protocol, held-out seeds, forecasts, branches or copy-only
intervention exists. In particular there is no evidence here, positive or negative, on the brief's second question,
whether learning unconditional copying causes lasting acceleration. The narrowest claim the results support is the
following. The TTN growth law is an exact property of the shifted-key head on the two-source prompts. In a standard
two-layer attention-only transformer on this task, trained by SGD on the same objective, predecessor routing and
selective copying are acquired together, so the law's precondition of a fixed routing circuit with a small, growing
matching signal is not met at any checkpoint. A test of the law in an ordinary transformer would need either a
model or training regime in which routing forms first, or a version of the law with routing as a third growing
factor. Both are beyond this round.

## Handoff

| Commit | What it proves |
|---|---|
| `1f986a5` | Stage 1 code, checks and ODE forecasts, committed before any GD run |
| `5a3f7ea` | Stage 1 GD, summary, figure 1 (pushed) |
| `b3bd828` | Transformer code, checks, pilot definition with eligibility criteria and the analysis script, before the pilot ran |
| `db26b9c` | Pilot logs as published by the worker |
| `c177782` | Pilot analysis, post hoc description, figure 2, this write-up |

**Reproduce.** Stage 1: `python -m studies.induction_attention.bridge checks forecast train summary` and
`python -m studies.induction_attention.plot bridge` (coordinator CPU, about 15 s of GD). Stage 4a:
`python -m studies.induction_attention.tf_checks`; `python -m studies.induction_attention.pilot timing --jobs N`;
`python -m studies.induction_attention.pilot grid --jobs N --device auto` (about 20 minutes on 7 CPU cores; the
worker definition is `pilot/EXPERIMENT.md`); `python -m studies.induction_attention.pilot export --out
studies/induction_attention/pilot/results`; then `python -m studies.induction_attention.pilot_analysis` (needs the
checkpoints under `runs/induction_attention/pilot/`, git-ignored), `python -m
studies.induction_attention.pilot_posthoc` and `python -m studies.induction_attention.plot pilot`.

**By hypothesis.**

- Bridge, small-seed limits 1.45054, 2.30259, 0: reproduced (ODE 1.450538, 2.302585, $3.6\times10^{-8}$; GD agrees
  within the first-order step bias, Richardson to $4\times10^{-5}$).
- The TTN law forecasts the onset of selective copying in a two-layer attention-only transformer, including under a
  targeted intervention: not tested; the model is ineligible (routing forms with, not before, selective copying;
  0 of 8 attn2 pilot runs have an eligible log, 4 of 8 never reach onset).
- Learning unconditional copying causes lasting acceleration: not tested (stage 4b did not run).

## Pilot 2 (after this round's verdict)

A follow-up pilot on development seeds, prompted by the theory agent's assessment of stage 4a, is written up in
`pilot2/README.md`. It asks where the excess growth of selective copying in the two-layer model comes from, and does
not change the stage 4a verdict above.
