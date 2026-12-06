# From the TTN growth law to attention

<!-- ANSWER: filled in once stage 4a is decided -->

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
