# When does a tree tensor network learn induction?

**Coding-agent handoff · theory, numerical forecasts, and six experiments**

The teacher asks a model to use an earlier value only when its predecessor matches the current query. Two orthogonal functions of the prompt share the same trainable value feature. An update that rewards unconditional copying can therefore accelerate the acquisition of selective copying. The stronger prediction is prospective: two models that give identical answers on **every** prompt can acquire induction at different rates, and the parameter values predict the difference.

The unit of time throughout is Euclidean gradient-flow time, $t=\eta\,\mathrm{steps}$ for a gradient-descent comparison. Tables give continuous-time predictions unless a step size is stated. The experiments are ordered so that Experiments 1–4 can be completed on CPU before moving to multi-source or sequence tasks.

## Repository starting point

Reference revision: [aniket-desh/coupled-tensor-networks at e802c31c90b8053e37f8c9ac387ee137576b90e1](https://github.com/aniket-desh/coupled-tensor-networks/tree/e802c31c90b8053e37f8c9ac387ee137576b90e1). Record the revision actually used. These links are pinned to the implementation used to prepare the brief.

| File | What to reuse |
|---|---|
| [studies/shared_feature/model.py](https://github.com/aniket-desh/coupled-tensor-networks/blob/e802c31/studies/shared_feature/model.py) | `SHARED`, `CONTROL`, `TARGET`, `flow`, `K_matrix`, `solve_reduced`. The ten-parameter shared model and twelve-parameter unshared model already exist. |
| [studies/shared_feature/checks.py](https://github.com/aniket-desh/coupled-tensor-networks/blob/e802c31/studies/shared_feature/checks.py) | Finite differences, full and reduced flow, cross-mode gradient products, and scale invariance. Build new checks around the raw-prompt interface. |
| [ctn/network.py](https://github.com/aniket-desh/coupled-tensor-networks/blob/e802c31/ctn/network.py) | `pack`, `unpack`, `tensor`, `coeffs`, `loss`, `grad`. The existing `grad_batch` supervises a vector output. The new training check should explicitly contract with the query and differentiate a scalar loss. |
| [ctn/integrate.py](https://github.com/aniket-desh/coupled-tensor-networks/blob/e802c31/ctn/integrate.py) and [ctn/measure.py](https://github.com/aniket-desh/coupled-tensor-networks/blob/e802c31/ctn/measure.py) | Dense-output ODE integration, first upward threshold crossings and time-series measurements. |
| [studies/lang/lang-induction](https://github.com/aniket-desh/coupled-tensor-networks/tree/e802c31/studies/lang/lang-induction) | Existing multi-match and retrieval study, positional controls, width experiments and staging results. Start here for Experiment 6. |
| [EXPERIMENT_RULES.md](https://github.com/aniket-desh/coupled-tensor-networks/blob/e802c31/EXPERIMENT_RULES.md) | Paired comparisons, step-to-time conventions, seed reporting, censoring and saved outputs. |

Suggested location for the new study: `studies/induction_dynamics/`. The repo usually normalizes the first target strength to one. For the reference numbers in this brief, pass `s = np.array([0.5, 0.5])` explicitly. `S(1)` constructs $(1,1)$. Also, `c0_balanced(delta)` gives equal private seeds; Experiment 2 requires two different seeds. Document these choices in the new study.

## Part I. Derivation

### 1. Input, label and the behavior being measured

A training example contains three positions: an earlier key $k$, its immediately following value $v$, and a later query $q$. Independently draw $k,v,q$ uniformly from $\{-1,+1\}$. The two possible values can stand for candidate next tokens $B$ and $E$. The scalar target is the signed evidence contributed by this particular source:

$$
y(k,v,q)=v\,\mathbf 1\{k=q\}.
$$

For example, an earlier pair $AB$ supplies a vote for $B$ when the query is $A$, and zero evidence when the query is $D$. The assignment of tokens to the three positions is given. Section 8 adds a second candidate source so that the model must select the correct one.

Since $qk=+1$ on a match and $-1$ on a mismatch,

$$
\mathbf 1\{k=q\}=\frac{1+qk}{2},\qquad
y=\frac12v+\frac12qkv.
$$

Write $\psi_C=v$ for the unconditional-copy function and $\psi_D=qkv$ for the match-dependent correction. Their squared norms are both one because each sign squares to one. Their inner product is
$\mathbb E[\psi_C\psi_D]=\mathbb E[qkv^2]=\mathbb E[q]\mathbb E[k]=0$.
An aligned student predicts $f=Cv+Dqkv$, with target $s_C=s_D=1/2$.

| Key–query relation | Model output | Output at the target |
|---|---|---|
| Match | $(C+D)v$ | $v$ |
| Mismatch | $(C-D)v$ | $0$ |

Both terms carry the same source value. On a mismatch the second cancels the first. On a match it reinforces it. Throughout, $D$ denotes the coefficient called $c_I$ in the earlier theory, and $I$ denotes the observable induction contrast $4D$.

### 2. Embed the task in the existing three-core TTN

Use the repository basis $x_v=(v,1)^\top$, $x_k=(1,k)^\top$, and $x_q=(1,q)^\top$. The value is in coordinate zero, matching the repo's $g=(1,0)^\top$. If reproducing the alternative convention $x_v=(1,v)^\top$, swap the value coordinates of $u$ and the teacher as well. Keep the key and query embeddings in the order shown.

Let $u\in\mathbb R^2$, $R,B\in\mathbb R^{2\times2}$. The left bond has dimension one and the right bond has dimension two. The root's old output is read by the query:

$$
f_\theta(k,v,q)
=(u^\top x_v)\,x_q^\top R B x_k
=\sum_{o,i,j,\beta}x_{q,o}\,R_{o\beta}\,u_i\,B_{\beta j}\,x_{v,i}\,x_{k,j}.
$$

```mermaid
flowchart TD
    Q(["query x_q"]) ---|"2"| R(["root R"])
    R ---|"1"| U(["value encoder u"])
    R ---|"2"| B(["key encoder B"])
    U ---|"2"| V(["value x_v"])
    B ---|"2"| K(["earlier key x_k"])
    classDef core fill:#e5def5,stroke:#252525,color:#151515
    classDef input fill:#dceee7,stroke:#252525,color:#151515
    class R,U,B core
    class Q,V,K input
```

Write $M=RB$, $S=\operatorname{diag}(s_C,s_D)$, and $T_{oij}=u_i M_{oj}$. The teacher tensor is $T^\star_{oij}=g_i S_{oj}$. Contracting $T^\star$ yields precisely $s_C v+s_D qkv$. The model sees the tokens separately and learns the coefficients multiplying their products.

### 3. Why training on scalar labels gives the original tensor flow

For each $(o,i,j)$ define $\Phi_{oij}=x_{q,o}x_{v,i}x_{k,j}$. Each embedding has second moment equal to the identity; for example $\mathbb E[x_vx_v^\top]$ has diagonal entries $\mathbb E[v^2]=1$ and $1$, and off-diagonal entries $\mathbb E[v]=0$. Independence across the three positions therefore gives

$$
\mathbb E[\Phi_{oij}\Phi_{o'i'j'}]
=\delta_{oo'}\delta_{ii'}\delta_{jj'}.
$$

Put $H=T-T^\star$. Expand the square before taking the expectation:

$$
\begin{aligned}
2\mathcal L
&=\mathbb E[(f-y)^2]\\
&=\sum_{oij,o'i'j'}H_{oij}H_{o'i'j'}\mathbb E[\Phi_{oij}\Phi_{o'i'j'}]\\
&=\sum_{oij}H_{oij}^2
=\sum_{oij}(u_iM_{oj}-g_iS_{oj})^2\\
&=\|u\|^2\|M\|_F^2-2(g^\top u)\langle S,M\rangle_F+\|S\|_F^2.
\end{aligned}
$$

The last equality uses $\|g\|=1$. This identity holds for arbitrary dense parameters on the exact eight-prompt distribution. Let $G=-\nabla_M\mathcal L$. Differentiating the last line gives

$$
\dot u_i=g_i\langle S,M\rangle_F-u_i\|M\|_F^2,\qquad
G=(g^\top u)S-\|u\|^2M.
$$

Since $M_{oj}=\sum_\beta R_{o\beta}B_{\beta j}$,

$$
\dot R_{o\beta}=\sum_jG_{oj}B_{\beta j},\qquad
\dot B_{\beta j}=\sum_oR_{o\beta}G_{oj}.
$$

Thus $\dot R=GB^\top$ and $\dot B=R^\top G$. The raw-prompt implementation and these equations provide two independently implementable routes to the same trajectory.

### 4. Aligned factors, sharing and the closed two-coefficient dynamics

Initialize $u=ag$, $R=\operatorname{diag}(r_C,r_D)$ and $B=\operatorname{diag}(b_C,b_D)$. The orthogonal component of $\dot u$ vanishes and $G,\dot R,\dot B$ are diagonal, so training preserves this sector. The forward pass is

$$
u^\top x_v=av,\quad RBx_k=(r_Cb_C,\,r_Db_Dk)^\top,\quad
f=ar_Cb_Cv+ar_Db_Dqkv.
$$

For $m\in\{C,D\}$ let $c_m=ar_mb_m$, so $c_C=C,\ c_D=D$, and $e_m=s_m-c_m$. Orthogonality gives $\mathcal L=(e_C^2+e_D^2)/2$. The derivative of $-\mathcal L$ with respect to a parameter is $\sum_m e_m\partial_\theta c_m$. Differentiating each product gives

$$
\dot a=r_Cb_Ce_C+r_Db_De_D,\qquad
\dot r_m=a b_m e_m,\qquad
\dot b_m=a r_m e_m .
$$

Differentiating $D=ar_Db_D$ isolates the effect of copy training:

$$
\begin{aligned}
\dot D
&=\dot a\,r_Db_D+a\dot r_D b_D+ar_D\dot b_D\\
&=r_Cb_Cr_Db_D\, e_C+
  [(r_Db_D)^2+a^2(r_D^2+b_D^2)]e_D.
\end{aligned}
$$

While copying is underfit and the factors are positive, its residual directly increases $\dot D$. Once $e_C=0$, a large value gain $a$ learned earlier still increases the term multiplying $e_D$. A brief pulse tests the first effect; resuming from a copy-trained checkpoint tests the second.

The factor flow implies two balance identities:

$$
\frac{d}{dt}(r_m^2-b_m^2)=2r_mab_me_m-2b_mar_me_m=0,
$$
$$
\frac{d}{dt}\left(a^2-\sum_m r_m^2\right)
=2a\sum_m r_mb_me_m-\sum_m2r_mab_me_m=0.
$$

On the positive branch with zero balance constants, $r_m=b_m$, $a^2=\sum_m r_m^2$, and $C+D=a^3$. Then $r_mb_m=c_m/a$ and $a^2(r_m^2+b_m^2)=2ac_m$. Substitution into the product rule gives

$$
\dot c_m=2ac_me_m+\frac{c_m}{a^2}\sum_n c_n e_n,\qquad
\dot{\mathbf c}=\left[2a\,\mathrm{diag}(\mathbf c)+\frac{\mathbf c\mathbf c^\top}{a^2}\right](\mathbf s-\mathbf c),
\quad a=(C+D)^{1/3}.
$$

This is the repo's `K_matrix`. The off-diagonal term $CD/a^2$ comes from the shared $a$. The reduced solver applies on this balanced branch. The factor equations continue to apply with nonzero balance constants, and a blocked-gradient run requires its explicitly modified update.

### 5. Read both modes from model outputs

For each match condition $g=qk=\pm1$, compute

$$
\Delta_g=\frac12\sum_{q=\pm1}
[f(k=gq,v=+1,q)-f(k=gq,v=-1,q)].
$$

For an aligned student, $\Delta_+=2(C+D)$ and $\Delta_-=2(C-D)$. Taking the sum and difference gives

$$
C=\frac{\Delta_++\Delta_-}{4}=\mathbb E[v f],\qquad
D=\frac{\Delta_+-\Delta_-}{4}=\mathbb E[qkv f],\qquad
I=\Delta_+-\Delta_-=4D.
$$

The projection identities on the right hold for **any** scalar predictor on the balanced eight prompts. To see the factors of four, condition the uniform expectation on $g,q$. Averaging over $v$ contributes half the swap difference, and averaging over $g$ contributes another half. $qkv=g v$ gives the difference of the two conditions; $v$ alone gives their sum. Averaging both query signs removes components that depend on one particular key identity. A fully learned teacher has $C=D=0.5$, $\Delta_+=2$, $\Delta_-=0$, and $I=2$. Define the **copy half-time** as the first upward crossing of $C=0.25$, and the **induction half-time** as the first upward crossing of $I=1$ (equivalently $D=0.25$).

### 6. Local onset, symmetry and a behavior-preserving intervention

At the balanced copy-only stationary point $D=0$, $r_D=b_D=0$, and $a=r_C=b_C=a_*=s_C^{1/3}$. Give the dormant factors a small positive seed. To first order, $e_D=s_D$, and

$$
\frac{d}{dt}\begin{pmatrix}r_D\\b_D\end{pmatrix}
=a_*s_D\begin{pmatrix}0&1\\1&0\end{pmatrix}
\begin{pmatrix}r_D\\b_D\end{pmatrix}.
$$

The growing eigenvector $(1,1)$ has eigenvalue $a_*s_D$. Since $D=ar_Db_D$, the local coefficient and behavioral log-slope is $d\log I/dt\simeq2a_*s_D$. For $s_C=s_D=0.5$, it approaches $2^{-1/3}=0.793700526$. An exactly zero private seed stays zero. By comparison, for an independent balanced three-factor path $c=w^3$, $\dot w=(s-w^3)w^2$ and $\dot c=3(s-c)c^{4/3}$. Its cold-start log-slope vanishes as $c\to0$.

The teacher gives both modes equal strengths. If their private seeds coincide and the training distribution is balanced, exchanging $C,D$ leaves the flow and initialization unchanged. Uniqueness gives $C(t)=D(t)$ and $\Delta_-(t)=0$ for all $t$. A copy-first transient requires a source of asymmetry. Experiments 2 and 5 introduce one through initialization and through data, respectively.

For a checkpoint with $C=s_C$ and a small positive $D=d$, choose balanced factors explicitly:

$$
a=(s_C+d)^{1/3},\quad r_C=b_C=\sqrt{s_C/a},\quad r_D=b_D=\sqrt{d/a}.
$$

Clone it by setting $u'=\gamma u$, $R'=R/\sqrt{\gamma}$, and $B'=B/\sqrt{\gamma}$. The product of the three rescaling factors is one, preserving every prediction. All clones retain $r'_m=b'_m$, while the balance between $a'$ and the private factors changes. Because $e_C=0$ at the branching instant, $\dot a'=r_D'^2e_D$ and $\dot r_D'/r_D'=a'e_D$. Consequently the **exact initial** log-slope is

$$
\left.\frac{d\log I}{dt}\right|_0
=\frac{\dot a'}{a'}+2\frac{\dot r_D'}{r_D'}
=(s_D-d)\left[\frac{d}{\gamma^2a^2}+2\gamma a\right]
\ \longrightarrow\ 2\gamma s_C^{1/3}s_D\quad(d\to0).
$$

This yields an observable forecast from internal weights even when every baseline behavioral measurement is identical. The limit describes the initial local slope. Use the full factor flow to predict a later threshold crossing.

### 7. Causal localization at a single checkpoint

Add a small reward for copying to the objective, $\mathcal L_\lambda=\mathcal L-\lambda C$. At identical initial weights,

$$
\dot\theta_\lambda-\dot\theta_0=\lambda\nabla_\theta C,\qquad
\dot I_\lambda-\dot I_0=4\lambda\langle\nabla_\theta D,\nabla_\theta C\rangle.
$$

For an aligned shared TTN, the private factors for the two modes are disjoint and $\partial_a C=r_Cb_C$, $\partial_a D=r_Db_D$. The response is therefore $4\lambda r_Cb_Cr_Db_D$. For dense weights in the repository basis, the output projections give $C=(g^\top u)M_{00}$ and $D=(g^\top u)M_{11}$. The derivatives of $M_{00}$ and $M_{11}$ occupy different rows of $R$ and different columns of $B$. Only the shared $u$ contributes to their gradient dot product, giving $M_{00}M_{11}$ exactly. Its sign can change with the parameters. In the unshared model the two projections also use separate rows of the value encoder, giving zero cross-mode dot product.

For block $b$, directly test the behavioral response by evaluating

$$
J_b(h)=\frac{I(\theta+h\,\nabla_b C)-I(\theta-h\,\nabla_b C)}{2h}
\ \longrightarrow\ 4\langle\nabla_b D,\nabla_b C\rangle .
$$

Here $\nabla_b C$ is evaluated once at the original checkpoint and extended by zeros on all other parameters. A prospective test predicts which block will matter on a separate bank of prompts; an on-prompt finite difference checks the implementation and the local identity.

### 8. Two-source retrieval and a data-driven copy head start

Draw keys $(k,-k)$, query $q$, and values $(v_1,v_2)$. Exactly one key matches. The target is the corresponding value. Apply the same three-core cell to both sources **with tied weights** and sum the votes:

$$
\begin{aligned}
F &=f(k,v_1,q)+f(-k,v_2,q)\\
&=C(v_1+v_2)+Dqk(v_1-v_2)=CX+DZ,\\
X&=v_1+v_2,\qquad Z=qk(v_1-v_2).
\end{aligned}
$$

At $C=D=1/2$, $q=k$ gives $F=v_1$ and $q=-k$ gives $F=v_2$. For independent uniform values, $\mathbb E[X^2]=\mathbb E[Z^2]=2$ and $XZ=qk(v_1^2-v_2^2)=0$ for every example. Thus $\tfrac12\mathbb E[(F-y)^2]=e_C^2+e_D^2=2\mathcal L_{\rm single}$ on the aligned sector. Every factor update doubles and $\mathbf c_{\rm two}(t)=\mathbf c_{\rm single}(2t)$. This factor of two uses a summed output, tied weights, one loss per example and an average over examples.

More generally, sample $v_1$ uniformly and choose $v_2=v_1$ with probability $p$ and $v_2=-v_1$ otherwise, independently of $k,q$. When the sources agree, $X^2=4$ and $Z^2=0$. On conflicts, $X^2=0$ and $Z^2=4$. Hence

$$
\mathcal L_p=2p e_C^2+2(1-p)e_D^2.
$$

Use the same factor equations with $e_C$ replaced by $4p e_C$ and $e_D$ by $4(1-p)e_D$. This both derives the two-source training clock and permits forecasts for a curriculum with a known switch time. At $p=0$ there is no direct copy residual in the updates; at $p=1$ there is no direct induction residual. A seeded, unsupervised coefficient can still change through the shared $a$. On the common independent-value probe, recover $C=\mathbb E[XF]/2$, $D=\mathbb E[ZF]/2$; use this same probe at every training $p$.

## Part II. Experiments and numerical predictions

### Experiment 1. Validate the raw-prompt measurement

1. Run `python -m studies.shared_feature.checks` from the repo root. Implement a separate explicit scalar forward pass using three core tensors and the raw tokens. A short Torch/autograd implementation in float64 suffices. Trainable entries include all ten dense parameters.
2. For ordinary-scale dense random parameters, enumerate all eight prompts. Compare scalar half-MSE, its gradient, and the two output-derived projections against `SHARED.loss`, `SHARED.grad` and `SHARED.coeffs`. Compute the raw gradient through the prompt forward pass. Check matrix flattening by using the repo's `pack`/`unpack`. Report maximum discrepancies across fixed seeds; $10^{-10}$ absolute is suitable at ordinary scales.
3. Test the known teacher and zero predictor; verify $I=2$ and $I=0$, respectively. Cover the source swap orientation and both query signs. On an asymmetric aligned state, confirm $C,D$ are distinct and that reversing value-label conventions consistently preserves the predicted correspondence.
4. Record the complete truth table and one independent finite-difference gradient check. These are correctness checks; the exact eight-prompt population has no sampling uncertainty.

### Experiment 2. Forecast the complete trajectory and block the shared copy update

Use $s_C=s_D=0.5$, $r_C=b_C=0.05$, $r_D=b_D=0.001$, and $a=\sqrt{0.05^2+0.001^2}$. Make separate copies of these initial weights. Save ODE predictions and interpolated threshold crossings before training the raw model. Use a horizon of at least $t=200$.

| Arm | Initialization or update | ODE copy half-time | ODE induction half-time |
|---|---|---:|---:|
| Shared, ordinary flow | As above | 37.84444 | 47.43825 |
| Shared, blocked copy gradient into $u$ | Same initial weights; leave the private updates unchanged | 148.89164 | 182.06664 |
| Unshared control | Clone the shared $u$ into both private value encoders; keep the same $R,B$ | 37.84984 | 182.06664 |
| Shared, symmetric private seeds | Use $r_C=b_C=r_D=b_D=\sqrt{(0.05^2+0.001^2)/2}$, preserving the initial $a$ | Equal to induction half-time | Equal to copy half-time |

In the blocked arm, use $\dot u_{\rm blocked}=\dot u_{\rm ordinary}-e_C\nabla_u C$. In an optimizer using loss gradients, the equivalent operation is to **add** $e_C\nabla_u C$ to `u.grad` before the GD step. Check the update at a checkpoint against the factor equation $\dot a=r_Db_De_D$. Freezing all of $u$ would also remove the induction update and would answer a different question. For the unshared control, forecast the full parameters. Duplicating $u$ matches the initial predictions but does not generally balance each independent path. On this aligned initialization, the unshared induction subsystem is exactly the same as the blocked arm's induction subsystem, which explains their equal induction half-times despite different copy half-times.

The shared model predicts a transient increase in copying the **wrong** source: $\Delta_-$ peaks at **0.9844104** around **$t=42.33868$**, then tends to zero. The symmetric arm predicts $\Delta_-=0$ throughout. Plot $\Delta_+,\Delta_-,I$ and overlay independently trained points. Log the maximum mismatch effect, its time, both half-times and the full learning curves. For a smooth peak, maximize the ODE dense interpolant; report sampling resolution for a trained peak.

Train at $\eta=0.01$ and $0.005$ and compare both to the ODE. Earlier independent float64 raw-prompt GD with $\eta=0.005$ gave the following **first sampled** crossings. Interpolation between steps uses a different reporting convention.

| Arm | GD copy half-time | GD induction half-time |
|---|---:|---:|
| Shared | 37.860 | 47.460 |
| Blocked | 148.905 | 182.090 |

A useful implementation check is absolute onset error below $0.05$ time units at $\eta=0.005$ for these two runs, with finer steps approaching the ODE values. Evaluate the wrong-source peak as a separate prediction. A loss-only fit would miss it.

### Experiment 3. Forecast different futures from identical behavior

This is the primary interpretability experiment. Use the checkpoint construction in Section 6 with $C=0.5$ and two induction seeds $d=D(0)\in\{10^{-4},10^{-6}\}$. Clone using $\gamma\in\{0.5,1,2\}$. Check that the three clones for each $d$ have the same scalar output on all eight prompts to float64 precision. Reset optimizer state and use plain GD or gradient flow throughout.

| $D(0)$ | $\gamma$ | Exact initial $d\log I/dt$ | ODE time from cloning to $I=1$ |
|---:|---:|---:|---:|
| $10^{-4}$ | 0.5 | 0.397115 | 19.02813 |
| $10^{-4}$ | 1 | 0.793674 | 10.22209 |
| $10^{-4}$ | 2 | 1.587209 | 5.31547 |
| $10^{-6}$ | 0.5 | 0.396853 | 30.63023 |
| $10^{-6}$ | 1 | 0.793700 | 16.02430 |
| $10^{-6}$ | 2 | 1.587399 | 8.21693 |

Make the forecasts from the factor weights and save them before resuming raw-prompt GD. Estimate the initial slope from successively shorter early-time intervals, using $\log[I(t)/I(0)]/t$, and report the interval and step size. Compare full-trajectory forecasts with a behavioral baseline forced to issue the same forecast for all three clones at a given $d$ (use the $\gamma=1$ forecast). Agreement in slope, ordering and half-time magnitude demonstrates what the internal factorization predicts beyond complete knowledge of the current input–output function. Two non-unit $\gamma$ clones with different balance constants are intentional; feeding only $C,D$ to `solve_reduced` would predict the same trajectory three times.

### Experiment 4. Localize the copy-to-induction response

Branch from ordinary shared-run checkpoints at $t=30,38,42,47,55$. For each checkpoint obtain $C,D,I$ from the prompts. Evaluate the predicted gradient-dot-product response in Section 7 and independently apply the symmetric pulse. Try $h=10^{-2},10^{-3},10^{-4}$; report absolute errors and a step range stable above floating-point cancellation.

| Parameter block receiving the pulse | Predicted $J_b$ in the aligned model |
|---|---:|
| All shared parameters | $4r_Cb_Cr_Db_D$ |
| Value encoder $u$ only | $4r_Cb_Cr_Db_D$ |
| $R,B$ only | $0$ |
| All parameters of the structurally unshared model | $0$ |

Plot observed against predicted responses with the zero controls visible. For an additional check, test dense random shared weights using the signed prediction $4M_{00}M_{11}$. In the exact model the $u$-only response should account for the whole effect. A measurable nonzero structural-control response is a reason to inspect the probe, parameter sharing or update implementation.

### Experiment 5. Two-source retrieval and data-induced staging

**Independent-source test.** Enumerate all sixteen $(k,q,v_1,v_2)$ assignments uniformly. Use a single tied cell twice and the true label from the matching source. Reuse Experiment 2's asymmetric shared initialization. The predicted copy and induction half-times are **18.92222** and **23.71913**. Overlay the complete two-source curves with the single-source curves evaluated at $2t$. Evaluate conflicting-value accuracy or margin alongside the two projected coefficients.

**Data-driven head start.** Start each arm symmetrically with $r_C=b_C=r_D=b_D=0.01$ and $a=\sqrt 2(0.01)$. Use $p\in\{0.2,0.5,0.8\}$ from Section 8. For exact deterministic training, weight the sixteen examples by their true probabilities. A specific agreeing tuple has probability $p/8$; a specific conflicting tuple has probability $(1-p)/8$. Evaluate on the same $p=0.5$ probe in all arms.

Run each $p$ both for the entire trajectory and with a switch to $p=0.5$ at $t=40$. Preserve weights at the switch. Times in the last two columns include the initial 40 units.

| Initial $p$ | Constant-$p$ copy half-time | Constant-$p$ induction half-time | Switch-at-40 copy half-time | Switch-at-40 induction half-time |
|---:|---:|---:|---:|---:|
| 0.2 | 62.86765 | 53.05489 | 61.52234 | 60.24140 |
| 0.5 | 69.86033 | 69.86033 | 69.86033 | 69.86033 |
| 0.8 | 53.05489 | 62.86765 | 60.24140 | 61.52234 |

Use the weighted factor flow for the forecast; do not tune strengths or switch time against training outputs. Report unconditional copying, selective copying, and agreement/conflict margins separately. Although $p=0.8$ favors copying over induction *within the arm*, these numbers need not rank induction times across arms by the fraction of conflicts alone. The favored path also grows the value factor shared by its competitor.

### Experiment 6. Test transfer on an existing sequence TTN

Use the earlier [sequence study and its training setup](https://github.com/aniket-desh/coupled-tensor-networks/blob/e802c31/studies/lang/lang-induction/run.py). First inspect the available saved weights; summary curves alone cannot support checkpoint perturbations. If weights need to be regenerated, reproduce one tractable existing configuration and retain dense early checkpoints. Prefer a width/seed configuration that previously learned retrieval. Record whether checkpoints are original or regenerated.

1. Construct probe families with one designated source at a fixed distance from the final query. Swap $B\leftrightarrow E$ at the source, with its preceding key either matching or mismatching the query. Keep the other tokens fixed within each swap and counterbalance key identities, source order, and recency across families. Measure the margin $m=z_E-z_B$ at the final query. Use behavioral $C=(\Delta_++\Delta_-)/4$ and $D=(\Delta_+-\Delta_-)/4$ defined from this margin. Use a common evaluation bank across checkpoints. Its margin scale is model-dependent.
2. Before examining intervention outcomes, split prompt families into discovery and held-out banks. On discovery prompts, compute $\langle\nabla_b C,\nabla_b D\rangle$ for candidate source-side cores, query-side cores, and the root. Nominate a block and a control by a declared rule, then save the prediction of sign and ranking before the pulse.
3. Apply a small pulse restricted to each candidate block using **discovery** $\nabla_b C$ and measure the change in $D$ on **held-out** prompts. For a quantitative out-of-sample derivative check, the applicable product is $\langle\nabla_b D_{\rm held},\nabla_b C_{\rm disc}\rangle$; reserve it for analysis after nomination. Report both the raw response for a common step and a comparison with equal parameter-update norm. State the model's readout and parameterization.
4. From the same pre-intervention weights, run ordinary training, the nominated pulse plus training, and a matched control pulse plus training, with paired seeds, minibatches and optimizer state. Measure how persistent the initial change is and whether a preregistered selective-copying threshold is reached earlier. Choose the threshold from a separate reference run or fixed task criterion appropriate to this model's logit scale. Record uncrossed thresholds as censored. Report the initial change separately so a one-step jump is distinguishable from a sustained increase in growth rate.

This stage has no universal numerical forecast from the three-core solution. The empirical questions are whether block nomination generalizes to held-out prompts and whether it predicts later learning. Distributed, zero or sign-reversed transfer should be reported. The same protocol can subsequently be applied to value-writing and value-readout blocks of a transformer. A relevant reference for comparison is [Singh et al., *What needs to go right for an induction head?*, ICML 2024](https://proceedings.mlr.press/v235/singh24c.html).

## Running, reporting and completion

Two additional numerical spot checks used the ten-entry raw-prompt gradients and independent ODE event detection. The $d=10^{-6},\ \gamma=2$ clone reached $I=1$ at $t=8.216934471$, and the $p=0.8$ curriculum switched to $p=0.5$ at $t=40$ reached it at $t=61.522339862$. The sequence transfer is a proposed experiment; its outcome remains open.

- Add a study-local `checks.py`, `experiments.py` and `plot.py` following the repo layout. Suggested entry points from the repository root are `python -m studies.induction_dynamics.checks`, `python -m studies.induction_dynamics.experiments` and `python -m studies.induction_dynamics.plot`. These are intended deliverables for the coding agent. Run the existing shared-feature checks first.
- Save ODE forecasts separately from raw-prompt training data. Each record should identify the task, model or ablation, teacher, value basis, prompt probabilities, initialization or checkpoint, learning rate, solver tolerances, time convention, and first-crossing convention. Use float64 for the exact study. The tabulated continuous-time benchmarks were computed from the factor equations using high-accuracy integration; the finite-step GD figures are supplied separately for comparison.
- Plot (1) single-source copy and induction with the wrong-source peak, (2) functionally identical clones diverging from $t=0$, (3) predicted versus measured block responses, and (4) fixed-distribution and switched two-source trajectories. Include per-seed and held-out results if running the sequence transfer. Have the plotting command read saved results only.
- Write up what was predicted before training, how far each numerical result deviated, which control localized the effect, and where the model failed to transfer. Keep deterministic identities, independent raw-training checks, and evidence from new sequence runs distinct. If time is limited, prioritize Experiments 1–4; the checkpoint-clone and block-pulse tests are the central interpretability results.

