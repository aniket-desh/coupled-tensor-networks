# Pilot 2: where the excess growth of selective copying comes from

Both criticisms of pilot 1 hold, but neither explains why selective copying D grows about three times faster than
the fixed-gain law $\lambda=2g$ in the two-layer attention-only model. The excess survives a sampler with
exchangeable source roles unchanged. Predecessor information drives D from the first measurable point, yet layer 1
shows no preference for the predecessor until after onset. Along the actual SGD path the final layer's Q/K, the only
channel the law describes, supplies a quarter of the growth of D. Layer 1 supplies another quarter, and the token
embeddings, readout and final V/O supply the rest. The preregistered causal test missed. Freezing layer 1 delays
onset in all ten development seeds, by a median of 104 time units against a predicted 68, so layer 1 matters more
causally than its first-order share of the growth implies. As the brief prescribes after a miss, no second branch
and no fresh-seed forecast were run.

Everything here is on development seeds 0-9 and is exploratory, except step 4's prediction, which was committed
(`2dcd4fb`) before any branch ran. Pilot 1's verdict and its reserved seeds and banks are untouched, and so are the
fresh seeds 100-119 and bank 3131 named for step 4.

## Setup and notation

The task, model and objective are pilot 1's (`../README.md`, stage 4a). Each sequence holds two key-value sources
and a final query equal to one of the keys. The model outputs a scalar margin $F$ at the last position, trained on
the half-MSE against the matching value. With $X=v_m+v_o$ and $Z=v_m-v_o$, $C=E[XF]/2$ measures unconditional
copying and $D=E[ZF]/2$ selective copying, and the loss is exactly $e_C^2+e_D^2+R$ with
$e=(0.5,0.5)-(C,D)$ and $R$ the mean squared part of $F$ orthogonal to $X$ and $Z$. The gain $g$ is the top singular
value of $G=\partial D/\partial M$, the gradient of D with respect to the last layer's score form
$M=W_QW_K^\top/\sqrt{d_h}$, divided by $\sqrt{d_h}$. The fixed-gain law says D grows at rate $2g$, so its prediction
for the instantaneous growth is $\dot D=2gD$. attn2 is the two-layer model (20,480 parameters); shift1 is the
one-layer positive control with a previous-token embedding, in which the law held in pilot 1. Training is plain
SGD at constant learning rate (0.1 here) on fresh batches of 128, and time is $t=\text{lr}\times\text{step}$. Onset
is the first crossing of $D_*=0.05$.

## Step 0: the two criticisms

**The positional shortcut is exactly as the theory agent says.** Pilot 1's sampler places the matching source
first and the other source uniformly among the remaining legal positions. Key positions run from 0 to 9, an edge
position has 8 legal partners and an interior one 7, so the posterior that an interior source matches an edge one is
8/15. Enumerating the 72 legal placements with their probabilities gives $D=1/1200$ for the squared-loss-optimal
predictor that sees positions and values but not key identities, both by hand and through the code's own readout
`tf.CD` (`results/step0.json`). The sampler's empirical placement frequencies match the enumeration (chi-square 72.0
on 71 degrees of freedom, $10^6$ draws).

**The old routing probe compares a key with a filler, on one member of four.** `tf.routing` keeps only the $(+,+)$
member of each value family, resamples the key at $j-1$ (the matching value's predecessor) to another key, and
compares that with resampling a filler at an earlier position to another filler.

## Step 1: the excess survives an exchangeable sampler

The new sampler places the two sources as before and then lets a fair coin choose which one matches the query. The
new evaluation bank pairs every layout with both query choices and all four value assignments (8 prompts per layout,
1024 layouts). On it, a key-blind network (all key tokens embedded as one vector), step 0's Bayes predictor and a
random table of (positions, values) all have $D=0$ exactly (`results/checks.json`). Pilot 1's sampler and probe are
unchanged in the code: the old sampler's stream and the old index on a fixed model are byte-identical before and
after the edit.

Retraining at the settings that learned in pilot 1 changes nothing that matters (`results/analysis.json`, figure 3).
The paired control trains the same seeds under the old sampler, with nothing else different.

| Runs (lr 0.1) | Onset $T_*$ | Median slope / $2g$ | Median forecast / actual time to $D_*$ |
|---|---|---|---|
| attn2, new sampler, seeds 0-9 | 800-1680 (10/10) | 2.85-4.0 | 5.8-9.0 |
| attn2, old sampler, seeds 0-5 | 990-1850 (6/6) | 2.95-4.0 | 5.9-8.8 |
| shift1 init 0.3, new sampler, seeds 0-3 | 810-970 (4/4) | 1.02-1.16 | 1.7-2.1 |
| shift1 init 0.3, old sampler, seeds 0-1 | 810-820 (2/2) | 1.04-1.17 | 1.7-2.1 |

*Slope: the least-squares log-slope of D over the next five logs, at logs with $0.001<D<0.05$ before onset, as in
pilot 1. Forecast: $\log(D_*/D)/2g$. Ranges are over seeds of per-run medians. No run was censored or diverged.*

Within a seed the onset times barely move (seed 0: 1190 new, 1200 old; seed 4: 1680 against 1850 is the largest
difference). The excess holds with floors of 0.002 and 0.005 as well (slope / $2g$ 2.85-4.35 over both samplers). At lr 0.25 (seeds 0-1,
new sampler) it is 4.2 and 4.7. The plateau level of D before the rise, about $3$-$14\times10^{-4}$ (median SE
$10^{-4}$), is the same on the exchangeable bank, so pilot 1's $10^{-3}$ floor did not sit on the shortcut.

The shift1 forecast ratios here (1.7-2.1) are larger than pilot 1's 1.11-1.44. Pilot 1 pooled lr 0.1 and 0.25 and
read D on its own bank, so the difference may come from those choices; I did not chase it.

## Step 2: predecessor information matters from the start; predecessor routing comes after onset

Two measurements, tracked at every log of every attn2 run (`results/analysis.json`, figure 3d):

- **Type-matched routing.** In each layout take the later source. Its value sits at position $j$, its key at $j-1$,
  and the earlier source's key at least two positions before that. Replace either key by the same third key and
  compare the change in layer 1's head output at $j$, averaged over all four value assignments:
  $\rho_{tm}=\overline{|\delta_{prev}|}/(\overline{|\delta_{prev}|}+\overline{|\delta_{cmp}|})$. A value of 0.5 means
  layer 1 treats the two key positions alike, and 1 means a pure predecessor head.
- **Causal patching.** Replace the key before the matching value by a third key, run the model, take the residual
  stream after layer 1 at the matching value position from that run, and patch it into the clean run at that position
  only. The drop in D is the part of D that needs layer 1 to carry the predecessor's identity to the value position.

| At first crossing of | D = 0.002 | 0.005 | 0.01 | 0.05 | 0.25 |
|---|---|---|---|---|---|
| $\rho_{tm}$ | 0.502 | 0.503 | 0.504 | 0.506 | 0.529 |
| layer-1 attention, value → predecessor key | 0.126 | 0.128 | 0.129 | 0.132 | 0.141 |
| layer-1 attention, value → comparison key | 0.126 | 0.127 | 0.127 | 0.129 | 0.126 |
| patching drop / D (matching value) | 1.44 | 1.40 | 1.39 | 1.31 | 1.00 |
| patching drop (other value) | 0.000 | 0.000 | 0.000 | 0.001 | 0.098 |
| pilot 1's routing index | 0.553 | 0.594 | 0.626 | 0.707 | 0.833 |

*Medians over the 10 new-sampler attn2 runs at lr 0.1. Ranges: $\rho_{tm}$ 0.497-0.513 through $D_*$; patching
drop / D 1.25-1.53 at D = 0.002. The 6 old-sampler runs give the same numbers to within 0.06.*

So from D = 0.002 on, all of D runs through key identity written into the matching value position by layer 1: the
patch removes more than D, because the other source's value position can then match the query better. Layer 1
still writes the preceding keys into the value position without preferring the predecessor. The type-matched effects
of the predecessor and the comparison key grow together (0.18 to 0.50 between initialization and $D_*$ in seed 0),
and attention from the value position is nearly uniform over the prefix. A key-uniform mix is enough for selective
copying on this task. When the matching source comes later, its value position holds both keys and the other value
position holds only its own, and vice versa, so the final head can still prefer the right value on average. A
predecessor preference appears only after onset: at the end of training $\rho_{tm}$ is 0.63-0.75 and attention to
the predecessor 0.21-0.35. Pilot 1's index rose before onset because layer 1 became more sensitive to key identities,
which the key-versus-filler comparison counts as routing. This is the confound the theory agent pointed out.

## Step 3: where the growth of D comes from

**The decomposition.** Under gradient flow $\dot\theta=-\nabla L$, so $\dot D=\sum_b-\langle\nabla_bD,\nabla_bL\rangle$
over parameter groups $b$. The groups are layer 1 (all four matrices), final-layer Q/K, final-layer V/O, and
embeddings plus readout. Embeddings plus readout covers the token embedding, the positional embedding (counted
here), shift1's previous-token embedding and the unembedding.

**Validation, and why the logged snapshots are not the answer.** On one fixed bank used for both D and L, the
predicted $\dot D$ matches a small full-gradient step to $O(\eta)$, with relative error $3.8\times10^{-6}$ at
$\eta=10^{-4}$ on random networks and about $10^{-4}$ at $\eta=0.01$ at every fifth training log (`results/checks.json`,
`results/analysis.json`). The terms logged at single SGD iterates are not usable as an attribution, for three
measured reasons:

1. **They fluctuate by tens of $2gD$ from log to log**, mostly in final V/O and readout (seed 0: $-20$ to $+35$
   times $2gD$). The loss gradient at an iterate contains a restoring pull on that iterate's own random deviation.
   The fluctuation is the same with D and L on independent banks, so it is not sampling noise of the bank.
2. **One bank for both D and L biases final Q/K upward by 20-45% in attn2.** The bank's own sampling noise enters
   both gradients and correlates: same bank 1.22, 0.97, 0.93 times $2gD$ against independent banks 0.85, 0.71, 0.78 at
   three seed-0 checkpoints, 1.15 against 0.86 in seed 3, and 0.95 against 0.90 in shift1. The same noise inflates $g$ itself by about 15% at
   D = 0.001 (single bank against a pooled 65,536-prompt estimate) and 5% at D = 0.002.
3. **The second-order SGD term is negligible.** It was estimated by Monte Carlo over 64 minibatch steps with the
   first-order part subtracted exactly (`pilot2_sgd2.py`, `results/sgd2.json`). Over 20 checkpoints at D = 0.002 and
   0.005 it is at most 0.047 times $2gD$ for the full step and below 0.012 per group. So SGD tracks gradient flow and
   the drift can be attributed along the path.

**Attribution along the SGD path.** Each trunk was replayed from its first checkpoint with $D>0.001$ to $D\ge0.05$,
on the same minibatches. At every step, $-\text{lr}\,\langle\nabla_bD,g_b\rangle$ was credited to group $b$, where
$g$ is the minibatch gradient actually applied (`pilot2_path.py`). Summed along the path, each group's random kicks
and restoring pulls cancel, and the total closes on the actual change in D to 0.2-1.7% in every run (the remainder is
the second-order term). Results in units of the fixed-gain integral $\int2gD\,dt$ (`results/path.json`, figure 4):

| | attn2, new sampler (10) | attn2, old sampler (6) | shift1 (4) |
|---|---|---|---|
| actual $\Delta D$ | 2.01 [1.65, 2.32] | 2.07 [1.59, 2.44] | 1.01 [0.93, 1.12] |
| final Q/K | 0.46 [0.38, 0.56] | 0.45 | 0.55 |
| layer 1 (V/O, Q/K) | 0.45 [0.37, 0.58] (0.41, 0.05) | 0.47 | n/a |
| final V/O | 0.20 [0.11, 0.24] | 0.21 | 0.07 |
| embeddings + readout | 0.85 [0.69, 1.05] | 0.90 | 0.37 |
| of which token embedding, readout, positions | 0.65, 0.23, 0.01 | 0.62, 0.23, 0.00 | 0.20, 0.04, 0.00 (previous-token 0.16) |

*Median [range] over seeds, D from 0.001 to 0.05.*

The fractions of the growth that each group supplies are stable through the approach. Over five windows of D from
0.001 to 0.05 (medians over the 10 new-sampler seeds), final Q/K supplies 0.25, 0.26, 0.25, 0.25, 0.22; layer 1
0.22, 0.23, 0.23, 0.25, 0.23; final V/O 0.15 to 0.10; and embeddings plus readout 0.37 to 0.46. Integrated, D grows
by twice the fixed-gain prediction. The local excess is larger (2.85-4.0 above) because the integral weights late
times, when the measured slope over $2g$ has fallen from 3.1 to 1.9.

**Reading.** In shift1, where routing is built in, the law's channel carries most of the growth, and the total
matches $\int2gD$. In attn2, three quarters of the growth comes from groups the law holds fixed. These groups make
the key identity in value positions stronger (layer-1 V/O and the token embeddings) and read the result out (final
V/O and the unembedding). With step 2, this suggests that the excess is the growth of the key content that the final
head matches against, which acts as extra growing factors next to $W_Q$ and $W_K$. That is an interpretation of the
attribution, not a separate test.

## Step 4: the preregistered layer-1 freeze (missed)

**Choice and prediction** (`step4/PREDICTION.md`, `step4/prediction_dev.json`, commit `2dcd4fb`). Freeze layer 1.
Its share of the growth is the most constant of the four groups, D depends entirely on its output at the value
position (step 2), and it is the theory agent's example. Embeddings plus readout supplies more, but its share drifts.
Branch from each development seed's first checkpoint with $D\ge0.002$ ($t_0$ = 540-1460). Both arms see identical
minibatches; control trains everything, and the frozen arm keeps layer 1 fixed. The rule assumes the log-growth rate
of D is a sum of group contributions and that freezing layer 1 removes its share $s$ and nothing else, at the same D.
That gives $R=(T_{frozen}-t_0)/(T_{ctrl}-t_0)=1/(1-s)$. With $s=0.2326$, the median layer-1 share from D = 0.002 to
0.05, the prediction is $R=1.303$, which means a growth rate 0.767 times the control's. Right if the median $R$ is
within 0.10 of 1.303 and at least 7 of 10 seeds are within 0.15.

**Outcome: miss** (`step4/dev_result.json`, per seed in `step4/dev_scores.json`, figure 5). The median $R$ is 1.478
(range 1.433-1.613), and 2 of 10 seeds fall within 0.15. Every arm reached onset, so no seed is missing or censored,
and every control arm reproduced its trunk's crossing to within 0.52 time units.

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| $t_0$ | 970 | 950 | 810 | 760 | 1460 | 1010 | 860 | 690 | 700 | 540 |
| $T_{ctrl}$ | 1189 | 1188 | 1014 | 992 | 1679 | 1233 | 1055 | 916 | 937 | 794 |
| $T_{frozen}$ | 1291 | 1293 | 1115 | 1107 | 1774 | 1337 | 1144 | 1039 | 1083 | 940 |
| $R$ observed (predicted 1.303) | 1.46 | 1.44 | 1.49 | 1.50 | 1.43 | 1.46 | 1.46 | 1.54 | 1.61 | 1.58 |
| delay observed | 102 | 105 | 101 | 116 | 95 | 103 | 89 | 123 | 146 | 146 |
| delay predicted | 66 | 72 | 62 | 70 | 66 | 68 | 59 | 69 | 72 | 77 |

*Times in gradient-flow units. Predicted delay: $(R_{pred}-1)(T_{ctrl}-t_0)$, using the observed control onset.*

The direction is right in every seed, and the spread is narrow. Freezing layer 1 cuts the mean growth rate to
0.62-0.70 of the control's, against a predicted 0.77. It removes about 32% of the rate, while layer 1's first-order
share is 23%, so freezing it also slows the other groups by about a tenth. The first 50 time units after the branch
already show this (early log-slope ratio 0.65-0.76). So the additive rule gets the sign and roughly two thirds of the
effect, and the rest comes from an interaction: the other groups grow D faster while layer 1 keeps changing. Layer 1
is not required for onset. In the frozen arms C stayed between 0.42 and 0.59 and every arm reached $D=0.4$.

**Onset forecasts against the recent-slope baseline (post hoc, development seeds).** The fresh-seed phase did not
run, so these numbers apply the fresh-seed rule of `PREDICTION.md` to the development branch points, using each
trunk's logs up to $t_0$ only. They test nothing (`step4/dev_scores.json`).

- **The recent-slope extrapolation predicts onset far too late.** It fits $r_0$ to $\log D$ over the last 50 time
  units and extrapolates linearly to $D_*$. D accelerates faster than exponentially, so this places control onset
  258-576 time units late (median 314). The baseline predicts no freeze effect, and its frozen-arm error is a median
  210.
- **The preregistered absolute forecast for the frozen arm would have been worse still.** It stretches that late
  baseline by $R$, giving a median error of 371; it is closer than the baseline in 0 of 10 seeds.
- **The ratio itself still beats the baseline's assumption of no effect.** The observed $R$ is closer to 1.303 than
  to 1 in 10 of 10 seeds. Given the observed control onset, the rule predicts the frozen onset 28-74 time units too
  early (median 37).

So even if the ratio had landed inside its tolerance, the preregistered rule would not have forecast absolute
fresh-seed onsets well, because it inherits the baseline's error for the control arm.

## What this supports, and what it does not

The narrowest claims the results support, all for this task, model size and learning rate on development seeds:

- The positional shortcut and the probe design were real defects, but neither caused pilot 1's results. The excess
  growth and the late crossing of pilot 1's routing index both reproduce under the corrected sampler and probe.
- Before onset, selective copying in the two-layer model runs entirely through key identity that layer 1 writes into
  the value positions, without a predecessor-specific routing pattern.
- About a quarter of the growth of D before onset comes from the final layer's Q/K, the channel of the fixed-gain
  law, and three quarters from layer 1, the token embeddings, the final V/O and the readout.
- Freezing layer 1 delays onset by 1.43-1.61 times the control's remaining time. The first-order attribution
  predicted 1.30, so attribution shares are not causal effects here.

Not shown: that the shares, or a corrected rule, forecast onset on fresh seeds (not run); that a different group or
learning rate behaves the same way; any account of the interaction between layer 1 and the other groups. Pilot 1's
stage 4a verdict stands as written.

## Compute

Three 32-vCPU CPU workers, one at a time: the retrain (24 runs, about 57 min, $0.81), the path replays and
second-order estimates (about 25 min, $0.27) and the step-4 branches (about 20 min, $0.17); about $1.25 in all by
orch's estimates. The first launch of the step-4 job failed before any arm trained (trunk metadata not sent to the
worker) and was restarted unchanged.

## Handoff

| Commit | What it holds |
|---|---|
| `9e0b4c5` | Step 0, the exchangeable sampler and bank, type-matched routing, patching, growth decomposition, checks, retrain definition |
| `0883e3e` | Retrain logs (24 runs), as published by the worker |
| `6626422` | Analysis of the retrain logs; second-order SGD and path-attribution scripts; path definition |
| `6af1020` | Path replays and second-order estimates, as published |
| `172c681` | Steps 1-3 results and figures 3-4, pushed before step 4 |
| `2dcd4fb` | **Step 4 preregistration** (`step4/PREDICTION.md`, `prediction_dev.json`, `spec_dev.json`, fresh-seed rule), before any branch ran |
| `783cc54` | Step 4 branch logs, as published |
| `2d413f2` | Step 4 scored (miss), per-seed JSON, post hoc onset errors, figure 5 |

**Reproduce** (repository root; `.venv/bin/python` has matplotlib for the figures):

```
python -m studies.induction_attention.pilot2_step0           # step 0 -> results/step0.json
python -m studies.induction_attention.pilot2_checks          # checks -> results/checks.json
python -m studies.induction_attention.pilot2 grid --jobs 24  # retrain (worker, retrain/EXPERIMENT.md)
python -m studies.induction_attention.pilot2_analysis        # steps 1-3 from the logs -> results/analysis.json
python -m studies.induction_attention.pilot2_path --runs TAG # path attribution per run (worker, path/EXPERIMENT.md)
python -m studies.induction_attention.pilot2_sgd2 --K 64     # second-order SGD term
python -m studies.induction_attention.pilot2_step4 prereg    # step 4 prediction and branch points
python -m studies.induction_attention.pilot2_branch --spec studies/induction_attention/pilot2/step4/spec_dev.json --jobs 20
python -m studies.induction_attention.pilot2_step4 dev       # verdict -> step4/dev_result.json
python -m studies.induction_attention.pilot2_step4 devscore  # per seed, post hoc baseline -> step4/dev_scores.json
PYTHONPATH=. python studies/induction_attention/pilot2/plot.py fig3 fig4 fig5
```

The path, second-order and branch steps need the retrain checkpoints under `runs/induction_attention/pilot2/`
(git-ignored; published to the global volume with the retrain job). Pilot 1 still regenerates from the current code:
`tf.sample(exch=False)` and `tf.routing` are unchanged.

**By hypothesis.**

- The positional shortcut causes the excess growth rate: not supported (excess unchanged under the exchangeable
  sampler, 10 + 6 paired seeds).
- Predecessor routing precedes or drives selective copying: predecessor information drives D from D = 0.002
  (patching), but predecessor-specific routing does not (type-matched index 0.50 through onset).
- The excess comes from outside the final Q/K: supported descriptively (final Q/K a quarter of the growth along the
  path).
- Freezing layer 1 delays onset by $1/(1-s)=1.303$ times the remaining time (preregistered): missed (1.478, 2/10 in
  tolerance).
- The frozen rule forecasts fresh-seed onset better than recent-slope extrapolation: not tested (phase not run;
  seeds 100-119 and bank 3131 untouched).
