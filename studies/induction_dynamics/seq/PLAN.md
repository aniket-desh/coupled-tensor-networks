# Experiment 6 plan: block nomination on a regenerated retrieval TreeTN

The plan regenerates `retrieval_tree32` (seed 0, then seeds 1 and 2) on the coordinator CPU with dense checkpoints, builds matched key-swap probe families on the 16-leaf layout, nominates a block from discovery-bank gradient products, and tests it with held-out pulses and paired training branches. It fits comfortably on CPU: about 1.9 CPU-hours per seed, or about 5.7 h for three seeds. A GPU worker isn't needed, though one A40 worker could do all three seeds in under an hour for roughly $0.5-1.2. The main caveat is that the step-4 dynamics run under Adam, not gradient flow, so the brief's "larger shared gain means faster growth" mechanism isn't guaranteed to carry over. A null result in step 4 is therefore a weaker test of the theory than a null in steps 2-3.

Everything here was written and checked at revision `0ec9e1f` (branch `induction-dynamics`). The checkpoints are **regenerated**: `studies/lang/lang-induction/` has only JSON summaries.

## 1. Configuration

**Process: retrieval, not multimatch.** Retrieval puts 7 key-value pairs with distinct keys on leaves (2m, 2m+1) and the query on leaf 14, so a key, its value and the query occupy fixed leaves. That gives the brief's three roles directly. Multimatch has iid tokens, so every token is both a key and a value, and matches are accidental. A designated source there would mean conditioning on "no other match", which is a different distribution from the training one.

The decisive evidence is in the curves. The retrieval runs plateau at diagnostic accuracy 0.33 and loss about 1.65-1.70 between updates 200 and 500 before the second rise. I computed that the key-blind predictor that votes for each value in proportion to its count in context gets accuracy 0.331 (cross-entropy 1.58 with the 0.05 label noise). So the first stage is exactly the unconditional-copy mode C of the brief, and selective copying D comes later. A 600-update CPU pilot of the regenerated run on the held-out bank confirms this order:

| update | 0 | 100 | 200 | 300 | 400 | 500 | 600 |
|---|---|---|---|---|---|---|---|
| diag acc (regen / original s0) | 0.127 / 0.13 | 0.262 / 0.27 | 0.328 / 0.32 | 0.338 / 0.33 | 0.345 / 0.34 | 0.358 / 0.36 | 0.390 / 0.38 |
| C (held-out) | −0.005 | 0.27 | 0.92 | 1.12 | 1.16 | 1.40 | 1.65 |
| D (held-out) | 0.000 | 0.001 | 0.005 | 0.011 | 0.023 | 0.054 | 0.114 |

**Width and seed: tree r = 32, seeds 0, 1, 2.** At r = 32 retrieval is learned cleanly: test accuracy is at Bayes in all three seeds and the final KL is 0.032-0.034. All three seeds reach 90% of Bayes accuracy at 2,091-2,250 updates. r = 16 learns only partially (accuracy 0.88-0.90, KL 0.28-0.34) and slowly (t90 at 15,000-22,000 updates), and its selective stage is smeared over about 20,000 updates. An r = 32 update costs 30.5 ms on this CPU. Seed 0 is the primary model; seeds 1 and 2 replicate the whole protocol so that nomination and transfer have n = 3 models.

| setting | value | source |
|---|---|---|
| model | untied TreeTN, 16 leaves, V_in = 9, O = 8, r = 32, identity init eps = 0.1, 471,552 params | `run.py` `cfg`, `ctn/tree.py` |
| peak LR | 3e-4 (the original pilot's choice for `retrieval_tree32`, all seeds) | `results/analysis.json` `runs[...]['lr']`, read by `train.original_lr` |
| schedule | 100-update warmup, then cosine to 0.1 × peak over **60,000** updates (`studies.rhm.train.lr_at`), stopped at 6,000 | as the original, so the LR at every step matches |
| optimizer, batch | Adam (torch defaults), batch 256, online data | `studies/rhm/train.py` |
| data seed | ONLINE_SEED + 1000 s (retrieval is process index 0) | `run.py` |
| precision | float32 training; float64 copies for gradients, products and finite differences | |
| checkpoints | every 100 updates from 0 to 3,000, then 3,500, 4,000, 5,000, 6,000 (35); each holds the model, the Adam state, the data generator's state and the step | `train.CKPTS` |
| logging | held-out probe C, D and the original 20,000-example diagnostic set every 50 updates | `train.Logger` |

The 100-update spacing puts about 20 checkpoints across the selective rise, which runs from roughly update 400 to 2,500.

**Reproduction gate.** The original minibatches came from a CUDA generator and these come from a CPU generator, so the curves can only match statistically. The init is the same, and so is the diagnostic set, which is CPU-seeded. `train.compare` writes the comparison into `results/regen_s<seed>.json`. The regenerated run passes if both of these hold:

- its first logged step with diagnostic accuracy ≥ 0.9 × Bayes lies within [0.85 × 2,091, 1.15 × 2,250] = [1,777, 2,588];
- its diagnostic loss at updates 500, 1,000, 1,500, 2,000, 2,500, 3,000, 4,000 and 6,000 lies within the min-max envelope of the original seeds 0-2 (`curves.json`), widened by 0.05 nats.

A failed gate stops Experiment 6 and gets investigated; it isn't a result. The pilot above already tracks the original seed 0 to within 0.01 in accuracy through update 600.

## 2. Probe families

Each family has a designated source pair at m* = 3 (key leaf 6, value leaf 7) and a competitor pair at position c ≠ 3. The tokens are K ≠ K′ (keys), B ≠ E (the swapped values) and F ∉ {B, E} (the competitor's value). The five filler pairs have distinct keys drawn from the tokens other than K and K′, and values drawn from tokens other than B and E. The query is K in all four prompts:

| prompt | pair 3 | pair c | query | Bayes target |
|---|---|---|---|---|
| match-B | (K, B) | (K′, F) | K | B |
| match-E | (K, E) | (K′, F) | K | E |
| mismatch-B | (K′, B) | (K, F) | K | F |
| mismatch-E | (K′, E) | (K, F) | K | F |

The design is adapted from the sibling project's matched families (`persistence/induction/pythia/prompts.py`), where match and control swap the source and decoy keys so that the token multisets are identical and the query is unchanged. The retrieval process forces two departures:

- **"Mismatch" means another pair matches.** Retrieval needs distinct keys and a query equal to exactly one of them, so a mismatching designated key has to come with a matching competitor. The key swap does this without changing the multiset or the query leaf.
- **No "norepeat" condition.** A query absent from context is off-distribution here.

Pair 3 sits 7 leaves before the query and meets it only at the root, so the source-side and query-side paths are disjoint below the root. B and E appear only at leaf 7, so the margin isn't confounded by other copies of B or E.

**Readout.** The margin is m = z_E − z_B at the root. It is invariant to shifting all logits by a constant, and the TreeTN has no softmax before the logits. Per family, Δ+ = m(match-E) − m(match-B) and Δ− = m(mismatch-E) − m(mismatch-B). Over a bank, C = mean(Δ+ + Δ−)/4 and D = mean(Δ+ − Δ−)/4. With v = ±1 for E/B and g = ±1 for match/mismatch, these equal the projections E[v m] and E[g v m] over the bank's prompts; the identity is checked to 1e-17. Relabelling B ↔ E leaves Δ unchanged, so B/E orientation needs no counterbalancing. The Bayes posterior's log-odds give C = D = log((0.95 + 0.05/8)/(0.05/8))/2 = **2.5152** (checked analytically). That fixes this task's logit scale.

**Counterbalancing (exact, per bank).** Each bank holds every (K, c, B, E) cell: 8 keys × 6 competitor positions × 56 ordered (B, E) pairs = 2,688 families, or 10,752 prompts. Within each (K, c), the offsets K′ − K mod 8 cover 1..7 eight times each, assigned to the (B, E) pairs by a seeded permutation, so K′, B and E are balanced too.

The competitor positions c ∈ {0, 1, 2} lie before the designated pair in the left half (the same level-3 node), and c ∈ {4, 5, 6} lie after it in the right half, nearer the query. That balances source order and recency of the competing source at 1,344 families each. The designated source's own distance stays fixed at 7. Other distances would change which cores lie on its path, so they could be a separate descriptive bank but are not part of the nomination.

**Discovery and held-out banks.** Both banks use the same 2,688 cells with independent fills (K′ permutation, F and the filler), seeded 60,001 and 60,002. No family is identical across the two banks. The held-out bank is the common evaluation bank at every checkpoint and in every branch.

## 3. Blocks, nomination, pulses and threshold

**Parameterization and readout.** The logits are z_o = Σ C_oab zL_a zR_b, with no bias or nonlinearity anywhere. Every node has its own core: A (16, 9, r) leaf tables, W[0] (8, r, r, r), W[1] (4, r, r, r), W[2] (2, r, r, r), C (8, r, r). A block is one node's slice, which gives 31 blocks. The 11 candidates are:

- **source side:** `A_6` (designated key leaf), `A_7` (designated value leaf), `W1_3` = W[0][3], `W2_1` = W[1][1], `W3_0` = W[2][0];
- **query side:** `A_14` (query leaf), `A_15` (blank leaf), `W1_7` = W[0][7], `W2_3` = W[1][3], `W3_1` = W[2][1];
- **root:** `C`.

There are three size classes: leaf (288 entries), fusion (32,768) and root (8,192). All 31 block products are computed and saved at all 35 checkpoints, so distributed or off-path effects are visible.

**Nomination (declared before any pulse).** At each branch checkpoint (defined below), compute P_b = ⟨∇_b C_disc, ∇_b D_disc⟩ in float64. The rule (`pulse.nominate`) is:

- **Nominated block:** the candidate with the largest P_b, which must be > 0. Otherwise the result is "no positive block" and step 4 runs only the ordinary and control arms.
- **Control block:** within the nominated block's size class, the candidate with the smallest |P_b|. If the nominated block is the root, the control is the fusion candidate with the smallest |P_b|.

`run.py nominate` saves the sign of P_b for all 31 blocks, the ranking, the equal-norm score s_b = P_b/‖∇_b C_disc‖ and the nominations to `results/nomination_s<seed>.json`. That file is committed before `pulse` or `branch` runs.

**The radial part of P_b (a design point the coordinator should decide on).** The logits are linear in every block, so ⟨θ_b, ∇_b C⟩ = C and ⟨θ_b, ∇_b D⟩ = D exactly; the Euler identity is checked to 2e-16. The gradient components along θ_b therefore contribute P_rad = C·D/‖θ_b‖² to every block's product. Moving along that direction rescales all logits together, which is a temperature change. It favors small-norm blocks: a leaf table has ‖θ‖² ≈ 11, a fusion core about 64 and the root about 8. It vanishes while D ≈ 0.

This is the TreeTN's version of the brief's shared gain: in the three-core model, ∂_a C = C/a is also a radial derivative. Here, though, every core on the path is shared by both modes. The scale-invariant score Q_b = P_b‖θ_b‖² has radial part C·D for every block, so only the tangential part P_perp = P_b − P_rad distinguishes blocks under scale-invariant comparisons.

I kept the brief's raw P_b as the primary rule. P_rad, P_perp and Q_b are saved with it, along with a secondary nomination by P_perp. If the secondary nomination names a different block, I'd add it as a fourth step-4 arm; that costs about 26 min per seed on CPU. In a smoke run at update 200, the root was nominated by both rules and its P was 93% tangential. At update 100 the blank leaf `A_15` won, with D still about 0.001.

**Step-3 pulses** (`run.py pulse`) use the block-restricted discovery gradient g_b = ∇_b C_disc for each of the 31 blocks at each branch checkpoint:

- **common step:** θ_b ± h g_b with h = α/‖∇C_disc‖ (the full-parameter norm, the same h for every block);
- **equal norm:** θ_b ± α g_b/‖g_b‖.

Both use α ∈ {1e-1, 1e-2, 1e-3}, a central difference of held-out D and float64. The common step estimates ⟨∇_b D_held, g_b⟩ and the equal-norm step estimates s_b on held-out prompts. The out-of-sample product ⟨∇_b D_held, ∇_b C_disc⟩ is computed only after the responses are saved, and the stable α range is reported. On a random r = 8 model the finite differences match the autograd products to a relative error of 1e-10.

**Branch checkpoints (from the ordinary run's held-out D, before any intervention; `run.branch_points`).** D* is the threshold defined at the end of this section.

- **Plateau:** the last checkpoint ≥ 300 before D first reaches 0.02 × D_Bayes = 0.05. That is where copy is learned and selection hasn't started; the pilot puts it at 400.
- **Early rise:** the first checkpoint with D ≥ 0.25 D*.
- **Mid rise:** the first checkpoint with D ≥ 0.5 D*.

**Step-4 pulse size.** Both pulses have the same update norm, ε = 0.25/‖∇_nom C_disc‖. To first order, the nominated pulse raises discovery C by 0.25 nats, which is 10% of the Bayes C and about 40 updates of copy learning at the plateau's fastest rate. The control pulse moves the same distance along its own unit ∇C, and its ΔC is reported.

**Selective-copying threshold (preregistered).** D* = D_Bayes/2 = **1.2576** on the held-out bank. It is a fixed task criterion on the log-odds scale that cross-entropy training calibrates to, analogous to the brief's I = 1 (half the teacher's I = 2). The crossing is the first upward crossing on the 50-update probe grid; linearly interpolated crossings are reported as secondary.

A run that hasn't crossed by update 4,000 is censored and reported as such. If the ordinary arm never crosses D* by 4,000, there's a declared fallback: every crossing is reported as censored, and a secondary threshold of half of D at update 6,000 of a *different* seed's regenerated run (seed 1 for seed 0, seed 0 otherwise) is used descriptively.

## 4. Step 4: paired training branches

From each branch checkpoint, `run.py branch` runs three arms to update **4,000** (the horizon):

- **ordinary:** no pulse;
- **nominated:** the nominated pulse, then training;
- **control:** the control pulse, then training.

The three arms are paired on everything except the pulse. Each runs on three continuation minibatch streams shared across arms: stream 0 continues the saved generator state, so ordinary-stream-0 reproduces the regenerated run exactly (checked bitwise), and streams 1 and 2 are fresh generators seeded from (data seed, j).

**Adam state at the branch.** The pulse is a direct parameter edit. The Adam moments, step count and LR-schedule position are carried over unchanged in all arms; `train.branch` resumes bitwise exactly, as checked on r = 4 from a saved checkpoint. Resetting Adam would perturb all three arms far more than the pulse does.

The pulse affects later updates only through the gradients it changes. Under Adam a block's larger scale doesn't speed up the others' updates the way it does under gradient flow, because the per-coordinate normalization cancels gradient magnitude. This is the main way the brief's mechanism might not transfer, so it should be stated with any step-4 result.

**Readouts per paired (checkpoint, stream).** Each is taken relative to ordinary training on the same stream:

- the jump ΔD(0) immediately after the pulse;
- ΔD(τ) at τ = 50, 200, 500, 1,000 updates (persistence);
- the ratio ΔD(τ)/ΔD(0), which distinguishes a one-step jump (ratio decaying to 0) from a sustained rate increase (ratio > 1);
- the crossing shift t*_ordinary − t*_arm, with censored runs kept and counted.

ΔC, the diagnostic loss and the accuracy are logged too. These are summarised as median and range over 3 streams × 3 seeds = 9 pairs per checkpoint. Time is reported in updates and as Σ lr_s. The brief's t = η·steps doesn't apply directly to Adam with a schedule.

## 5. Cost

**Measured on this CPU** (one torch thread, machine shared with another session; host load average about 60 during the pilot):

| operation | time |
|---|---|
| training update, r = 32, batch 256, float32 | **30.5 ms** |
| probe log (held-out C, D, float32) | 0.85 s |
| probe log + 20k diagnostic | 2.2 s |
| float64 C, D gradients on one bank (`pulse.grads`) | 4.8 s |
| one float64 held-out D evaluation (finite difference) | 1.4 s |

The 600-update pilot took 45 s wall time including 7 logs and setup. The smoke run of `nominate`/`pulse`/`branch` took 73 s.

**Projected CPU time per seed:**

| stage | work | CPU time |
|---|---|---|
| regenerate | 6,000 updates + 121 logs | 7.5 min |
| `nominate` | 35 checkpoints × 2 gradients | 3 min |
| `pulse` | 3 checkpoints × 31 blocks × 3 α × 2 kinds × 2 evaluations | 26 min |
| `branch` | 3 checkpoints × 3 arms × 3 streams, about 83,700 updates in all if branching near 400 / 1,000 / 1,300, probe log every 50 and diagnostic every 200 | 78 min |
| **total** | | **≈ 1.9 h** |

Three seeds come to **≈ 5.7 CPU-hours**, plus up to 0.4 h per seed if the secondary nomination adds a fourth arm. The cost is $0, but it is slow on a shared single core. The seed-0 regeneration and reproduction gate alone take about 8 minutes.

**GPU alternative.** The original measured 5.7-6.2 ms per update for exactly this configuration on an A40. At batch 256 and r = 32 it's limited by kernel-launch overhead, so an A100 isn't faster. Per seed that's about 90k updates, or 9 min, plus a few minutes of evaluations and float64 finite differences, roughly 20 min. Three seeds as parallel processes on one GPU, plus 5-10 min startup and setup, come to about 45 min:

| GPU | rate | expected | with a 2 h cap |
|---|---|---|---|
| A40 | $0.59/h | **$0.45-0.75** | $1.20 |
| A100 | $2.19/h | $1.6-2.7 | $4.40 |

Either fits easily within the $50 cap.

**Recommendation.** Run the seed-0 regeneration and the reproduction gate on CPU now. Then commit `nomination_s0.json`. After that, either continue on CPU (about 2 h per seed, free) or run seeds 0-2's `pulse` and `branch` on one A40 worker (under $1.2 with cap).

## 6. Order of operations and what is committed when

1. `python -m studies.induction_dynamics.seq.checks` (passes now: bank structure and exact counts, projection identity, Bayes reference, finite difference against product, block locality and partition, Euler identity, nomination rule on a toy table, bitwise branch resumption).
2. `python -m studies.induction_dynamics.seq.train --seed 0`, then check the reproduction gate in `results/regen_s0.json`.
3. `python -m studies.induction_dynamics.seq.run nominate --seed 0`. **Commit** `results/nomination_s0.json`, which holds D*, the branch points, both nominations, the signs and the rankings, before step 4.
4. `run.py pulse --seed 0`, then `run.py branch --seed 0`.
5. Repeat 2-4 for seeds 1 and 2.
6. `plot.py` (not written yet) reads only `results/*.json`.

Checkpoints go to `runs/induction_dynamics/seq/retrieval_tree32_s<seed>/`, which is gitignored. That's 35 × about 5.7 MB = 200 MB per seed.

## 7. Things that constrain or complicate the brief

- **Adam, not gradient flow** (section 4). Steps 2-3 are optimizer-independent statements about the checkpoint, but step 4's persistence is measured under the trained run's Adam dynamics.
- **The radial (temperature) coupling** (section 3) is present in every block of a multilinear tree, so P_b mixes a trivial logit-scale term with the block-specific part. The raw rule follows the brief; the decomposition is saved.
- **Parameterization dependence.** Rescaling one core by γ and another on the same path by 1/γ leaves every output unchanged but changes P_b (the point of Experiment 3), and invertible bond gauges do too. Nominations are statements about the trained parameterization from identity init.
- **No factor 4.** Here D is read directly from the margin, so J_b → ⟨∇_b D, ∇_b C⟩, not 4⟨·,·⟩ as for I.
- **Regenerated, not original, minibatches.** The CPU stream differs from the original CUDA stream (section 1), so the curve agrees only within seed spread.
- **"Mismatch" is forced to mean "another pair matches"** by the process, and there's no query-absent condition (section 2).

## Files

- `train.py`: regeneration with full checkpoints (`advance`, `save`/`load`, `branch`, `Logger`, `compare`); `--pilot N` times updates.
- `probes.py`: families, rendering, margins, C/D readout, Bayes reference.
- `pulse.py`: blocks, gradients, products with the radial decomposition, the nomination rule, restricted pulses, the finite-difference response.
- `run.py`: the `nominate`, `pulse` and `branch` drivers with the declared branch-point rule, threshold, pulse norm and horizon.
- `checks.py`: the correctness checks; output in `results/checks.json`.

## 8. Decisions fixed by the coordinating session before regeneration (2026-12-06)

These are committed together with the code, before any regenerated checkpoint, nomination or pulse exists.

1. **Compute.** Everything runs on the coordinator CPU, seeds 0, 1, 2 in sequence, one torch thread. No pod is launched, so Experiment 6 costs $0. A GPU worker would only be reconsidered if the CPU projection (section 5) more than doubled.
2. **Secondary nomination as a fourth arm.** At a branch checkpoint where the secondary rule (largest P_perp) names a different block from the primary rule (largest raw P_b), that block runs as a fourth step-4 arm at the same update norm as the nominated pulse. The primary claims use the raw P_b rule, as the brief states it.
3. **Held-out summaries for step 3** (computed from the saved responses, reported for every branch checkpoint and seed):
   - sign agreement between the held-out common-step response J_b and sign(P_b) over all 31 blocks, at the smallest α in the stable range;
   - Spearman rank correlation between discovery P_b and held-out J_b over the 11 candidates and over all 31 blocks;
   - whether the nominated block has the largest held-out equal-norm response among the candidates, and whether the control's held-out response is smaller in magnitude than the nominated block's.
4. **Step-4 summaries** are those in section 4. The jump ΔD(0) and the persistence ratios are reported separately from the crossing shift, with censored runs counted.
5. **Scale.** Responses are reported as ⟨∇_b D, ∇_b C⟩ and in units of D on this model's logit scale (Bayes D = 2.5152); no factor of 4. Every step-4 result carries the Adam caveat of section 4.

## Amendments

**2026-12-06, about 20:15 UTC, before any seed-1 or seed-2 checkpoint or outcome existed.** At the user's request, seeds 1 and 2 run on two GPU workers in parallel (definitions `studies/induction_dynamics/gpu-s1/EXPERIMENT.md` and `gpu-s2/EXPERIMENT.md`), not on the coordinator CPU after seed 0. Seed 0 stays on the coordinator CPU as already run, with one thread and a CPU data generator.

- The code gains `--device` and `--threads` options. The CPU default is bit-for-bit the code seed 0 used, which `seq/checks.py` confirms.
- On each worker the device is CUDA if a 300-update timing step shows it faster than the worker's CPU, and the worker's CPU otherwise. Each result JSON records the device, dtype and threads used.
- On CUDA the minibatch generator is a CUDA `torch.Generator`, seeded as in the original `studies/lang/train.py`. The seed-1 and seed-2 minibatch streams therefore differ from what the CPU code would have drawn. Pairing across step-4 arms is unchanged, since all arms share each stream.
- dtype is unchanged: float32 for training, float64 for gradients, products and finite differences.
- Nothing else changes: the probe banks and seeds, the nomination and control rules, the branch-point rule, the threshold D* = 1.2576 with censoring at update 4,000, the pulse norm, the horizon, the reproduction gate against the original run, and the section 8 decisions.
- The order within each seed is kept. Regeneration, the gate and nomination run first, and the nomination file is committed on the coordinator before that seed's pulse or branch runs.

The write-up will say that seed 0 ran on CPU and seeds 1-2 on GPU (or on the worker CPU, if the timing step chose it).
