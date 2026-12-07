---
name: p2-retrain
title: Pilot 2 steps 1-3: exchangeable sampler retrain with routing, patching and growth decomposition
status: done
cpu: 32
count: 1
hours: 2
budget_usd: 2.5
disk_gb: 40
data:
secrets:
approved_utc: 2026-12-06T22:55:04Z
result: supported
finished_utc: 2026-12-07T00:34:16Z
writeup: studies/induction_attention/pilot2/README.md
---

# Pilot 2 steps 1-3: exchangeable sampler retrain with routing, patching and growth decomposition

## Question

In pilot 1 (stage 4a, `../../pilot/EXPERIMENT.md`) selective copying D in the two-layer attention-only model grew
2.7 to 3.6 times faster than the fixed-gain law lambda = 2g (post hoc, four runs). The theory agent's assessment
(`../BRIEF.md`) raises two problems with pilot 1's measurements, both confirmed in step 0 (`../results/step0.json`):
pilot 1's sampler lets position alone reveal the matching source (D = 1/1200 for a key-blind Bayes predictor), and
its routing index compared a key change against a filler change on one member of each family. This run asks, on
development seeds only:

1. Under a sampler with exchangeable source roles, do onset times, the excess growth rate over 2g and the
   retrospective forecast ratio of pilot 1 persist (step 1)?
2. When does predecessor information start to affect D: type-matched routing, attention to the predecessor, and the
   change in D when layer 1's representation at the value position is patched from a run with a different
   predecessor key (step 2)?
3. Which parameter group supplies the growth of D before onset: the gradient-flow decomposition
   dD/dt = sum_b -<grad_b D, grad_b L> over layer 1, final-layer Q/K, final-layer V/O and embeddings/readout, set
   beside 2gD (step 3)?

## Hypothesis

Exploratory; no preregistered prediction. If the excess came from the positional shortcut, it should shrink under
the new sampler. If it came from routing growing alongside the matching head (pilot 1's reading), it should persist,
layer 1 should carry a large share of dD/dt before onset, and the patching effect should grow with D.

## Method

Code: `studies/induction_attention/tf.py` (task, model; `sample(exch=True)` is the new sampler; `forward(patch=...)`
the patching hook), `tf2.py` (exchangeable bank, `routing_tm`, `patch_D`, `growth`), `pilot2.py` (runner, grid),
`pilot2_checks.py` (checks, passed on the coordinator).

- **Task and models**: as pilot 1 (L = 12, 24 keys, 24 fillers, values {B, E}; attn2 two attention-only layers,
  20,480 parameters; shift1 one layer plus a previous-token embedding, 15,552). Float64, d_model 64, d_head 32.
- **New sampler**: two sources placed as in pilot 1, then a fair coin picks which one matches the query, so
  (p_m, p_o) is exchangeable (chi-square 67.0 on 71 dof against the symmetrized enumeration, `checks.json`).
- **Training**: plain SGD, constant lr, batch 128 fresh prompts per step from the stream seeded by
  seed * 1000 + 1, t = lr x step. Init: N(0, 1/fan-in), attention matrices times `init`.
- **Grid (24 runs, development seeds only)**: attn2, lr 0.1, init 1: seeds 0-9 new sampler, seeds 0-5 pilot 1's
  sampler (paired control: same seed, same init, only the sampler differs); attn2, lr 0.25, init 1: seeds 0-1 new
  sampler; shift1, lr 0.1, init 0.3: seeds 0-3 new sampler, 0-1 old sampler. Horizon t = 5,000 (attn2), 3,000
  (shift1); a run stops early once D >= 0.4 has held for 10 consecutive logs.
- **Banks (exchangeable, 1024 layouts x 8 prompts: both query choices x four value assignments)**: discovery seed
  2111 (gain g, growth decomposition, with D and L on this one fixed bank), selection seed 2121 (C, D, routing,
  patching). Pilot 1's selection bank (202) is also read for D_old. Bank 3131 is reserved for step 4's fresh seeds.
- **Logged every 100 steps**: C, D, SE (over layouts) and probe loss on the selection bank; D_old; the gain matrix
  and g, lambda = 2g, D_lin on the discovery bank; the growth decomposition per fine group (L1 Q/K, L1 V/O, final
  Q/K, final V/O, token embedding, positional embedding, previous-token embedding, readout) and per coarse group
  (layer1, final_qk, final_vo, emb_readout; positional embeddings counted in emb_readout), each split into
  self = 2 e_D |grad_b D|^2, cross = 2 e_C <grad_b D, grad_b C> and resid; every fifth log, the validation against
  full-gradient steps eta = 0.1 and 0.01 on the discovery bank; for attn2, rho_tm, attention j -> predecessor and
  j -> comparison key, attention from every value position to its predecessor, the patching effects dD_patch_m and
  dD_patch_o, and pilot 1's routing index on pilot 1's bank (same resampling seed as pilot 1).
- **Checkpoints** at every log while D < 0.3, and at the last step.

## Inputs

None; prompts are generated from fixed seeds.

## Commands

From the project root.

1. checks: `set -euo pipefail; uv run --frozen python -m studies.induction_attention.tf_checks; uv run --frozen python -m studies.induction_attention.pilot2_checks`
2. grid: `set -euo pipefail; uv run --frozen python -m studies.induction_attention.pilot2 grid --jobs 24; uv run --frozen python -m studies.induction_attention.pilot2 export --out $EXP_DIR/results`

## Expected outputs

- `runs/induction_attention/pilot2/<model>_s<seed>_lr<lr>_init<init>_<exch|old>/`: `log.jsonl`, `meta.json`,
  checkpoints (about 170 kB each, up to about 250 per run, so about 1 GB in all), `done` or `diverged`.
- `$EXP_DIR/results/pilot2/`: copies of every `log.jsonl` and `meta.json` (about 1-2 MB per attn2 run).

## Controls

- Paired sampler control: attn2 lr 0.1 seeds 0-5 and shift1 seeds 0-1 under both samplers.
- shift1 at init 0.3 is the reference in which lambda = 2g matched the measured rate in pilot 1.
- Key-blind check: a key-blind network, step 0's Bayes predictor and a random positional table all have D = 0
  exactly on the exchangeable bank (`checks.json`).
- Growth decomposition validated against full-gradient steps (relative error 3.8e-6 at eta = 1e-4, linear in eta, on
  random nets in the checks; and at every fifth log during training).

## Success and failure criteria

Exploratory; the outcomes are descriptive. Reported per setting with n and range: onset time to D* = 0.05 and to
0.25 (censored runs counted), the median measured forward log-slope of D over 2g at logs with 0.001 < D < 0.05
before onset (also with floors 0.002 and 0.005), the median retrospective forecast log(D*/D)/(2g) over the actual
time to D*, the time courses of rho_tm, attention to the predecessor and dD_patch_m against D, and the growth
decomposition at pre-onset logs with its validation. "The excess goes away" means the median slope/2g of the new
sampler attn2 runs falls below 1.5 (pilot 1's shift1 init 1 runs, with large factors, were at 2.0 to 2.5). The
run itself failed if the checks fail or more than half of the attn2 runs diverge or raise.

## Time and cost

Coordinator (loaded 2-vCPU host, 1 thread): about 5 s per 100 attn2 steps including one log (about 4 s for the
readouts). attn2 at lr 0.1 reached D = 0.4 by about t = 2,000 in pilot 1, so a run is about 20,000 steps and 200
logs, about 17 min at coordinator speed; a run that never learns goes to 50,000 steps, about 42 min. shift1 is
shorter. 24 processes on 32 vCPUs: about 20-45 min plus 10 min setup. A 32-vCPU CPU pod is about $0.96/h, so about
$0.5-1; cap 2 h, budget $2.5. If the first 10 minutes project past 1.5 h, stop the old-sampler shift1 runs first,
then the lr 0.25 runs (recorded as an amendment).

## If something fails

- Checks fail: stop and finish the worker; nothing else runs.
- A run raises: logged to `failures.txt`; the others continue. A diverged run writes `diverged` and stops.
- At the cap, logs and checkpoints are on disk up to the last log; a stopped run is censored at its last log.

## Fixed rules

- Development seeds 0-9 only. No model seed >= 10, no bank 303 or 3131.
- Pilot 1's sampler and routing probe remain reproducible (`tf.sample(exch=False)` and `tf.routing` unchanged; the
  old sampler's stream and the old index on a fixed model were compared byte for byte before and after the edit).

## Questions asked before launch

From the session brief for pilot 2 (2026-12-06). The user's instruction on passing the theory agent's assessment
on, verbatim: "theory agent's assessment. continue". The user's budget decision for this round, verbatim, in reply
to the costed plan: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each
stage". This session's allotment is $14.78 of the $30 round cap; the brief asks to stop and write down why if pilot
2 heads past $6. This covers launching this definition.

## Review

skipped: exploratory development-seed run with no preregistered claim; the claim-bearing step 4 prediction is
committed separately before its branches run.

## Amendments

None.

## Outcome

Done (exploratory; "supported" in orch's field means the run answered its descriptive questions). Write-up: `../README.md`.

- Checks passed on the worker; 24/24 runs finished, none diverged or raised, none censored.
- Step 1: attn2 lr 0.1 median slope / 2g 2.85-4.0 (new sampler, 10 seeds) vs 2.95-4.0 (old, 6 paired seeds);
  onset times per seed nearly unchanged. The excess does not go away (criterion: below 1.5).
- Step 2: rho_tm 0.497-0.513 through D* = 0.05; patching removes 1.25-1.53 x D at D = 0.002.
- Step 3: logged snapshot decomposition validated against full-gradient steps but too noisy to attribute; replaced
  by the path attribution (`../path/EXPERIMENT.md`).
- Cost: about 57 min on a 32-vCPU CPU worker, about $0.81 (orch estimate) of the $2.5 budget.
