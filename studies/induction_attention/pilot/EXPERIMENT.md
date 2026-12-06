---
name: attn-pilot
title: Stage 4a pilot: does a two-layer attention-only transformer have an eligible window for the TTN growth law?
status: done
gpu: NVIDIA A40,NVIDIA L40S
count: 1
min_gpu_gb:
hours: 2
budget_usd: 2.5
disk_gb: 40
data:
secrets:
approved_utc: 2026-12-06T21:58:30Z
result: not-supported
finished_utc: 2026-12-06T22:24:40Z
writeup: studies/induction_attention/README.md
---

# Stage 4a pilot: does a two-layer attention-only transformer have an eligible window for the TTN growth law?

## Question

The follow-up brief (`studies/induction_dynamics/followup/BRIEF.md`, section 4) asks whether the TTN learning law,
D growing at lambda = 4 s_D g from the local form D ~ g u w, forecasts the onset of selective copying in an ordinary
two-layer attention-only transformer. That test is only meaningful at a checkpoint where the form applies. This pilot,
on pilot seeds only, asks: does the two-layer model reach onset at all; does it first develop predecessor routing and
then selective copying; and is there a window in which D is small and growing, the factors are small and comparable,
other channels supply little background D, and a matching-weakening intervention preserves routing and C? It is a gate:
if not, stage 4b does not run and the ineligibility is the result.

## Hypothesis

No strong prior. Induction in small transformers usually forms abruptly, with the previous-token head and the induction
head growing together, which would leave no window in which routing exists while D is still small; that would make the
model ineligible. The shifted-key positive control has routing built in and should show a window; the one-layer
comparator should never develop selective copying (D stays near 0), since it cannot read a value's predecessor.

## Method

Code: `studies/induction_attention/tf.py` (task, models, readouts), `pilot.py` (training, logging, grid),
`tf_checks.py` (correctness checks, passed on the coordinator).

- **Task.** Sequences of L = 12 tokens: two key-value sources at random non-overlapping positions (order and lag
  random), fillers elsewhere, and a final query equal to one source's key. Keys from 24 key tokens (the two keys differ),
  fillers from 24 filler tokens, values from {B, E} = {-1, +1} independently per source. Label y = matching value.
- **Output and objective.** Scalar margin F = z_E - z_B at the last position; half-MSE (1/2)E[(F - y)^2]. With
  X = v_m + v_o, Z = v_m - v_o: C = E[XF]/2 (unconditional copying), D = E[ZF]/2 (selective copying), and the loss is
  exactly e_C^2 + e_D^2 + (1/2)E[r^2], the bridge's two-source normalization, so the growth law is lambda = 4 s_D g =
  2g with s_D = 0.5.
- **Models** (no MLP, no LayerNorm, causal softmax, one head per layer, d_model 64, d_head 32, learned positions,
  float64): `attn2` two layers (20,480 parameters, the model under test); `shift1` one layer plus a learned embedding
  of the previous token (15,552; the shifted-key positive control); `attn1` one layer (12,288; the comparator).
  Init: N(0, 1/fan_in) for every matrix, with the attention matrices multiplied by `init` in {1.0, 0.3}.
- **Training.** Plain SGD, constant learning rate lr in {0.1, 0.25} (lr = 0.5 diverged for 3 of 4 seeds in a
  150-step check on the coordinator), no momentum or weight decay, batch 128 fresh i.i.d. prompts per step from the
  stream seeded by (seed, 1). Time t = lr x step. Horizon t = 10,000 for attn2, 3,000 for shift1 and attn1.
- **Pilot seeds** 0 and 1 for every (model, lr, init): 24 runs. Seeds >= 10 are reserved for stage 4b and are not
  trained here.
- **Logged every 100 steps** (checkpoints every 1000): C, D and their family-level standard errors on the selection
  bank (1024 families x 4 value assignments, seed 202); probe loss; the gain matrix G = dD/dM of the last layer's score
  form on the discovery bank (seed 101), its top singular value sigma_1, g = sigma_1/sqrt(d_head), lambda = 2g, the
  factors u = |W_Q^T p|, w = |W_K^T q| along the top singular pair, their cosine, the top-mode contribution D_top and
  the bilinear prediction D_lin = <G, M>; for attn2, the causal predecessor-routing index rho (resample the key before
  the matching value vs. an earlier filler; change in layer-1 output at the value position; 0.5 position-blind, 1 a
  pure predecessor head) and the layer-1 attention weight from the value to its predecessor. The evaluation bank
  (seed 303) is not used in the pilot.

## Inputs

None beyond the code; data are generated on the fly from fixed seeds.

## Commands

From the project root.

1. timing: `set -euo pipefail; nvidia-smi || true; uv run --frozen python -m studies.induction_attention.pilot timing --jobs $ORCH_CPUS`
   (300 attn2 steps per process at 1, ORCH_CPUS/2 and ORCH_CPUS processes, on CPU and on the GPU).
2. checks: `set -euo pipefail; uv run --frozen python -m studies.induction_attention.tf_checks`
3. grid: `set -euo pipefail; uv run --frozen python -m studies.induction_attention.pilot grid --jobs $ORCH_CPUS --device auto; uv run --frozen python -m studies.induction_attention.pilot export --out $EXP_DIR/results`
   (`auto` picks the device with the higher aggregate steps/s at ORCH_CPUS processes from step 1.)

## Expected outputs

- `runs/induction_attention/pilot/<model>_s<seed>_lr<lr>_init<init>/`: `log.jsonl`, `meta.json`, `ckpt_<step>.pt`
  (about 170 kB each; at most 17 MB per run, about 250 MB in all), and `done` or `diverged`.
- `$EXP_DIR/results/`: copies of every `log.jsonl` and `meta.json` (about 1 MB per attn2 run), `timing/timing.json`,
  and `pilot/failures.txt` if any run raised.

## Controls

- `shift1` (routing supplied) is the positive control for the growth law; `attn1` is the comparator that cannot do
  selective copying (its D should stay within noise of 0; a clear rise would point to a bug or a positional shortcut).
- Correctness checks (`tf_checks.py`): data invariants, the exact C/D projection and loss decomposition, G against a
  finite difference (1.8e-14), the perturbation gain against G (0.3%), causality.
- Two seeds per setting; the analysis reports both.

## Success and failure criteria

Analysis on the coordinator from the logs and checkpoints, after collection (`pilot_analysis.py`, written before the
results are read). A logged step of an attn2 run is **eligible** if all of these hold:

1. **Copy plateau**: |C - 0.5| <= 0.05.
2. **Predecessor routing present**: rho >= 0.8.
3. **D small, positive and growing**: 3 SE < D <= 0.01 (one fifth of D* = 0.05), and the least-squares slope of
   log D over the preceding 5 logs is positive.
4. **Local form**: (a) both factors small, u and w each at most half of their value at the first log with D >= 0.25
   (or at the horizon if D never reaches 0.25), and comparable, 0.5 <= u/w <= 2; (b) little background, the top mode
   accounts for at least 75% of D, |D - D_top| <= 0.25 D on the discovery bank.
5. **Intervention** (at the nearest saved checkpoint, on the coordinator): scaling the top-mode coordinates of W_Q and
   W_K by 1/sqrt(10) lowers D by at least a factor 5, changes C by at most 0.02 and rho by at most 0.02.

A (lr, init) setting is **eligible** if both attn2 pilot seeds have a run of at least 3 consecutive eligible logs.
The pilot **passes** if at least one setting is eligible; stage 4b then uses the eligible setting with the larger lr
(then the larger init). It **does not pass** if no attn2 run reaches D* = 0.05 within the horizon ("never reaches
onset") or none has an eligible window ("no window"); the counts per criterion are reported either way. The pilot run
itself **failed** if the checks fail, or if more than half of the attn2 runs diverge or raise.

Also reported, not gating: per run, the time to D* = 0.05 and to 0.25; the measured log-slope of D against lambda = 2g
at every log; a retrospective forecast log(D*/D)/lambda from every log against the actual crossing (pilot seeds, the
ordinary trajectory); the same for shift1; attn1's maximum |D|.

## Time and cost

Coordinator timing (slow 2-vCPU host, 1 thread): 10.5 ms per attn2 training step at batch 128, 0.77 s per log
(readouts, gain matrix, routing), so about 18 ms per step at a log every 100 steps. Total work: attn2 4 runs x 100k
steps + 4 x 40k, shift1/attn1 8 x 30k + 8 x 12k = 896k steps, about 4.5 CPU-hours at coordinator speed. On an A40 pod
with about 8-16 CPU cores and one process per core, that is 20-40 minutes, plus about 10 minutes of setup. Peak GPU
memory if the GPU is chosen: well under 1 GB per process. Cap 2 h; at most $1.18 on an A40 or $2.18 on an L40S.
If the timing step projects more than 1.5 h for the grid, drop init = 0.3 for attn1 and shift1 first, then attn2's
lr = 0.1 runs to t = 5,000.

## If something fails

- A diverged run writes `diverged` and stops; it is reported, not rerun with other settings.
- A run that raises is logged to `failures.txt`; the others continue.
- At the cap, logs and checkpoints are on disk up to the last log, so a stopped run is reported as censored at its
  last logged t.
- If the checks fail on the worker, stop and finish the worker; nothing else runs.

## Fixed rules

- Pilot seeds only (0, 1). No seed >= 10, and no evaluation bank (seed 303), is touched.
- The eligibility criteria above are not changed after the logs are read; if they turn out to be ill-posed, that is
  reported and the pilot counts as not passed for this round.

## Questions asked before launch

From the session brief (2026-12-06), the user's reply to a costed plan, quoted verbatim: "1. budget: $30 / 2. yep add
them / 3. go ahead and parallelize / 4. yeah push after each stage". In that plan: (1) a $30 spending cap for the whole
round, of which this session's allotment is $15 (pilot a few dollars at most); (2) five new tree seeds (the other
session's work); (3) two sessions in parallel; (4) push the branch after each stage. This covers launching this
definition; no further questions needed.

## Review

skipped: this is a gate pilot on pilot seeds with no prospective claim; the protocol that carries the claims (stage
4b) will be frozen and reviewed before any held-out run.

## Amendments

None.

## Outcome

Does not pass (not-supported); stage 4b does not run. Write-up: `studies/induction_attention/README.md`.

- Onset: attn2 reaches D* = 0.05 in 4/4 runs at init 1 (t = 1180 to 1600), 0/4 at init 0.3 (censored at t = 10,000).
- Criterion 2 (routing) fails at every small-D log: rho <= 0.62 while D is small and growing; rho reaches 0.8 only
  50-100 time units after D* (D = 0.16 to 0.23 by then).
- Criterion 4b (background, top mode >= 75% of D) fails in every run including the positive control; the criterion
  was ill-posed (flat spectrum of G); reported, not changed, per the fixed rules.
- Criterion 5 (intervention) never reached. 0 of 8 attn2 runs have an eligible log.
- Controls: attn1 |D| <= 4e-4 in 8/8; shift1 reaches D* in 8/8. No divergence, no failures.
- Cost: one A40 worker, 22 min, about $0.22 of the $2.5 budget.
