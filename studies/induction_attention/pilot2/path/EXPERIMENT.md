---
name: p2-path
title: Pilot 2 step 3: growth of D attributed to parameter groups along the replayed SGD path
status: done
cpu: 32
count: 1
hours: 1.5
budget_usd: 1.5
disk_gb: 40
data:
secrets:
approved_utc: 2026-12-06T23:54:13Z
result: supported
finished_utc: 2026-12-07T00:34:18Z
writeup: studies/induction_attention/pilot2/README.md
---

# Pilot 2 step 3: growth of D attributed to parameter groups along the replayed SGD path

## Question

Which parameter group supplies the growth of selective copying D before onset in the two-layer model, and how much of
it lies outside the final layer's Q/K (the channel the fixed-gain law lambda = 2g describes)? The retrain run
(`../retrain/EXPERIMENT.md`) logged the gradient-flow decomposition -<grad_b D, grad_b L> at every log, but at a
single SGD iterate those terms fluctuate by tens of times 2gD from log to log (the loss gradient at an iterate
carries a restoring component from the iterate's own random deviation), so window means are too noisy to attribute
the growth (`pilot2_analysis.py`, `pilot2_avg.py`). The second-order SGD term is negligible (`pilot2_sgd2.py`:
0.08 +- 0.04 times 2gD for the full step, about 0 per group, at seed 0's first checkpoint with D >= 0.002), so SGD
tracks gradient flow and the drift can be attributed along the path.

## Hypothesis

Exploratory. The retrain logs suggest final Q/K supplies about 2gD (1.0 times, stable), layer 1 about 1.0 times 2gD,
and final V/O and embeddings/readout the rest, against a measured growth of about 2.5 times 2gD (window D from 0.001
to 0.02).

## Method

`pilot2_path.py`: for each run, load the first saved checkpoint with D_disc > 0.001, restore its data-stream state,
and replay the trunk's SGD (same model, lr 0.1, batch 128, same sampler) to the first log with D_disc >= 0.05. At
every step compute grad D on the first 256 layouts (2048 prompts) of the discovery bank (seed 2111) and add
-lr <grad_b D, g_b> to group b, where g is the minibatch gradient actually applied. Fine groups: L1 Q/K, L1 V/O,
final Q/K, final V/O, token embedding, positional embedding, previous-token embedding (shift1), readout; coarse
groups as in step 3 (positional embedding counted in embeddings/readout). Reported: the cumulative attribution per
group, its closure against the actual change of D (second order), and both against the fixed-gain integral
int 2gD dt (g from the trunk's logs). Runs: attn2 lr 0.1 init 1 exchangeable seeds 0-9 and old-sampler seeds 0-5,
shift1 lr 0.1 init 0.3 exchangeable seeds 0-3 (20 runs, development seeds).

## Inputs

The 20 start checkpoints plus the 20 sgd2 checkpoints (about 170 kB each) from the retrain run, sent to the worker after launch with
`orch push <id> <paths>` (they are git-ignored); the retrain logs in `../retrain/results/pilot2/` (committed).

## Commands

From the project root, after `orch push` of the start checkpoints.

1. checks: `set -euo pipefail; uv run --frozen python -m studies.induction_attention.pilot2_checks`
2. path: `set -euo pipefail; mkdir -p $EXP_DIR/results/per_run; for t in TAGS; do uv run --frozen python -m studies.induction_attention.pilot2_path --runs $t --out $EXP_DIR/results/per_run/$t.json > $EXP_DIR/results/per_run/$t.log 2>&1 & done; wait; uv run --frozen python -m studies.induction_attention.pilot2_path --merge $EXP_DIR/results/per_run/*.json --out $EXP_DIR/results/path.json`
   Concurrently (same job, started before the `wait`), the second-order SGD term for each attn2 exchangeable seed s
   in 0-9: `uv run --frozen python -m studies.induction_attention.pilot2_sgd2 --K 64 --runs attn2_s${s}_lr0.1_init1_exch --out $EXP_DIR/results/per_run/sgd2_s$s.json &`, merged at the end with `pilot2_sgd2 --merge $EXP_DIR/results/per_run/sgd2_s*.json --out $EXP_DIR/results/sgd2.json`.
   with TAGS = `attn2_s0_lr0.1_init1_exch attn2_s1_lr0.1_init1_exch attn2_s2_lr0.1_init1_exch attn2_s3_lr0.1_init1_exch attn2_s4_lr0.1_init1_exch attn2_s5_lr0.1_init1_exch attn2_s6_lr0.1_init1_exch attn2_s7_lr0.1_init1_exch attn2_s8_lr0.1_init1_exch attn2_s9_lr0.1_init1_exch attn2_s0_lr0.1_init1_old attn2_s1_lr0.1_init1_old attn2_s2_lr0.1_init1_old attn2_s3_lr0.1_init1_old attn2_s4_lr0.1_init1_old attn2_s5_lr0.1_init1_old shift1_s0_lr0.1_init0.3_exch shift1_s1_lr0.1_init0.3_exch shift1_s2_lr0.1_init0.3_exch shift1_s3_lr0.1_init0.3_exch`.

## Expected outputs

`$EXP_DIR/results/sgd2.json` (second-order SGD term per group at the first checkpoints with D_sel >= 0.002 and
>= 0.005, K = 64 minibatches each); `$EXP_DIR/results/path.json` (per run: per-log cumulative attributions, replayed and logged D, summary; about
100 kB per run), `results/per_run/*.json` and `*.log`.

## Controls

- Closure: the summed first-order attribution against the actual change of D along the replay (second order).
- Replay fidelity: the replayed D against the trunk's logged D at every log (they differ by the bank subset and by
  floating-point differences between machines).
- shift1 (routing built in, no layer 1) as the reference where lambda = 2g held: its final Q/K attribution should be
  near int 2gD.

## Success and failure criteria

Exploratory. The run succeeds if all 20 replays (and the 10 sgd2 estimates) reach D_disc >= 0.05 or their last trunk log, with closure within
5%. It failed if the checks fail or more than 4 replays raise.

## Time and cost

Coordinator, 1 thread: 0.13 s per replayed step (2048-prompt bank). A replay is about 2,500-4,500 steps, so about
6-10 min at coordinator speed; on the retrain worker, processes ran about 1.8 times slower than the coordinator at
24 processes, so about 10-20 min with 20 processes on 32 vCPUs, plus about 10 min setup. About $0.5 at $0.96/h;
cap 1.5 h, budget $1.5. Nothing is dropped: the whole job fits several times inside the cap.

## If something fails

- Checks fail: stop and finish the worker.
- A replay raises: its log shows why; the others continue; it is reported, not retried with other settings.
- At the cap: per-run files are written only at the end of each replay, so an unfinished replay is lost and
  reported as such.

## Fixed rules

Development seeds and the retrain run's checkpoints only; no bank 303 or 3131; no new training beyond the replays.

## Questions asked before launch

From the session brief for pilot 2 (2026-12-06). The user's instruction on passing the theory agent's assessment
on, verbatim: "theory agent's assessment. continue". The user's budget decision for this round, verbatim, in reply
to the costed plan: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each
stage". This session's allotment is $14.78; spent so far about $0.9 (retrain worker). This covers launching this
definition.

## Review

skipped: exploratory replay on development seeds; no preregistered claim.

## Amendments

None.

## Outcome

Done (exploratory). Write-up: `../README.md`.

- 20/20 replays reached D_disc >= 0.05 with closure 0.2-1.7%; 10/10 second-order estimates done.
- attn2 (new sampler): actual growth 2.01 x int 2gD; final Q/K 0.46, layer 1 0.45, final V/O 0.20,
  embeddings+readout 0.85. shift1: 1.01, final Q/K 0.55. Second-order SGD term <= 0.047 x 2gD.
- Cost: about 25 min, about $0.27 (orch estimate) of the $1.5 budget.
