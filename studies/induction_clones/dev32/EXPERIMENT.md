---
name: clones-dev32
title: Clone experiment stage 1: width-32 development (LR grid, ordinary-run spread, reduced-model forecasts)
status: done
cpu: 32
count: 1
hours: 3.5
budget_usd: 3.5
disk_gb: 40
data:
secrets:
approved_utc: 2026-12-07T14:33:25Z
result: supported
finished_utc: 2026-12-07T21:56:12Z
writeup: studies/induction_clones/DEV.md
---

# Clone experiment stage 1: width-32 development (LR grid, ordinary-run spread, reduced-model forecasts)

> The definition of one experiment on a GPU worker. Whoever drives the worker follows it as written and changes it only under "Amendments". Replace every `<fill: ...>`; write "none" where a section doesn't apply.
>
> The block above is the launch contract: `gpu` lists GPU types in order of preference (or use `cpu: 4` for a CPU worker), `min_gpu_gb` skips any listed type with less memory per GPU (leave it empty to allow all), `hours` is the hard time cap, `budget_usd` is the most this may cost, `data` names the tars to unpack from the global volume, and `secrets` names the `.env` entries the job needs. Lists are comma-separated.

## Question

Stage 1 of the clone experiment (`studies/induction_clones/BRIEF.md`, session brief in `SESSION.md`): on the width-32 development trunks (seeds 0-7, the earlier rounds' checkpoints), which plain-SGD learning rate trains the ordinary arm and both clones (gamma = 1/2, 2) stably to D*, how variable is the D* crossing across minibatch streams, and how does the nine-coordinate reduced model behave (bank-size and solver convergence)? Everything here is development: it fixes the rules that `PREREG.md` will lock before any held-out seed is trained.

## Hypothesis

Exploratory, no hypothesis is scored here. Expectations: from the fork checkpoint (update 800 or 900, D about 0.3 D*) ordinary SGD at LR 0.1 reaches D* after roughly 800 updates (the follow-up's stage 3); the gamma = 2 arm multiplies the root's step by 4, and its restricted sharpness at seed 0's fork (about 19 in gradient-flow units, so eta x lambda = 1.9 at LR 0.1) is near SGD's stability edge, so LR 0.1 and 0.2 may destabilize it. On the coordinator (seed 0, 2,048-example prediction bank) the reduced flow levels off near D = 0.37 D* by t = 20 and never reaches D*.

## Method

- Fork rule on the saved trunks (spacing 100 updates, selection bank seed 70,001): first checkpoint with 0.25 D* <= D < D*; it gives 800 for seeds 0, 1, 3-7 and 900 for seed 2 (`results/dev_fork.json`, computed on the coordinator).
- Arms from each fork checkpoint (`arms.py`): ordinary (g1), clones g0.5 and g2 (A = W[2][0] -> gamma A, root C -> C / gamma), orthogonal rotation control (rot); fresh plain SGD (no momentum, no weight decay, constant LR), identical minibatches across arms from stream seed 9,100,000 + 1000 seed + stream. LR grid 0.05, 0.1, 0.2 on stream 1 with all four arms; streams 2-4 with g1, g0.5, g2 at LR 0.05 and 0.1 (ordinary-run spread and paired-delay spread). Horizon t = 250 gradient-flow units (5,000 / 2,500 / 1,250 updates). An arm stops early once 20 consecutive logged D are >= 1.25 D*. Logged: scoring-bank (seed 70,003) C, D every t = 1; held-out cross-entropy (the process's 20,000-example diagnostic set) every t = 5; minibatch loss averaged per logging interval; on stream 1 the subspace diagnostic every t = 10.
- Forecasts from each fork checkpoint (`forecast.py`, float64): exact initial rates, the reduced model (prediction bank 8,192 draws seed 70,004, discovery bank seed 70,002, basis tolerance 1e-6, LSODA rtol 1e-6, atol 1e-9) and its linearized-logit variant for gamma = 1/2, 1, 2 to t = 250, read out every 0.5 to t = 50 and every 2.5 after. Convergence on seeds 0 and 1 (nonlinear flow only): rtol 1e-5 and 1e-7 at 8,192; banks 2,048 and 16,384 at rtol 1e-6.

## Inputs

No data tars. The eight development fork checkpoints (`runs/induction_dynamics/seq/retrieval_tree32_s{0,1,3,4,5,6,7}/ckpt_800.pt` and `retrieval_tree32_s2/ckpt_900.pt`, about 45 MB, git-ignored, read-only), sent with `orch push` right after launch.

## Commands

From the project root.

0. On the coordinator after launch: `orch push $id runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s1/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s2/ckpt_900.pt runs/induction_dynamics/seq/retrieval_tree32_s3/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s4/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s5/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s6/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s7/ckpt_800.pt`
1. checks: `set -euo pipefail; mkdir -p $EXP_DIR/results; uv run --frozen python -m studies.induction_clones.checks --ckpts 0:800 --n_pred 1024 --out $EXP_DIR/results/stage0_worker.json > $EXP_DIR/results/stage0_worker.log 2>&1; uv run --frozen python -m studies.induction_clones.driver list dev --out $EXP_DIR/results | tail -1`
2. run: `set -euo pipefail; uv run --frozen python -m studies.induction_clones.driver dev --out $EXP_DIR/results --procs 12 --threads 2 --fprocs 8 --fthreads 1 > $EXP_DIR/results/driver.log 2>&1`
3. `orch finish $id`.

## Expected outputs

`$EXP_DIR/results/arms/` (240 JSONs, about 10-40 kB each), `$EXP_DIR/results/forecasts/` (16 JSONs, about 0.2-1 MB each), `logs/`, `driver.log`, `stage0_worker.json`.

## Controls

Within each seed and stream the arms share the starting function, the minibatches and the optimizer; the rotation control is function-identical and preserves Euclidean geometry, so it must track the ordinary arm (a check of the arm code on the worker). Stage 0's exact checks are rerun on the worker in step 1.

## Success and failure criteria

The run succeeds if it produces the 240 arm runs and 16 forecasts (or reports each missing one). Development decisions, fixed now and applied in PREREG.md (see Fixed rules). The run fails if the checks in step 1 fail.

## Time and cost

Coordinator timing at 1 thread: one scoring-bank evaluation 1.2 s, one width-32 update 48 ms (6 ms on the earlier 22-thread worker), one 2,048-draw reduced-model gradient 0.45 s; the reduced flow took about 400 gradient calls to t = 150. Earlier worker measurements (16 processes x 2 threads): about 1.5 s per held-out evaluation. An arm run logs at most 250 D evaluations plus about 50 cross-entropy and 25 subspace evaluations; with early stopping most end near t = 120-180, about 4-6 min each, so 240 runs on 12 processes take about 100 min. Forecasts (8 primary with the linear variant, 8 convergence runs) on 8 single-thread processes: about 60-90 min, in parallel with the arms. Total about 2-2.5 h with setup, $2.0-2.4 at $0.96/h; cap 3.5 h, budget $3.5. If after 45 min fewer than 60 arm runs are done (1.5 times slower than planned), the LR 0.2 runs are stopped and reported as not run (amendment).

## If something fails

- Checks fail: stop, finish, report.
- A task raising: the driver records it and continues; rerunning the same command skips finished tasks.
- Time running out: `orch finish --stop-jobs`; every task saves as it ends, so only runs in progress are lost and reported missing.
- Spend: nothing is launched that would take this session past its $12 allotment.

## Fixed rules

Decided before any development arm runs (and recorded here before launch):
- LR rule: an arm is *stable* if every logged held-out cross-entropy is finite and at most 0.05 nats above its value at the fork. The continuation LR eta is half the largest grid LR at which every arm (g0.5, g1, g2, rot) is stable on every development seed and stream, provided the ordinary arm reaches D* within the horizon at eta on all 8 seeds; if that needs a grid value below 0.05 (that is 0.025), it is run as a follow-up phase under an amendment. The factor of two is a stability margin for the clones' fourfold block steps and for the untested width 64. If no grid LR is stable for all arms, the stage-1 gate fails and the write-up says so.
- Bond, gammas, banks and seeds, fork rule and spacing as in Method.

## Questions asked before launch

- The user, verbatim, on the round's budget: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each stage". Of the $30, $6.50 had been spent, $7 is held back, and this session's allotment is $12 (planning session's brief). The brief authorizes launching workers within that allotment without further questions, since the user may be away.

## Review

skipped: a development run whose outputs are exploratory by design; the decisions it informs are locked in PREREG.md, which is reviewed by an independent subagent before any held-out seed runs.

## Amendments

**1. 2026-12-07 15:40 UTC (worker running; no forecast had finished).** The single-thread forecasts run about three times slower than planned under the full arm load (no gamma finished in 45 min, against about 17 min per gamma measured on the coordinator), so the eight convergence forecasts queued behind the primaries would end after the 3.5 h cap. They are skipped in the driver's queue (placeholder files, deleted afterwards) and rerun once the arm runs have finished, as one step with 3 threads per process and t_end = 100 instead of 250 (every development flow levels off well before t = 100 on the coordinator, and the ordinary arm crosses D* near t = 50 at LR 0.05): `uv run --frozen python -m studies.induction_clones.driver dev_conv --out $EXP_DIR/results --procs 8 --fthreads 3` (removes the placeholders, then runs the eight). The primary forecasts (8,192 draws, rtol 1e-6, t_end 250) are unchanged.

**2. 2026-12-07 16:26 UTC.** The eight primary forecasts had not finished one gamma in 95 min on single threads under the arm load, and at that pace neither they nor the convergence set could finish before the cap (18:08). They were stopped (killed at 16:26, logged as FAILED rc=-15 in `results/driver.log`), which also frees CPU for the arm runs. All 16 forecasts move to a second worker, `../devfc32/EXPERIMENT.md`, on a GPU in float64. This worker is finished as soon as the 240 arm runs are done, so they are collected before the cap.

<!-- Each change made during the run, with the time and the reason, recorded and committed before acting on it. -->

## Outcome

Ran on pod 98fmr2vtbjegpr (32-vCPU CPU, $3.05; a duplicate pod 81pnme1zna4j2f launched by mistake cost $0.13 and was deleted unused). All 240 development arms (the LR grid on stream 1 with all four arms, and streams 2-4 at LR 0.05 and 0.1, as defined above) finished and were collected before the 3.5 h cap; the summary is `results/dev_summary.json`. The reduced-model forecasts did not finish one gamma in 95 minutes on CPU under arm load (amendments 1-2), were stopped, and moved to `devfc32/`. Findings are in `../DEV.md`: LR 0.2 destabilized gamma = 2, 0.1 did not, so the locked eta = 0.05; the clones separate in the order gamma = 1/2 first, gamma = 2 last on every seed and stream (Delta = -80 to -626 updates); the rotation control matches the ordinary arm.

- Criterion: met (240 arm runs produced; the 16 forecasts reported missing here and produced by `../devfc32/`). Cost $3.05 plus $0.13 for the duplicate pod. Write-up: [`../DEV.md`](../DEV.md).
