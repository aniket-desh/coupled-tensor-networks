---
name: clones-held
title: Clone experiment stages 2-3: held-out width 32 (seeds 8-15) and width 64 (seeds 0-7), forecasts before arms
status: done
gpu: NVIDIA A40,NVIDIA L40S
count: 1
min_gpu_gb: 40
hours: 5
budget_usd: 5.5
disk_gb: 60
data:
secrets:
approved_utc: 2026-12-07T18:46:18Z
result: not-supported
finished_utc: 2026-12-07T21:56:11Z
writeup: studies/induction_clones/README.md
---

# Clone experiment stages 2-3: held-out width 32 (seeds 8-15) and width 64 (seeds 0-7), forecasts before arms

> The definition of one experiment on a GPU worker. Whoever drives the worker follows it as written and changes it only under "Amendments". Replace every `<fill: ...>`; write "none" where a section doesn't apply.
>
> The block above is the launch contract: `gpu` lists GPU types in order of preference (or use `cpu: 4` for a CPU worker), `min_gpu_gb` skips any listed type with less memory per GPU (leave it empty to allow all), `hours` is the hard time cap, `budget_usd` is the most this may cost, `data` names the tars to unpack from the global volume, and `secrets` names the `.env` entries the job needs. Lists are comma-separated.

## Question

Stages 2 and 3 of the clone experiment, exactly as [`../PREREG.md`](../PREREG.md) (committed and reviewed before this worker launches): from one early checkpoint of each held-out trunk, do the nine-coordinate reduced model's forecasts predict the paired onset delay T_1/2 - T_2 of the function-identical clones, at width 32 (seeds 8-15, 471,552 parameters) and, with nothing refitted, at width 64 (seeds 0-7, 3,712,000 parameters)?

## Hypothesis

PREREG.md section 7 (three separately scored claims: the exact initial slope, the finite-time forecast at width 32, the transfer to width 64). On the development seeds the reduced flow levelled off at D = 0.29-0.43 D* for every gamma and never reached D*, while the actual clones crossed with gamma = 1/2 first and gamma = 2 last by 80-626 updates (`../DEV.md`), so the development expectation is that the finite-time forecast makes no crossing prediction.

## Method

PREREG.md sections 1-6, unchanged: trunks with the first round's configuration on the GPU to the online fork rule; from each fork checkpoint, the exact rates (prediction and rate banks), the reduced model and its linearized variant (float64, LSODA rtol 1e-5, t_end 250) and the slope extrapolation, committed and pushed before any arm; then four arms per triggered seed (ordinary, gamma = 1/2, 2, rotation), plain SGD at eta = 0.05 for 5,000 updates on stream 1; scoring by `score.py`. Width 64 starts after the width-32 scores are committed.

## Inputs

No data tars. For the smoke test only, the development checkpoint `runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_800.pt`, sent with `orch push` after launch. The held-out trunks are trained here and kept under `runs/induction_clones/` (git-ignored; published as data).

## Commands

From the project root; `R=$EXP_DIR/results`. Steps marked (coordinator) run on the coordinator between worker steps.

0. (coordinator) `orch push $id runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_800.pt`
1. smoke and the CUDA crossing check: `set -euo pipefail; R=$EXP_DIR/results; mkdir -p $R/smoke; for a in g2 rot; do uv run --frozen python -m studies.induction_clones.arms arm --ckpt runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_800.pt --arm $a --lr 0.05 --horizon 40 --stream 1 --every 20 --ce_every 20 --sub_every 20 --n_pred 512 --device cuda --out $R/smoke/$a.json; done; for a in g1 rot; do uv run --frozen python -m studies.induction_clones.arms arm --ckpt runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_800.pt --arm $a --lr 0.05 --horizon 5000 --stream 1 --every 20 --ce_every 100 --sub_every 0 --min_stop 1300 --device cuda --out $R/smoke/dev_s0_${a}_cuda.json; done; uv run --frozen python -c "import json,sys; from studies.induction_clones import analyze as A; T=A.crossing(json.load(open(sys.argv[1])),10); Tr=A.crossing(json.load(open(sys.argv[2])),10); print('cuda crossing',T,'rot',Tr,'cpu 1002.9'); sys.exit(T is None or Tr is None or abs(T-1002.9)>51.4 or abs(Tr-T)>20)" $R/smoke/dev_s0_g1_cuda.json $R/smoke/dev_s0_rot_cuda.json`
2. width-32 trunks, slope checks, forecasts: `set -euo pipefail; R=$EXP_DIR/results; S="8 9 10 11 12 13 14 15"; uv run --frozen python -m studies.induction_clones.driver heldout trunks --r 32 --seeds $S --out $R --procs 8 --threads 1 > $R/trunks_r32.log 2>&1; uv run --frozen python -m studies.induction_clones.checks --device cuda --n_pred 8192 --paths $(ls runs/induction_clones/trunk32_s*/ckpt_*.pt) --out $R/slopes_r32.json > $R/slopes_r32.log 2>&1; uv run --frozen python -m studies.induction_clones.driver heldout forecasts --r 32 --seeds $S --out $R --procs 8 --threads 1 > $R/forecasts_r32.log 2>&1`
3. (coordinator) fetch `trunks/`, `forecasts/r32_*`, `slopes_r32.*` and the logs (`orch ssh $id 'tar cf - -C $EXP_DIR/results ...' | tar xf - -C studies/induction_clones/held/results`), commit "held-out width-32 forecasts" by pathspec and push. Its commit id is the forecast commit.
4. width-32 arms (FC = the forecast commit of step 3): `set -euo pipefail; R=$EXP_DIR/results; uv run --frozen python -m studies.induction_clones.driver heldout arms --r 32 --seeds 8 9 10 11 12 13 14 15 --out $R --procs 8 --threads 2 --forecast_commit FC > $R/arms_r32.log 2>&1`
5. (coordinator) fetch `arms/r32_*`, `python -m studies.induction_clones.score --r 32 --res studies/induction_clones/held/results`, commit and push (the width-32 result commit, and the width-32 median delay that width 64's last baseline uses).
6. width-64 trunks, slope checks, forecasts: as step 2 with `--r 64`, seeds 0-7, `trunk64_s*`, `slopes_r64`, and `--procs 4` for the forecasts (7.6 GB of GPU memory each).
7. (coordinator) as step 3 for width 64.
8. width-64 arms: as step 4 with `--r 64`, seeds 0-7, `--procs 4` and step 7's forecast commit.
9. `orch finish $id`; (coordinator) `python -m studies.induction_clones.score --r 64 --res studies/induction_clones/held/results --w32 studies/induction_clones/held/results/score_r32.json`, commit and push.

## Expected outputs

`$EXP_DIR/results/`: `trunks/r{32,64}_s*.json` (16), `slopes_r{32,64}.json`, `forecasts/r{32,64}_s*.json` (one per triggered trunk, about 0.3 MB each), `arms/r{32,64}_s*_{g0.5,g1,g2,rot}.json` (four per triggered trunk, 20-60 kB each), logs; fork checkpoints under `runs/induction_clones/trunk{32,64}_s*/` (data, about 6 MB at width 32 and 45 MB at width 64 each).

## Controls

Per seed: the ordinary arm (gamma = 1) with the same minibatches and starting function; the rotation control, function-identical with Euclidean geometry preserved, which must cross with the ordinary arm; the slope identity check at every fork; the baselines of PREREG.md section 5 on every seed.

## Success and failure criteria

The run succeeds if every trunk is trained to its fork or recorded as untriggered and every triggered seed has its forecast (committed before its arms) and its four arms, or each missing piece is reported. Scientific success criteria: PREREG.md section 7. Fails if the smoke test or the CUDA crossing check fails, or if any forecast is not committed before the arms of its width start (then that width's scores are void and reported as such).

## Time and cost

A40 measurements (`../devfc32/results/timing/`, `../DEV.md`): width-32 development forecasts took 22 min for 8 seeds sharing the GPU (float64 throughput is the limit); a width-64 float64 gradient is 6.5 times a width-32 one (0.44 against 0.067 s), so 8 width-64 forecasts need about 2-2.5 h; the rate bank adds 32 gradients per seed. Trunks: about 900 Adam updates at 10-16 ms plus a few evaluations, under 5 min per width. Arms: up to 5,000 updates at 8-13 ms with 250 evaluations at 0.03-0.1 s, about 1-3 min each, 32 per width, under 20 min per width. Coordinator stops about 10 min each. Total about 4 h; cap 5 h. At $0.59/h (A40) about $2.4, worst case $2.95; on an L40S ($1.09/h) worst case $5.45. If the width-64 forecasts run more than 1.5 times over (past 3.5 h of worker time with fewer than 6 done), the remaining width-64 seeds are reported as not forecast and get no arms (amendment), so the width-64 claim is scored on fewer seeds.

## If something fails

- Smoke fails: stop, fix on the coordinator, `orch push`, rerun step 1.
- A trunk, forecast or arm raising: the driver records it and continues; rerunning a step skips finished outputs. A forecast fixed and rerun after its width's arms have started is void.
- Cap: `orch finish --stop-jobs`; finished files are kept, the rest reported missing.
- Spend: nothing is launched that would take this session past its $12 allotment.

## Fixed rules

Everything in PREREG.md (prereg.py holds the numbers). Forecasts of a width are committed and pushed before any arm of that width starts. No LR other than 0.05 is tried at width 64. No held-out seed is replaced.

## Questions asked before launch

- The user, verbatim, on the round's budget: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each stage". This session's allotment is $12; about $3.7 is spent when this is written. The brief authorizes launching within the allotment without further questions, since the user may be away.

## Review

PREREG.md was reviewed by an independent subagent before this definition was approved (findings and changes in PREREG.md, "Review").

## Amendments

**1. 2026-12-07 19:50 UTC, during the width-64 forecasts (no width-64 arm exists).** Width-64 forecasts for seeds 0 and 1 stopped with CUDA out-of-memory errors in the linearized model's Jacobian (four forecast processes shared the A40's 44 GB; one forward-mode pass over all 8,192 draws needed a 2 GB block). `reduced.Reduced.J` now runs the forward-mode JVP over chunks of 1,024 draws; the result is identical (checked on the coordinator: maximum difference 0.0 against one pass), so the forecast algorithm is unchanged. The fix was pushed to the worker before seeds 6-7 started; seeds 0 and 1 are rerun after the first pass with `--procs 2` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (same command otherwise; finished seeds are skipped). Any other seed that fails the same way is rerun the same way.

## Outcome

Ran on pod 9uno5a8feo1djk (A40, 18:46-21:50 UTC, about $1.80), launched at `2ec54d7`; later code was sent with `orch push`. Width 32: 8 trunks forked at update 800, forecasts committed at `4076d9b` before any arm, arms and scores at `ea60c86`. Width 64: 8 trunks forked at update 700; five forecasts hit CUDA out-of-memory in the linearized Jacobian with four processes on the GPU and were rerun with a chunked Jacobian (identical numbers, amendment 1) and three processes; forecasts committed at `9f1d157` before any width-64 arm; the 32 arms ran in about 10 minutes, none unstable or censored. `orch finish` collected the results but flagged the width-64 arm files because identical copies, fetched from the finished run, were already in place; nothing was overwritten.

Result (`../README.md`, `results/score_r{32,64}.json`): claim 1 holds at all 16 forks; the clones separate with gamma = 1/2 first and gamma = 2 last on 16/16 seeds (Delta median -252 updates at width 32, -85 at width 64); the reduced model predicts no crossing on any seed, so the timing, ordering and transfer claims fail; the slope extrapolation has the wrong sign wherever it predicts.

- Run criterion: met. 16/16 trunks forked, 16/16 forecasts committed before their arms (`4076d9b`, `9f1d157`), 64/64 arms complete; nothing missing.
- Scientific criteria (PREREG.md section 7): claim 1 holds; the timing claim, ordering claim, curve ordering and the slope baseline's claim fail at both widths; the width transfer fails.
- Cost: about $1.80 against the $5.5 budget. Write-up: [`../README.md`](../README.md).
