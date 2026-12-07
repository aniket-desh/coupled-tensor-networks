---
name: clones-devfc32
title: Clone experiment stage 1b: width-32 development forecasts, convergence set and width-64 timing
status: done
gpu: NVIDIA A40,NVIDIA L40S
count: 1
min_gpu_gb: 40
hours: 1.5
budget_usd: 1.8
disk_gb: 40
data:
secrets:
approved_utc: 2026-12-07T16:28:07Z
result: supported
finished_utc: 2026-12-07T21:56:13Z
writeup: studies/induction_clones/DEV.md
---

# Clone experiment stage 1b: width-32 development forecasts, convergence set and width-64 timing

> The definition of one experiment on a GPU worker. Whoever drives the worker follows it as written and changes it only under "Amendments". Replace every `<fill: ...>`; write "none" where a section doesn't apply.
>
> The block above is the launch contract: `gpu` lists GPU types in order of preference (or use `cpu: 4` for a CPU worker), `min_gpu_gb` skips any listed type with less memory per GPU (leave it empty to allow all), `hours` is the hard time cap, `budget_usd` is the most this may cost, `data` names the tars to unpack from the global volume, and `secrets` names the `.env` entries the job needs. Lists are comma-separated.

## Question

Second half of stage 1 (development, width 32, seeds 0-7), split from `../dev32/` by that definition's amendment 2: the reduced-model forecasts from the eight development fork checkpoints and their bank-size and solver-tolerance convergence, which could not finish on the CPU worker. Also timing of the units of work at width 32 and width 64 on this GPU, which decides the hardware for stages 2-3 (the brief asks for width-64 timing on CPU and on a mid-range GPU; the CPU side is timed on the stage-2 CPU worker before any width-64 run).

## Hypothesis

Exploratory, nothing is scored. On the coordinator (seed 0, 2,048-draw bank) the reduced flow levels off by t = 20-50 at D = 0.37 D* for gamma = 1 and 2 alike and never reaches D*.

## Method

Exactly `../dev32/EXPERIMENT.md` Method, forecasts part, on CUDA in float64: primaries from the eight fork checkpoints (prediction bank 8,192 draws seed 70,004, discovery bank seed 70,002, basis tolerance 1e-6, LSODA rtol 1e-6, atol 1e-9, t_end 250, nonlinear and linearized flows for gamma = 1/2, 1, 2); convergence on seeds 0 and 1, nonlinear only, t_end 100: rtol 1e-5 and 1e-7 at 8,192, banks 2,048 and 16,384 at rtol 1e-6. Before them, a device check: the same tiny forecast (seed 0, 512 draws, t_end 2, rtol 1e-4) on CPU and on CUDA, whose C, D curves must agree to 1e-8.

## Inputs

No data tars. The eight development fork checkpoints (as in `../dev32/`), sent with `orch push` right after launch.

## Commands

From the project root; `R=$EXP_DIR/results`.

0. On the coordinator after launch: `orch push $id runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s1/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s2/ckpt_900.pt runs/induction_dynamics/seq/retrieval_tree32_s3/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s4/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s5/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s6/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s7/ckpt_800.pt`
1. device check and timing: `set -euo pipefail; R=$EXP_DIR/results; mkdir -p $R/check $R/timing; ck=runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_800.pt; for d in cpu cuda; do uv run --frozen python -m studies.induction_clones.forecast --ckpt $ck --n_pred 512 --t_end 2 --rtol 1e-4 --device $d --out $R/check/fc_$d.json; done; uv run --frozen python -c "import json,sys; a,b=(json.load(open(sys.argv[i])) for i in (1,2)); e=max(abs(x-y) for g in a['flows'] for k in ('C','D') for x,y in zip(a['flows'][g][k],b['flows'][g][k])); print('max |cpu-cuda|', e); sys.exit(e>1e-8)" $R/check/fc_cpu.json $R/check/fc_cuda.json; uv run --frozen python -m studies.induction_clones.timing --r 32 --device cuda --out $R/timing/r32_cuda.json; for i in 1 2 3 4; do uv run --frozen python -m studies.induction_clones.timing --r 64 --device cuda --out $R/timing/r64_cuda_x4_$i.json & done; wait; uv run --frozen python -m studies.induction_clones.timing --r 64 --device cuda --out $R/timing/r64_cuda.json`
2. forecasts: `set -euo pipefail; R=$EXP_DIR/results; uv run --frozen python -m studies.induction_clones.driver dev_fc --out $R --procs 8 --fthreads 1 --device cuda > $R/driver_fc.log 2>&1; uv run --frozen python -m studies.induction_clones.driver dev_conv --out $R --procs 8 --fthreads 1 --device cuda > $R/driver_conv.log 2>&1`
3. `orch finish $id`.

## Expected outputs

`$EXP_DIR/results/forecasts/` (16 JSONs, 0.2-1 MB each), `check/`, `timing/`, `logs/`, driver logs.

## Controls

The CPU-CUDA agreement check in step 1 (the forecasts are the same float64 algorithm on either device). Convergence variants differ from the primary in one setting each.

## Success and failure criteria

Succeeds if the 16 forecasts and the timing files are produced. Fails if the device check fails (then the forecasts run on CPU under an amendment, or the worker is finished and the reason reported).

## Time and cost

A width-32 float64 gradient on 8,192 draws is about 23 GFLOP, so well under 0.1 s on the A40's FP64 units against 1.7 s on one coordinator core; the slowest flow needed about 600 gradient calls (coordinator, 2,048 draws, gamma = 2). The readout grid has 180 points (two evaluations each). With 8 processes sharing the GPU, the primaries should take 15-30 min and the convergence set 15-30 min; setup and timing about 15 min. Cap 1.5 h; $0.59/h (A40) or $1.09/h (L40S), worst case $1.64.

## If something fails

- Device check fails: stop and finish; rerun the forecasts on CPU with more threads under an amendment.
- A forecast raising: the driver records it and continues; rerunning skips finished ones.
- Cap reached: `orch finish --stop-jobs`; finished forecasts are kept, missing ones reported.

## Fixed rules

As `../dev32/EXPERIMENT.md`. No held-out seed is touched here.

## Questions asked before launch

- The user, verbatim, on the round's budget: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each stage". This session's allotment is $12 of it; about $1.9 is spent when this is written. The planning session's timing note (16:20 UTC) suggested this second worker if the forecasts could not fit on the first.

## Review

skipped: the same development forecasts as the reviewed-by-design `../dev32/` definition, moved to another worker; nothing here is scored.

## Amendments

None.

## Outcome

Ran on pod 001gpfttdijh2l (A40, $0.47). The 16 development forecasts, the convergence set and the width-64 timing finished and are in `results/`. Every reduced flow levelled off at 0.29-0.43 D* without crossing, identically for the three clones; solver tolerance changed nothing and larger banks lowered the plateau slightly; CPU and CUDA forecasts agree to 1e-11. The timing set the held-out plan (`../held/`). Summary in `../DEV.md`.

- Criterion: met (16 forecasts and the timing files produced; the device check passed). Cost $0.47. Write-up: [`../DEV.md`](../DEV.md).
