---
name: induction-followup-seq
title: Follow-up: seeds 3-7 and the per-update rerun of the sequence null (stage 2a)
status: approved
cpu: 32
count: 1
hours: 4
budget_usd: 5
disk_gb: 40
data:
secrets:
approved_utc: 2026-12-06T22:07:02Z
---

# Follow-up: seeds 3-7 and the per-update rerun of the sequence null (stage 2a)

> The definition of one experiment on a GPU worker. Whoever drives the worker follows it as written and changes it only under "Amendments". Replace every `<fill: ...>`; write "none" where a section doesn't apply.
>
> The block above is the launch contract: `gpu` lists GPU types in order of preference (or use `cpu: 4` for a CPU worker), `min_gpu_gb` skips any listed type with less memory per GPU (leave it empty to allow all), `hours` is the hard time cap, `budget_usd` is the most this may cost, `data` names the tars to unpack from the global volume, and `secrets` names the `.env` entries the job needs. Lists are comma-separated.

## Question

Two things from section 2 of `studies/induction_dynamics/followup/BRIEF.md` and the user's decision to add seeds. First, does the first round's sequence null (a nominated copy pulse moved the first 50-update grid crossing of D* by 0 steps in 27/27 paired continuations) hold when the crossing is measured at every update, against a smallest meaningful change of 10 updates fixed in advance? Second, do five new seeds of the same retrieval TreeTN (seeds 3-7) reproduce the regime, and do they confirm the all-block nomination rule that was chosen on seeds 0-2 after the fact?

## Hypothesis

Preregistered in `studies/induction_dynamics/followup/PLAN.md` sections 1-2 (committed at `eb9c4e2`). The first round's interpolated shifts (−6.6 to +3.6 updates) predict "no meaningful timing change" for the nominated arm under the decision rule there. A seed-level mean shift ≥ 10 updates with the 90% t-interval above 0 would count against the null. For seeds 3-7, the all-block rule predicts that its nominee has the largest held-out equal-norm response over all 31 blocks at each branch checkpoint.

## Method

Exactly `followup/PLAN.md` sections 1-2 and `seq/PLAN.md` for everything they don't change.
- Model: untied 16-leaf retrieval TreeTN, r = 32, Adam (torch defaults), peak LR 3e-4 on the 60,000-update cosine schedule (100-update warmup) stopped at 6,000, batch 256, float32 training, float64 gradients, products and finite differences, CPU minibatch generator.
- Phase A, seeds 3-7: regenerate to 6,000 updates with 35 checkpoints, run the reproduction gate (original three-seed envelope with each seed's own Bayes accuracy), nominate at the online-rule branch checkpoints by the registered, secondary and frozen all-block rules. The nominations are published and committed on the coordinator before phase C.
- Phase B, pilot streams (protocol `pilot_2a`): seeds 0-2 at their published branch checkpoints, arms ordinary and sham, streams 3-5 (PLAN.md amendment 1), to update 4,000, held-out D logged every update near the pulse and near the crossing. The power check is computed and committed on the coordinator before any phase-C shift is inspected.
- Phase C: step-3 held-out responses for seeds 3-7 (31 blocks, α ∈ {1e-3, 1e-2, 1e-1}); protocol `rerun_2a` for seeds 0-2 (the 81 continuations: 3 checkpoints × ordinary, nominated, control × streams 0-2, original ε and pulse, Adam state carried over, to 4,000) and then for seeds 3-7 at their own checkpoints and nominations.
- Phase D, stage 3's SGD learning-rate pilot (protocol `sgd_pilot`, `PLAN.md` section 3a): ordinary plain SGD from seeds 0-2's plateau checkpoints on pilot stream 6 at five LRs, to step0 + 4,000. The LR is chosen on the coordinator by the fixed rule; stage 3 itself runs on a later worker from its own definition.
- Logging (2a protocols): held-out C, D every 50 updates and at every update in [step0, step0 + 50] and [t50 − 200, t50 + 200]; diagnostics every 200 updates.

## Inputs

No data tars. The task is generated online from the seed. Seeds 0-2's branch checkpoints (`runs/induction_dynamics/seq/retrieval_tree32_s{0,1,2}/ckpt_{400,500,800,900,1000}.pt` as each seed needs, 9 files, about 51 MB) are git-ignored and are sent with `orch push` right after launch. Original reference curves are in the repository (`studies/lang/lang-induction/results/`).

## Commands

From the project root. `FR=$EXP_DIR/results`. `P x T` (processes x threads) is chosen by step 1; the default is `8 x 4`.

0. On the coordinator, after launch: `orch push $id runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_400.pt runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_1000.pt runs/induction_dynamics/seq/retrieval_tree32_s1/ckpt_500.pt runs/induction_dynamics/seq/retrieval_tree32_s1/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s1/ckpt_900.pt runs/induction_dynamics/seq/retrieval_tree32_s2/ckpt_500.pt runs/induction_dynamics/seq/retrieval_tree32_s2/ckpt_900.pt runs/induction_dynamics/seq/retrieval_tree32_s2/ckpt_1000.pt`
1. timing: `set -euo pipefail; mkdir -p $EXP_DIR/results; uv run --frozen python -m studies.induction_dynamics.followup.tests; uv run --frozen python -m studies.induction_dynamics.seq.checks; cp studies/induction_dynamics/followup/results/seq_checks.json $EXP_DIR/results/seq_checks_worker.json; uv run --frozen python -m studies.induction_dynamics.followup.seqrun timing --configs 4x8 8x4 16x2`
2. regen (phase A): `set -euo pipefail; FR=$EXP_DIR/results; T=$((ORCH_CPUS / 5)); pids=; for s in 3 4 5 6 7; do uv run --frozen python -m studies.induction_dynamics.seq.train --seed $s --threads $T --results $FR/regen > $FR/regen_s$s.log 2>&1 & pids="$pids $!"; done; for p in $pids; do wait $p; done; pids=; for s in 3 4 5 6 7; do FOLLOWUP_RESULTS=$FR uv run --frozen python -m studies.induction_dynamics.followup.seqrun nominate --seed $s --threads $T > $FR/nominate_s$s.log 2>&1 & pids="$pids $!"; done; for p in $pids; do wait $p; done`
3. Publish with `orch finish $id --checkpoint`; on the coordinator, check each seed's gate in `results/regen/regen_s<seed>.json`, commit `results/regen/` and `results/nominations/`, push the branch.
4. pilot then main (phases B and C in one job, so the worker doesn't idle while the power check is computed): `set -euo pipefail; FR=$EXP_DIR/results; export FOLLOWUP_RESULTS=$FR; uv run --frozen python -m studies.induction_dynamics.followup.seqrun run pilot_2a --seeds 0 1 2 --procs P --threads T; pids=; for s in <seeds passing the gate>; do uv run --frozen python -m studies.induction_dynamics.followup.seqrun pulse --seed $s --threads 2 > $FR/pulse_s$s.log 2>&1 & pids="$pids $!"; done; uv run --frozen python -m studies.induction_dynamics.followup.seqrun run rerun_2a --seeds 0 1 2 --procs P2 --threads T; for p in $pids; do wait $p; done; uv run --frozen python -m studies.induction_dynamics.followup.seqrun run rerun_2a --seeds <seeds passing the gate> --procs P --threads T` where `P2 x T + 10 <= $ORCH_CPUS` while the five 2-thread step-3 processes run.
5. As soon as the pilot's 54 runs exist (while phase C runs): `orch finish $id --checkpoint`; on the coordinator run `python -m studies.induction_dynamics.followup.analyze power`, commit the power check and push. No phase-C shift is inspected before that commit. At the same point, the time check: from the pilot runs' recorded `seconds`, project phase C against cap − elapsed − 20 min; if it doesn't fit, apply the reduction under "Time and cost" (an amendment, committed before acting).
6. sgd-pilot (phase D, after phase C): `set -euo pipefail; FOLLOWUP_RESULTS=$EXP_DIR/results uv run --frozen python -m studies.induction_dynamics.followup.seqrun run sgd_pilot --seeds 0 1 2 --procs 5 --threads T`
7. Publish (`orch finish $id --checkpoint`), run `analyze seeds`, `analyze rerun` and `analyze sgd_lr` on the coordinator, then finish.
8. `orch finish $id`.

## Expected outputs

- `$EXP_DIR/results/regen/regen_s{3..7}.json` (about 14 kB each), `results/nominations/nomination_s{3..7}.json` (about 310 kB each), `results/step3/pulse_s{3..7}.json` (about 24 kB each).
- `$EXP_DIR/results/protocols/{pilot_2a,rerun_2a,sgd_pilot}/manifest.json` and `runs/*.json`: 54 pilot runs, 81 + up to 180 rerun runs and 15 SGD pilot runs, about 30-40 kB each (under 12 MB in all).
- Checkpoints of seeds 3-7 in `runs/induction_dynamics/seq/retrieval_tree32_s{3..7}/` (about 190 MB each), returned as data; stage 3 needs them.
- Logs of each phase in `$EXP_DIR/results/*.log`.

## Controls

- Pairing: every pulsed arm shares the ordinary arm's checkpoint, Adam state, schedule position and minibatch stream; shifts are paired differences.
- The equal-norm control block (first round's rule) beside the nominee.
- The sham pulse on separate pilot streams: equal norm, same block, orthogonal to ∇_b C and ∇_b D, so it measures the null spread of paired shifts.
- Reproduction: seeds 0-2's reruns against their saved 50-update logs; seeds 3-7's regenerations against the original three-seed envelope.
- Correctness: `followup/tests.py` and `seq/checks.py` in step 1 (the bitwise regen comparison is relaxed to 1e-5 relative on a non-coordinator CPU, as in the first round).

## Success and failure criteria

The run succeeds if it produces the gate records and nominations for seeds 3-7 (committed before phase C), the 54 pilot runs (power check committed before phase-C shifts are inspected) and all `rerun_2a` runs for seeds 0-2 and for each seed 3-7 that passes its gate. The scientific outcomes follow `PLAN.md` section 2's decision rule (meaningful acceleration, no meaningful timing change, meaningful delay, or inconclusive, per seed group) and section 1's counts for the all-block rule; each of these is a result. The run fails if the checks fail, or the cap is reached before the seed-0-2 reruns finish. A seed failing its gate is a result for that seed and drops it from phase C.

## Time and cost

Measured on the coordinator (shared, loaded 2-vCPU host) at 1 thread: a 300-update branch with 101 held-out evaluations takes 60 s; the first round measured 5.6-6.4 ms per update on 22 worker threads. Estimated on 32 vCPUs at 8 processes x 4 threads (to be checked by step 1, and by the pilot runs' own `seconds`, which are full-length runs): a 2a run (about 3,000-3,600 updates and about 520 held-out evaluations) about 2.5-4 min, so 54 pilot runs about 20-25 min and up to 261 rerun runs about 80-130 min; regeneration and nomination of seeds 3-7 about 15-20 min; step 3 about 10-15 min alongside; the SGD pilot (15 runs of 4,000 updates with sparse logging) about 10 min. With setup (about 10 min) and one coordinator pause after phase A (about 15 min, while the worker idles), about 3-3.5 h. A 32-vCPU CPU pod costs about $1/h (the first round's 16-vCPU pod was about $0.49/h), so about $3; cap 4 h, budget $5, within this session's $8 allotment with room for stage 3. The time check in step 5 compares the projected end of phase C (from the pilot runs' measured `seconds`) with cap − elapsed − 20 min. If it doesn't fit: first skip phase D (the SGD pilot moves to the stage-3 worker), then drop stream 2 of the seed-3..7 reruns, then the seed-3..7 mid-rise checkpoint, each recorded as an amendment. The seed-0-2 reruns are never reduced.

## If something fails

- A failed test or check in step 1: stop, finish the worker, report.
- A seed failing its gate: record it, keep it out of phase C, do not rerun or replace it.
- A run raising (a cached run rejected by its protocol, an error in one task): the driver stops; read the log, fix on the coordinator, `orch push` the fix, rerun the same command (valid runs are kept and skipped; nothing is overwritten).
- Out of memory: halve the process count.
- Time running out: `orch finish --stop-jobs`. Every run is saved as its own file the moment it ends, so a stop loses only runs in progress, which are reported as missing.
- Spend: stop launching anything that would take this session past $8 in total; record the amount needed in `followup/STATUS.md`.

## Fixed rules

The analysis code (`followup/analyze.py`: crossings, pairing, censored and flagged pairs, the decision rule, the power simulation, the all-block criterion and baselines, the SGD-LR rule) is committed before launch, in the same commit as this definition's approval. Everything in `followup/PLAN.md` sections 1-2 and the parts of `seq/PLAN.md` they keep: D* = 1.2576, horizon 4,000, the branch-point rules (historical for seeds 0-2, online for 3-7), the nomination, control and all-block rules, ε = 0.25/‖∇_nominee C_disc‖, the pilot streams 3-5 and 6 (never used in analysis runs), δ_min = 10 updates and the decision rule, the gate (t90 window [1,777, 2,588]; diagnostic loss inside the original envelope ± 0.05 nats at updates 500, 1,000, 1,500, 2,000, 2,500, 3,000, 4,000, 6,000). Nominations for seeds 3-7 are committed before their step-3 or branch runs; the power check is committed before phase-C shifts are inspected.

## Questions asked before launch

- The user, 2026-12-06, in reply to a costed plan, verbatim: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each stage". In the plan those items were: (1) a spending cap of $30 for the whole round (this session's allotment is $8); (2) five new tree seeds; (3) two sessions in parallel; (4) pushing the branch after each stage. This is the go-ahead for this worker within the $8 allotment.

## Review

An independent reviewer (general-purpose agent following `agents/experiment-reviewer.md`) found no P0 and three P1s, all fixed before launch:
- P1, analysis code not yet written: `followup/analyze.py` is written and committed with the approval, including how censored pairs (left out, counted) and crossings outside a dense window (kept, interpolated, flagged) enter the seed means (PLAN.md amendment 1).
- P1, all-block rule had no criterion or baseline: PLAN.md amendment 1 adds chance (1/31), a pass threshold (≥ 80% of valid cases and more than each baseline) and two baselines on the same data (always C; largest raw P_b over 31).
- P1, cap tight and the fallback judged against the wrong quantity: the second coordinator pause is gone (pilot and phase C run in one job), and the time check uses the pilot runs' measured seconds against cap − elapsed − 20 min, with a fixed order of reductions.
- P2s fixed: background PIDs are waited on individually; pilot streams moved to 3-5 and 6, which replay no other seed's stream; the worker's `seq_checks.json` is copied into this folder; the gate's 8 loss steps are listed; all code is committed before launch; step-3 processes are counted in the thread budget.
## Amendments

None.

<!-- Each change made during the run, with the time and the reason, recorded and committed before acting on it. -->

## Outcome

Succeeded. Write-up: [`../README.md`](../README.md) sections 2-3.
- Checks passed on the worker (9/9 regression tests, `seq/checks.py` bitwise).
- Seeds 3-7: all five pass their gates; nominations committed at `81bbc04` before their step 3 or branches.
- Pilot: 54 runs; the power check was committed at `44cd8c8` before any rerun shift was inspected.
- `rerun_2a`: all 81 seed-0-2 runs and all 135 seed-3-7 runs, none censored. Nominated pulse: no meaningful timing change in both seed groups. All-block rule: supported (13/15).
- SGD pilot: 15 runs; the rule picked LR 0.1 (`de8c651`).
- No reduction was needed. Runtime about 2.47 h of the 4 h cap; cost $2.38 billed against the $5 budget.
