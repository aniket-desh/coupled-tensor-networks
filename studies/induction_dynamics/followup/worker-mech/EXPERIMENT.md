---
name: induction-followup-mech
title: Follow-up stage 3: optimizer, source position, supervision and dose for the sequence copy pulse
status: approved
cpu: 32
count: 1
hours: 3.5
budget_usd: 3.5
disk_gb: 40
data:
secrets:
approved_utc: 2026-12-06T23:43:58Z
---

# Follow-up stage 3: optimizer, source position, supervision and dose for the sequence copy pulse

> The definition of one experiment on a GPU worker. Whoever drives the worker follows it as written and changes it only under "Amendments". Replace every `<fill: ...>`; write "none" where a section doesn't apply.
>
> The block above is the launch contract: `gpu` lists GPU types in order of preference (or use `cpu: 4` for a CPU worker), `min_gpu_gb` skips any listed type with less memory per GPU (leave it empty to allow all), `hours` is the hard time cap, `budget_usd` is the most this may cost, `data` names the tars to unpack from the global volume, and `secrets` names the `.env` entries the job needs. Lists are comma-separated.

## Question

Stage 3 of the follow-up (`studies/induction_dynamics/followup/BRIEF.md` section 2, second paragraph). The first round's Adam continuations showed no lasting effect of the nominated copy pulse on when selective copying arrives in the sequence TreeTN, and stage 2a remeasured that null at per-update resolution. Which of four explanations, varied one at a time, changes the outcome: the optimizer (plain SGD instead of Adam), the source position and fillers the effect is read on, added copy supervision, or the pulse dose?

## Hypothesis

Preregistered in `followup/PLAN.md` section 3 (committed before launch). The first round's hypothesis was that Adam's per-coordinate normalization removes the speed-up a larger shared gain gives under gradient flow. It predicts "no meaningful timing change" for the nominated pulse under Adam and "meaningful acceleration" under SGD (δ_min scaled to SGD's time to threshold), with sham and control near zero. A null under SGD counts against it for this model. Each other explanation's prediction is in PLAN.md section 3.

## Method

Exactly `followup/PLAN.md` section 3 (and sections 1-2 and 3a for what it keeps): 8 model seeds (0-2 published, 3-7 from the first follow-up worker), one plateau and one rising checkpoint each; arms ordinary, sham, nominated, control, gain (A_15 nominees), all_blocks (where it differs), and under Adam the new conditions dose4 and sustained; Adam continuation to update 3,000 (protocol `mech_adam`, held-out, fresh-filler and position-1 banks) and plain SGD at LR 0.1 to step0 + 4,000 (protocol `mech_sgd`, held-out bank); streams 1 and 2; position-1 nominations from their own selection bank, descriptive.

## Inputs

No data tars. The 16 stage-3 checkpoints (`runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_400.pt, runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_800.pt, runs/induction_dynamics/seq/retrieval_tree32_s1/ckpt_500.pt, runs/induction_dynamics/seq/retrieval_tree32_s1/ckpt_800.pt, runs/induction_dynamics/seq/retrieval_tree32_s2/ckpt_500.pt, runs/induction_dynamics/seq/retrieval_tree32_s2/ckpt_900.pt, runs/induction_dynamics/seq/retrieval_tree32_s3/ckpt_400.pt, runs/induction_dynamics/seq/retrieval_tree32_s3/ckpt_800.pt, runs/induction_dynamics/seq/retrieval_tree32_s4/ckpt_400.pt, runs/induction_dynamics/seq/retrieval_tree32_s4/ckpt_800.pt, runs/induction_dynamics/seq/retrieval_tree32_s5/ckpt_500.pt, runs/induction_dynamics/seq/retrieval_tree32_s5/ckpt_800.pt, runs/induction_dynamics/seq/retrieval_tree32_s6/ckpt_500.pt, runs/induction_dynamics/seq/retrieval_tree32_s6/ckpt_800.pt, runs/induction_dynamics/seq/retrieval_tree32_s7/ckpt_500.pt, runs/induction_dynamics/seq/retrieval_tree32_s7/ckpt_800.pt`, about 91 MB) are git-ignored and sent with `orch push` right after launch. Seeds 3-7's nominations are in `followup/worker/results/` (committed at `81bbc04`).

## Commands

From the project root; `FR=$EXP_DIR/results`.

0. On the coordinator after launch: `orch push $id runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_400.pt runs/induction_dynamics/seq/retrieval_tree32_s0/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s1/ckpt_500.pt runs/induction_dynamics/seq/retrieval_tree32_s1/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s2/ckpt_500.pt runs/induction_dynamics/seq/retrieval_tree32_s2/ckpt_900.pt runs/induction_dynamics/seq/retrieval_tree32_s3/ckpt_400.pt runs/induction_dynamics/seq/retrieval_tree32_s3/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s4/ckpt_400.pt runs/induction_dynamics/seq/retrieval_tree32_s4/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s5/ckpt_500.pt runs/induction_dynamics/seq/retrieval_tree32_s5/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s6/ckpt_500.pt runs/induction_dynamics/seq/retrieval_tree32_s6/ckpt_800.pt runs/induction_dynamics/seq/retrieval_tree32_s7/ckpt_500.pt runs/induction_dynamics/seq/retrieval_tree32_s7/ckpt_800.pt`
1. checks: `set -euo pipefail; mkdir -p $EXP_DIR/results; uv run --frozen python -m studies.induction_dynamics.followup.tests; uv run --frozen python -m studies.induction_dynamics.followup.seqrun list mech_adam --seeds 0 1 2 3 4 5 6 7 | tail -1; uv run --frozen python -m studies.induction_dynamics.followup.seqrun list mech_sgd --seeds 0 1 2 3 4 5 6 7 | tail -1`
2. run (SGD first, since it tests the preregistered hypothesis): `set -euo pipefail; FR=$EXP_DIR/results; export FOLLOWUP_RESULTS=$FR; pids=; for s in 0 1 2 3 4 5 6 7; do uv run --frozen python -m studies.induction_dynamics.followup.seqrun nominate_pos1 --seed $s --threads 1 > $FR/pos1_s$s.log 2>&1 & pids="$pids $!"; done; uv run --frozen python -m studies.induction_dynamics.followup.seqrun run mech_sgd --seeds 0 1 2 3 4 5 6 7 --procs 12 --threads 2 > $FR/mech_sgd.log 2>&1; echo sgd done; for p in $pids; do wait $p || echo "pos1 job $p failed"; done; uv run --frozen python -m studies.induction_dynamics.followup.seqrun run mech_adam --seeds 0 1 2 3 4 5 6 7 --procs 16 --threads 2 > $FR/mech_adam.log 2>&1; echo adam done`
3. `orch finish $id`; on the coordinator `python -m studies.induction_dynamics.followup.analyze mech`.

## Expected outputs

`$EXP_DIR/results/protocols/mech_adam/` (214 runs) and `mech_sgd/` (150 runs), each run one JSON of about 20-40 kB (under 15 MB in all); `$EXP_DIR/results/pos1/nomination_pos1_s{0..7}.json` (about 15 kB each); logs.

## Controls

Within each optimizer, checkpoint and stream: the ordinary arm (same minibatches, same starting weights, same optimizer state), the sham (equal norm, same block, no first-order change in C or D), the equal-norm control block, and for A_15 nominees the gain-only control. Adam and SGD share streams and objective. Correctness: `followup/tests.py` in step 1. The ordinary, nominated, control and sham code ran stage 2a; the new arms were smoke-tested on the coordinator before launch (seed 2, update 900): the sustained edits add up to 4ε (C rises by 1.00 under SGD at LR 0), dose4's jump is 4 times the nominee's, the QR sham changes C and D by about 1e-16 to first order and uses only A_15's blank row, and a pulsed SGD branch runs.

## Success and failure criteria

The run succeeds if it produces all 364 runs (or reports each missing one) and the 8 position-1 nomination files. The scientific outcomes follow PLAN.md section 3's predictions and section 2's decision rule, per optimizer, checkpoint type, seed group and arm; a credible null on all four explanations is a complete result. The run fails if the tests fail or the cap is reached before the SGD runs finish; Adam runs missing at the cap are reported as missing, new conditions (dose4, sustained) first.

## Time and cost

Measured on the first follow-up worker (same 32-vCPU flavor, 16 processes x 2 threads): a stage-2a run of about 3,300 updates and about 200 held-out evaluations took 5.6 min on average. Stage 3's Adam runs (about 2,300 updates, about 185 evaluation-equivalents) are estimated at about 5 min and its SGD runs (4,000 updates, about 175) at about 5 min: 150 x 5 / 12 + 214 x 5 / 16 = about 63 + 67 min, plus about 10 min setup, about 2.5 h. At $0.96/h that is about $2.4; cap 3.5 h, budget $3.5. Together with the first worker (about $2.2) this stays under the session's $8 allotment. The SGD phase runs first; if it ends more than 1.5 times over its estimate, the Adam phase is started with the dose4 and sustained arms of seeds 3-7 left out (an amendment, committed before starting it), and the write-up reports them as not run.

## If something fails

- A failed test: stop, finish, report.
- A run raising: the driver stops; fix on the coordinator, `orch push`, rerun the same command (valid runs are kept).
- Time running out: `orch finish --stop-jobs`; every run is saved as it ends, so only runs in progress are lost, reported as missing.
- Spend: nothing is launched that would take this session past $8.

## Fixed rules

`followup/PLAN.md` section 3 as committed before launch: the checkpoints, arms, ε, the dose and sustained definitions, the SGD LR from section 3a's rule, horizons, streams, banks, δ_min and its SGD scaling, the decision rule, and the one-factor-at-a-time layout. Pulses are compared only with the same optimizer's ordinary arm.

## Questions asked before launch

- The user, 2026-12-06, in reply to a costed plan, verbatim: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each stage". In the plan those items were: (1) a spending cap of $30 for the whole round (this session's allotment is $8); (2) five new tree seeds; (3) two sessions in parallel; (4) pushing the branch after each stage. This is the go-ahead for this worker within the $8 allotment.

## Review

An independent reviewer (general-purpose agent following `agents/experiment-reviewer.md`) found no P0 and four P1s, all addressed in PLAN.md section 3 and here before launch:
- P1, the position and filler banks track held-out D, so that part couldn't come out differently: it is relabelled a robustness check with an explicit criterion (supported only if a timing effect appears on another bank while held-out shows none).
- P1, no rule turned decision cells into verdicts: a primary cell pooling all 8 seeds per checkpoint type, and a verdict rule (supported / against / inconclusive) using sham, control and arm-minus-sham.
- P1, SGD ran last and unprotected: SGD now runs first, the failure condition is the cap before SGD finishes, and a failed descriptive job no longer skips the rest (`wait $p || echo`).
- P1, the sham was weaker at A_15 checkpoints (spread over 9 rows, 1 used) and not exactly orthogonal: QR-orthogonal and restricted to A_15's blank row, noted as a change from the stage-2a pilot sham.
- P2s: the new arms were smoke-tested on the coordinator; each pair gets the shift a pure translation would give, and gain-mechanism support is read only beyond it; the near-parallel gain control at A_15 is stated; everything is committed before launch.
## Amendments

None.

<!-- Each change made during the run, with the time and the reason, recorded and committed before acting on it. -->

## Outcome

Succeeded. Write-up: [`../README.md`](../README.md) section 4.
- All 364 runs (150 SGD, 214 Adam) and the 8 position-1 nomination files were produced, with no errors and nothing censored.
- The SGD phase took 56 min against its 63-min estimate, so no amendment was needed.
- Optimizer: against at the rise (SGD: no meaningful timing change); inconclusive at the plateau (SGD crossing times too noisy for δ_min = 33.5).
- Dose and sustained (new conditions): inconclusive by the mapping, with a meaningful delay of 31-35 updates at the plateau.
- Source position and fillers: against.
- Runtime about 2.07 h of the 3.5 h cap; cost $1.98 estimated ($1.07 billed at deletion) against the $3.5 budget.
