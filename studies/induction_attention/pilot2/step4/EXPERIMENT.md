---
name: p2-branch
title: Pilot 2 step 4: layer-1 freeze branch (preregistered) and conditional fresh-seed forecast
status: done
cpu: 32
count: 1
hours: 2.5
budget_usd: 2.5
disk_gb: 40
data:
secrets:
approved_utc: 2026-12-07T00:19:28Z
result: not-supported
finished_utc: 2026-12-07T00:34:19Z
writeup: studies/induction_attention/pilot2/README.md
---

# Pilot 2 step 4: layer-1 freeze branch (preregistered) and conditional fresh-seed forecast

## Question

From an early checkpoint of the two-layer attention-only model, does the share of the growth of selective copying D
that step 3 attributes to layer 1 predict how much later D reaches onset when layer 1 is frozen? And, only if it does
on the development seeds, does the frozen rule forecast onset on fresh seeds better than an extrapolation of the
recent log-slope of D?

## Hypothesis

Preregistered in `PREDICTION.md` (commit `2dcd4fb`, before any branch ran): R = (T_frozen - t0)/(T_ctrl - t0) =
1/(1 - s) = 1.303 with s = 0.2326; right if the median R over development seeds 0-9 is within 0.10 of 1.303 and at
least 7 of 10 seeds are within 0.15. R near 1 or R far above 1.4 (or no onset) counts against it.

## Method

`pilot2_branch.py` (branches and fresh trunks; training via `pilot2.train`), `pilot2_step4.py` (prediction, scoring,
forecasts). Model attn2 (20,480 parameters), exchangeable sampler, plain SGD lr 0.1, batch 128, init 1, float64,
t = lr x step. Each branch pair starts from one checkpoint with its data-stream state restored (identical minibatches
in both arms): control trains everything, frozen keeps `WQ.0, WK.0, WV.0, WO.0` fixed. Light logging every 50 steps
(C, D on the selection bank 2121, D on the discovery bank 2111, the gain; for fresh seeds also D on bank 3131).
Horizon t0 + 1500, early stop once D_sel >= 0.4 holds for 10 logs.

- Phase A (development): the 10 branch points of `spec_dev.json` (seeds 0-9, first checkpoint with D_sel >= 0.002),
  20 arms.
- Phase B (only if phase A's prediction is right): fresh trunks, seeds 100-119, trained from initialization to the
  first log with D_sel >= 0.002 and stopped (`spec_trunks.json`); forecasts computed on the coordinator and committed.
- Phase C (only after phase B's forecasts are committed and pushed): both arms from each fresh trigger checkpoint
  (`spec_fresh.json`, written by `pilot2_step4 forecast`), 40 arms.

## Inputs

The 10 development branch checkpoints from the retrain run (`runs/induction_attention/pilot2/<tag>/ckpt_<step>.pt`,
git-ignored, about 170 kB each), sent with `orch push` after launch. Their trunk logs are committed in
`../retrain/results/pilot2/`.

## Commands

From the project root.

1. checks: `set -euo pipefail; uv run --frozen python -m studies.induction_attention.pilot2_checks`
2. dev (phase A): `set -euo pipefail; uv run --frozen python -m studies.induction_attention.pilot2_branch --spec $EXP_DIR/spec_dev.json --jobs 20 --root runs/induction_attention/pilot2_branches/dev; uv run --frozen python -m studies.induction_attention.pilot2_branch --spec $EXP_DIR/spec_dev.json --root runs/induction_attention/pilot2_branches/dev --export $EXP_DIR/dev/results/branches`
   then `orch finish <id> --checkpoint`, `python -m studies.induction_attention.pilot2_step4 dev` on the coordinator,
   commit and push. If the prediction misses: `orch finish <id>`, report, stop.
3. trunks (phase B): `set -euo pipefail; uv run --frozen python -m studies.induction_attention.pilot2_branch --spec $EXP_DIR/spec_trunks.json --jobs 20; uv run --frozen python -m studies.induction_attention.pilot2_branch --spec $EXP_DIR/spec_trunks.json --export_trunks $EXP_DIR/fresh/results/trunks`
   then `orch finish <id> --checkpoint`, `pilot2_step4 forecast` on the coordinator, commit and push the forecasts,
   then `orch push <id> studies/induction_attention/pilot2/step4/spec_fresh.json`.
4. fresh (phase C): `set -euo pipefail; uv run --frozen python -m studies.induction_attention.pilot2_branch --spec $EXP_DIR/spec_fresh.json --jobs 32 --root runs/induction_attention/pilot2_branches/fresh; uv run --frozen python -m studies.induction_attention.pilot2_branch --spec $EXP_DIR/spec_fresh.json --root runs/induction_attention/pilot2_branches/fresh --export $EXP_DIR/fresh/results/branches`
   then `orch finish <id>`, `pilot2_step4 fresh` on the coordinator.

## Expected outputs

- `$EXP_DIR/dev/results/branches/<tag>@<step>_<ctrl|frozen>/` log.jsonl (about 100-300 kB), meta.json, done.
- Phase B/C: `$EXP_DIR/fresh/results/trunks/<tag>/` and `$EXP_DIR/fresh/results/branches/...`; trunk checkpoints
  at the trigger in `runs/induction_attention/pilot2/attn2_s1xx_lr0.1_init1_exch/` (returned as data).
- On the coordinator: `dev_result.json`, `forecast_fresh.json`, `spec_fresh.json`, `fresh_result.json`.

## Controls

- Paired arms with identical minibatches; the control arm replays the trunk (its crossing is compared with the
  trunk's, which differs only by floating point across machines; on the coordinator the replay matched to 6 digits).
- The fresh-seed baseline (log-slope extrapolation from the same trigger, same D0 and threshold) is scored on the same
  seeds and the same bank.

## Success and failure criteria

As in `PREDICTION.md`: phase A right if the median R_obs is within 0.10 of 1.303 and at least 7 of 10 seeds are within
0.15 (never-crossed frozen arm = infinite R). Phase C supported if the median R_obs is within 0.10 and at least 14 of
20 seeds are within 0.15; the counts against the baseline are reported either way. The run failed if the checks fail
or more than 2 of the 10 development pairs (4 of 20 fresh pairs) raise or are missing.

## Time and cost

The retrain worker ran 24 single-thread processes at about 9 s per 100 attn2 steps including a full log. Light logs
cost about a third of a full one, so about 4-5 s per 100 steps at a log every 50 steps. A development arm runs about
400 time units (4,000 steps, about 3-4 min; a frozen arm up to 1500 units, 15 min). Fresh trunks to t of about 600-1500
(6,000-15,000 steps with D also on bank 3131): about 5-15 min. Fresh arms like development arms. With setup (10 min)
and the two coordinator pauses (about 15 min each, worker idle), about 1-1.5 h, about $1.0-1.5 at $0.96/h; cap 2.5 h,
budget $2.5. Pilot 2 so far about $1.45, so the projected total is about $3, under the $6 soft stop. If phase B's
trunks project past the cap, phase C runs only on the trunks that triggered, recorded as an amendment.

## If something fails

- Checks fail: stop and finish the worker.
- An arm raises: recorded in `failures.txt`; reported as missing for that seed, not rerun.
- At the cap: logs on disk up to the last log; an unfinished arm is censored at its last log (counted as not
  crossed if it has not crossed).
- Phase A misses: finish the worker, report the miss, no phase B or C, no second branch.

## Fixed rules

- `PREDICTION.md`, `prediction_dev.json`, `spec_dev.json` and `spec_trunks.json` are not changed after commit
  `2dcd4fb`.
- Fresh seeds 100-119 and bank 3131 are not touched before phase A is scored and passes; no fresh arm trains past
  its trigger before `forecast_fresh.json` is committed and pushed.
- Pilot 1's reserved seeds (>= 10 other than 100-119) and bank 303 are not touched.

## Questions asked before launch

From the session brief for pilot 2 (2026-12-06). The user's instruction on passing the theory agent's assessment
on, verbatim: "theory agent's assessment. continue". The user's budget decision for this round, verbatim, in reply
to the costed plan: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each
stage". This session's allotment is $14.78; spent so far about $1.45. This covers launching this definition.

## Review

skipped: the claim-bearing prediction and tolerance were fixed in `PREDICTION.md` (commit `2dcd4fb`) before this
definition; the definition only executes it.

## Amendments

None.

## Outcome

Done: the preregistered prediction missed (not-supported). Write-up: `../README.md`.

- Phase A: R median 1.478 (range 1.433-1.613) vs R_pred 1.303 +- 0.10; 2 of 10 seeds within 0.15 (7 required).
  All 20 arms crossed D*; no missing or censored seeds; control arms matched their trunks to 0.52 time units.
- Phases B and C not run (prediction missed); fresh seeds 100-119 and bank 3131 untouched.
- The first phase-A job failed before any arm trained (trunk meta.json not pushed) and was rerun unchanged.
- Cost: about 20 min, about $0.17 (orch estimate) of the $2.5 budget.
