---
name: copy-fresh
title: Copy-specific transfer test, preregistered fresh seeds 200-219
status: done
cpu: 32
count: 1
hours: 2
budget_usd: 2
disk_gb: 40
data:
secrets:
approved_utc: 2026-12-07T01:06:33Z
result: not-supported
finished_utc: 2026-12-07T01:37:55Z
writeup: studies/induction_attention/copy_transfer/README.md
---

# Copy-specific transfer test, preregistered fresh seeds 200-219

## Question

Does the TTN-derived reduced model, given only each fresh seed's early checkpoint and three constants calibrated on the
development seeds, forecast (1) the gain deficit that removing the copy term from final V/O leaves, (2) the lasting
paired delay in induction onset it causes, and (3) the absolute onset time, better than the zero-delay, recent-slope,
fixed-geometry gradient-overlap and constant-effect baselines? This is stage 2b of `../BRIEF.md` part 2.

## Hypothesis

`PREDICTION.md` (committed with `prereg.json` and `calibration.json` before any fresh seed trained; per-seed numbers in
`forecast.json` committed after the trunks reached their branch points and before any arm). Against it: fewer than 14 of
20 seeds within the tolerances there, or a median error not reliably below the baselines'.

## Method

As the development arms (`../dev/EXPERIMENT.md`, `../../copy_transfer.py`), with the fresh seeds' banks: intervention
bank 5151 for u_{C,b}, grad C, grad D and the gain; evaluation bank 5252 for C, D and onset. Branch checkpoints from
`spec.json` (written by `copy_forecast forecast` from the fresh trunks, trained on the coordinator and stopped at their
branch points). Three arms per seed (ordinary, sub, sham), group final V/O (`WV.1`, `WO.1`), window [t0, t0 + 20),
horizon t = 6000, early stop once D on 5252 has stayed >= 0.1 for 5 logs. attn2, init 1, plain SGD at lr 0.1, batch
128, float64, t = lr x step. Scoring by `copy_forecast score` on the coordinator, exactly as `PREDICTION.md` states.

## Inputs

The branch checkpoints `runs/induction_attention/copy_transfer/fresh_trunks/s<seed>/ckpt_<step>.pt` named in
`spec.json` (git-ignored, about 170 kB each), sent with `orch push` after launch. No data tars.

## Commands

From the project root.

1. checks: `set -euo pipefail; uv run --frozen python -m studies.induction_attention.copy_transfer checks`
2. arms: `set -euo pipefail; uv run --frozen python -m studies.induction_attention.copy_transfer arms --spec $EXP_DIR/spec.json --jobs 32 --root runs/induction_attention/copy_transfer/fresh_arms; uv run --frozen python -m studies.induction_attention.copy_transfer export --root runs/induction_attention/copy_transfer/fresh_arms --out $EXP_DIR/results/arms`

Then `orch finish <id>` and `python -m studies.induction_attention.copy_forecast score` on the coordinator.

## Expected outputs

`$EXP_DIR/results/arms/s<seed>_<ordinary|sub|sham>/` with `log.jsonl`, `mod.jsonl` (sub and sham), `meta.json`, `done`
(or `failed`); 60 arms, about 3 MB in all.

## Controls

The ordinary arm (paired minibatches) and the sham arm (same group, window and per-step norm, orthogonal to grad C and
grad D), both per seed; the four baselines of `PREDICTION.md` scored on the same seeds and bank; the update verification
in `checks` and the per-step diagnostics in `mod.jsonl`.

## Success and failure criteria

As `PREDICTION.md`'s scoring rule, unchanged: primary, at least 14/20 seeds with the paired delay within 40% of the
forecast and a bootstrap-reliable lower median error than each of the zero, overlap and constant baselines; ratio,
14/20 within 0.15 and more than the constant ratio; gradient response, 14/20 gain deficits within 0.10 and more than the
constant deficit; absolute onset against the slope and constant baselines; sham reported. Untriggered trunks and missing arms count as misses; censored arms are scored at the horizon and flagged. The
run itself failed if the checks fail or more than 4 of the 20 seeds are missing an arm.

## Time and cost

The development worker ran 30 arms (horizon 4000) in about 15 min after setup; the slowest arm (seed 4's sub arm, onset
at 2720) set the end. 60 arms on 32 processes take two rounds, so about 30-40 min, plus 10 min setup: about 50 min,
about $0.8 at $0.96/h. Cap 2 h, budget $2. A sub arm that runs to the horizon 6000 alone takes about 20 min, inside
the cap.

## If something fails

- Checks fail: stop, finish the worker.
- An arm raises: `failed` in its folder; counted as missing for that seed, not rerun.
- At the cap: logs are written line by line and `runs/` is published; `copy_forecast score` reads
  `runs/induction_attention/copy_transfer/fresh_arms` if the export did not run. An unfinished sub or sham arm is
  censored at its last log; an unfinished ordinary arm makes the seed missing (`PREDICTION.md`).

## Fixed rules

- `PREDICTION.md`, `prereg.json`, `calibration.json`, `forecast.json` and `spec.json` are not changed after their
  commits. No tuning of the intervention, group, window or sham; one attempt in this round.
- Seeds 0-9, 10-99, 100-119 and banks 303, 3131 are not touched.

## Questions asked before launch

None asked in this session (the user is away). The user's budget decision for this round, verbatim, in reply to the
round's costed plan: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each stage".
Of the $30, this session's allotment is $8 (from the attention allotment, per the session brief). Spent by this session
so far: about $0.4 (`copy-dev`). This covers launching this definition.

## Review

One reviewer pass (general-purpose agent following `agents/experiment-reviewer.md`), on this definition, `PREDICTION.md`
and the scoring code, before anything was committed or any fresh seed trained. No P0. Changes made:
- P1, primary criterion passable without per-seed information: the delay verdict now also requires beating the
  constant baseline (bootstrap interval below 0).
- P1, ratio and gain-deficit criteria passable by a constant: each now also requires more seeds within tolerance than
  the constant baseline (dev medians R = 1.4455, delta = 0.434, added to `calibration.json`).
- P1, the slope baseline's infinite errors made the bootstrap return NaN: non-finite forecasts now get error 1e18.
- P2: T_sub now has bootstrap comparisons; the sham count above the smallest forecast delay is computed; arms without
  a `done` file are censored at their last log (a censored-early ordinary arm makes the seed missing), and the scorer
  falls back to `runs/` if the export did not run; `forecast` reads `measure_fresh_*.json` as written; a sentence on
  why the overlap baseline gets no calibration (a fitted scale still gives a dev error of 405).
The scoring path was dry-run on the development arms (in-sample) before commit.

## Amendments

None.

## Outcome

Done (worker `ksqqn6psqm7jh4`, about 27 min of worker time, about $0.43 of the $2 budget (orch estimate); results `d4f4ffe`; scored by
`copy_forecast score` -> `../fresh_result.json`). 20/20 trunks triggered, 60/60 arms finished, none censored or missing.
- Primary (lasting delay): **not supported.** 13/20 within 40% (14 needed); median absolute error 227 against zero 527
  and overlap 548 (bootstrap intervals below 0: beats both) but against the constant baseline 96 (model minus constant
  +130, interval [-44, +186]: does not beat it; the constant puts 14/20 within 40% of its own forecast).
- Ratio: not supported, 11/20 within 0.15 (constant 17/20). Gain deficit: not supported, 16/20 within 0.10 but the
  constant has 17/20.
- Absolute onset: T_ord median error 138 against constant 143 (no reliable difference) and slope (no finite forecast
  on most seeds; beats it). T_sub 309 against constant 252 (no reliable difference).
- Sham: median |delay| 6.0, largest 33.0; 0/20 exceed the smallest forecast sub delay (230).
- The effect itself replicates: observed sub delays 276-947, median 527, 20/20 positive.
Write-up: `../README.md`.
