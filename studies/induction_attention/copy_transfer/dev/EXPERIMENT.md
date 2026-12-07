---
name: copy-dev
title: Copy-specific transfer test, development arms (seeds 0-9)
status: done
cpu: 32
count: 1
hours: 1.5
budget_usd: 1.5
disk_gb: 40
data:
secrets:
approved_utc: 2026-12-07T00:43:35Z
result: supported
finished_utc: 2026-12-07T01:37:54Z
writeup: studies/induction_attention/copy_transfer/README.md
---

# Copy-specific transfer test, development arms (seeds 0-9)

## Question

In the ordinary two-layer attention-only model on the exchangeable two-source task, does the copy term's update to the
nominated shared parameter group, applied while copying is being learned, accelerate the much later onset of selective
copying (induction)? The development arms measure the lasting paired shift in onset when that update is removed during
a fixed early window, against an equal-norm sham, on development seeds 0-9 only. They fix what the fresh-seed forecast
(stage 2b, a separate definition) can be calibrated on. This is stage 2a of `../BRIEF.md` part 2.

## Hypothesis

The TTN mechanism (`studies/induction_dynamics/README.md`, experiment 2: blocking only the copy gradient into the shared
value encoder delays induction from 47.44 to 182.07): the copy term grows a value feature that the matching head's
induction gradient also uses, so removing the copy term from the group that carries it lowers the matching head's
gain g and delays onset of D* = 0.05, while the sham does not. Against it: a sub-arm delay no larger than the sham
arm's spread (|median paired delay| under twice the median |sham delay|, or fewer than 8 of 10 seeds with the same
sign), or a g deficit that disappears soon after the window.

## Method

Everything is in `studies/induction_attention/copy_transfer.py` (module docstring has the equations).

Model and training are pilot 2's: attn2 (20,480 parameters, d = 64, d_h = 32, float64), init scale 1, plain SGD at
lr 0.1, batch 128 of fresh prompts from `tf.sample(exch=True)` seeded by seed * 1000 + 1, t = lr x step.

Development findings this definition rests on (coordinator, before any arm; numbers in `../measure_dev.json` and
`../DEV_NOTES.md`):

1. **Trunks** (`copy_transfer trunk --seeds 0-9 --t_max 60`): retrained from initialization, logging C and D on the
   intervention bank (seed 4141, 256 layouts x 8 prompts) and the selection bank (seed 2121, pilot 2's, 1024 layouts)
   every 10 steps, with a checkpoint (weights and data-stream state) at every log. C rises from 0 to about 0.45 by
   t = 6-10 and is within 0.01-0.02 of 0.5 by t = 20; D is below 2e-4, within its noise.
2. **Online checkpoint rule** (`branch_point`): the first log at which C on the intervention bank is >= 0.25, has risen
   at each of the two previous logs, and D on the selection bank is below D* = 0.05. All quantities are available at
   the checkpoint.
3. **Decomposition**: L = (C - 1/2)^2 + (D - 1/2)^2 + R and -grad L = 2 e_C grad C + 2 e_D grad D - grad R hold on the
   balanced bank to rounding (`../checks.json`, and at every measured checkpoint in `../measure_dev.json`).
4. **Nominated group: final V/O (W_V and W_O of the second layer, `WV.1`, `WO.1`).** See `../DEV_NOTES.md` for the
   per-group copy rates, immediate responses <grad_b D, u_{C,b}> and transfer derivatives that support it.

The arms (`copy_transfer arms`), forked from each seed's branch checkpoint with its data-stream state restored, so all
three see identical minibatches:

- **ordinary**: plain SGD (replays the trunk).
- **sub**: during the window [t0, t0 + 20) (200 steps), the nominated group's update is
  theta_b <- theta_b - lr (g_batch,b + u_{C,b}), with u_{C,b} = 2 (1/2 - C) grad_b C computed at every step on the
  intervention bank 4141 at the current weights (not on the minibatch: only a balanced bank makes the decomposition
  exact, so the arm removes the copy term in expectation over minibatches). Other groups train normally.
- **sham**: during the same window, theta_b <- theta_b - lr (g_batch,b + s_b), where s_b is one Gaussian direction per
  run (generator 7000 + seed) re-orthogonalized at every step against grad_b C and grad_b D on bank 4141 and rescaled to
  |u_{C,b}|.

After the window all arms train normally to the horizon t = 4000, or stop once D on the selection bank is >= 0.1 for 5
consecutive logs. Logs: C, D on the selection bank every 10 steps until t0 + 100 and every 100 steps after; the
learnability quantities on bank 4141 (the gain g = sigma_1(dD/dM)/sqrt(d_h), |grad D|^2, |grad_{final Q/K} D|^2,
dD/dt, C, D) every 50 time units and at the window's end; and the modification diagnostics (|u|, |v|, cosines with
grad C and grad D, J1 = <grad_b D, u_{C,b}>) at every 10th window step.

Onset T: the first log with D_sel >= D* = 0.05, interpolated linearly in log D from the previous log (pilot 2's rule).
Paired delays: Delta_sub = T_sub - T_ord, Delta_sham = T_sham - T_ord, per seed.

## Inputs

The 10 branch checkpoints `runs/induction_attention/copy_transfer/trunks/s<seed>/ckpt_<step>.pt` (git-ignored, about
170 kB each) named in `spec.json`, sent with `orch push` after launch. No data tars.

## Commands

From the project root.

1. checks: `set -euo pipefail; uv run --frozen python -m studies.induction_attention.copy_transfer checks`
2. arms: `set -euo pipefail; uv run --frozen python -m studies.induction_attention.copy_transfer arms --spec $EXP_DIR/spec.json --jobs 30 --root runs/induction_attention/copy_transfer/dev_arms; uv run --frozen python -m studies.induction_attention.copy_transfer export --root runs/induction_attention/copy_transfer/dev_arms --out $EXP_DIR/results/arms`

Then `orch finish <id>` and the analysis on the coordinator (`copy_transfer_analysis dev`).

## Expected outputs

`$EXP_DIR/results/arms/s<seed>_<ordinary|sub|sham>/` with `log.jsonl` (about 30-60 kB), `mod.jsonl` (sub and sham
only, a few kB), `meta.json`, `done` (or `failed`/`diverged`). 30 arms.

## Controls

- The ordinary arm with identical minibatches (paired delay), and it replays the trunk.
- The sham arm: same group, same window, same per-step norm, orthogonal to grad C and grad D, so it separates "any
  perturbation of this size in this group delays onset" (chaotic divergence of the SGD path) from the copy-specific
  effect.
- Verification of the implemented updates (`checks`: the sub update equals the ordinary update minus lr u_{C,b} to
  9e-17 with u computed independently as the autograd gradient of -(C - 1/2)^2; the sham has the same norm to 1e-15
  and cosines with grad C and grad D below 1e-15; nothing outside the group moves; grad C matches a central finite
  difference to 1e-8; the ordinary arm replays the trunk exactly), plus the per-step diagnostics in `mod.jsonl`.

## Success and failure criteria

Development, exploratory. Reported per seed and as median and range over the 10 seeds:
- a lasting copy-specific shift is present if the median Delta_sub exceeds twice the median |Delta_sham| in magnitude
  and at least 8 of 10 seeds have Delta_sub of the median's sign;
- otherwise "no lasting shift", and stage 2b may then run only with a zero-delay forecast, and only if the reduced
  dynamics predict zero (session brief's stopping rule); the intervention is not tuned.
The run failed if the checks fail or more than 2 of the 10 seeds are missing an arm. Arms that never cross D* by the
horizon are censored, counted and reported (Delta = +inf for the median), never dropped.

## Time and cost

Measured on the coordinator (1 thread): 7 ms per training step, 0.14 s per bank-4141 gradient (one per window step in
the modified arms), 0.25 s per selection-bank readout. An arm to t of about 1,700 (17,000 steps, 140-270 logs, 200
window steps) is about 3-5 min single-threaded; under 30 concurrent processes on a 32-vCPU worker allow 3x, so about
15 min. With setup (10 min) and finishing, about 30-40 min, about $0.5-0.7 at $0.96/h. Cap 1.5 h, budget $1.5. If the
`checks` step takes over 5 min, the arms run with `--jobs` equal to `$ORCH_CPUS` instead.

## If something fails

- Checks fail: stop, finish the worker, fix on the coordinator.
- An arm raises: it writes `failed` in its folder and is reported as missing for that seed, not rerun.
- At the cap: logs are written line by line, so every arm keeps everything up to its last log; an unfinished arm is
  censored at its last log.

## Fixed rules

- The branch rule (C >= 0.25 and rising, D below D*), the group (final V/O), the window (20 time units from t0), the
  sham construction, D* = 0.05 and the onset rule are fixed by this definition and `spec.json`; one group, one window,
  one sham; no second attempt in this round after a miss.
- Seeds 200-219 and banks 5151, 5252 (stage 2b) are not touched; nor are 100-119, bank 3131 (freeze test), 10-99 or
  bank 303 (pilot 1).

## Questions asked before launch

None asked in this session (the user is away). The user's budget decision for this round, verbatim, in reply to the
round's costed plan: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each stage".
Of the $30, this session's allotment is $8 (from the attention allotment, per the session brief). Spent by this session
so far: $0. This covers launching this definition.

## Review

skipped: exploratory development arms on development seeds; the claim-bearing forecast and its fresh-seed test are a
separate definition (`../fresh/EXPERIMENT.md`) that is reviewed before launch.

## Amendments

None.

## Outcome

Done (worker `s0wrhh84jqif86`, about 12 min of worker time, about $0.19 of the $1.5 budget (orch estimate); results `83d2844`).
- Checks passed on the worker. 30 of 30 arms finished; none censored, missing or diverged.
- Lasting copy-specific shift present: median sub delay 429 (range 270-1041), 10/10 positive; median |sham delay| 6.9
  (range -42.9 to +11.9). Details and the gain deficits: `../DEV_NOTES.md`.
