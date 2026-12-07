# Induction follow-up round: the post figure and handoff

The figure the post stands on is `figures/fig_post.pdf` (PNG copy beside it), made by `plot.py` from saved results only.
The Zulip draft is `ZULIP_DRAFT.md` (not posted). The write-up of the copy-specific transfer test and the key-swap check
is `../induction_attention/copy_transfer/README.md`.

![post figure](figures/fig_post.png)

*(a) Function-matched TTN clones ($D(0) = 10^{-4}$, $\gamma = \tfrac12, 1, 2$): identical outputs on every prompt
(diamond), exact factor-ODE forecasts (lines) and raw-prompt GD at $\eta = 0.001$ (circles); the ticks mark the forecast
crossings of $I = 1$. (b) Left: the bridge's decade delays $T(D_0/10) - T(D_0)$ at $D_0 = 10^{-8}$ for the TTN, the
factored shifted-key head and the direct-score head, forecast (bars) against GD at $\eta = 0.005$ and its Richardson
extrapolation. Right: the ordinary two-layer transformer's measured growth rate of D over the fixed-gain law $2g$ (pilot 2,
development seeds 0-9, exchangeable sampler), beside the shifted-key one-layer control (seeds 0-3). (c) Left: the
preregistered forecast of the paired onset delay (copy term removed from final V/O for 20 time units, minus ordinary)
against the observed delay for fresh seeds 200-219 (circles; shaded: within 40% of the forecast, the preregistered
tolerance); the shams' observed delays at their forecast 0 (squares); the constant and zero-delay baselines' forecasts
(dotted verticals); and, for reference, part 1's layer-1 freeze on its development seeds (crosses; it missed and has no
fresh-seed phase). No seed was censored or missing. Right: seed 200, chosen in the preregistration: D for the three
arms, the window, the forecast onsets (ticks) and the observed onsets (dots).*

## Results in one place

| question | where | outcome |
|---|---|---|
| TTN clones: different futures from identical behaviour | `../induction_dynamics/README.md`, experiment 3 | every forecast within 0.05% (preregistered) |
| bridge: small-seed delays 1.45054, 2.30259, 0 | `../induction_attention/README.md`, stage 1 | reproduced (forecast committed first) |
| part 1: layer-1 freeze, R = 1.303 | `../induction_attention/pilot2/README.md` | missed on development seeds (median 1.478, 2/10 in tolerance); fresh phase not run |
| part 2: copy term removed from final V/O | `../induction_attention/copy_transfer/README.md` | effect 20/20 fresh seeds (median delay 527, sham <= 33); per-seed forecast not supported (13/20 within 40%, loses to the constant baseline 227 vs 96) |
| part 3: key swap at the later value position | same | swap moves D by <= 2.7% of D up to onset; third key removes 36-45% (exploratory) |
| sequence TTN: timing of the nominated pulse | `../induction_dynamics/followup/README.md` | no meaningful timing change at per-update resolution, seeds 0-2 (-1.96 updates, -8.1 to +4.2) and 3-7 (-1.24, -5.2 to +2.7); stage 3: the same null under SGD at the rise (-0.1, -0.4 to +0.1), inconclusive at the plateau; a fourfold or sustained pulse delays the plateau crossing by 35 and 31 updates (`05c3ed6`) |

## Forecast and result commits

Each forecast commit precedes the runs it forecast (all on branch `induction-followup`).

| test | forecast committed | runs and results |
|---|---|---|
| TTN experiments 2, 3, 5 / 4 | `d864ccf` / `e0819b2` | as in `../induction_dynamics/README.md` |
| bridge (stage 1) | `1f986a5` | as in `../induction_attention/README.md` |
| part 1, layer-1 freeze | `2dcd4fb` (definition approved `ca0e752`) | branches `783cc54`, scored `2d413f2` |
| part 2, development definition | `5ab7b48` | arms `83d2844`, scored `b35f74d` |
| part 2, fresh-seed rule (reduced dynamics, calibration, tolerances, scoring) | `2538437` (before any fresh seed trained) | |
| part 2, per-seed forecasts and arms spec | `d133c3b` (after the trunks reached their branch points, before any arm) | arms `d4f4ffe`, scored `07774e2` |
| part 3 | none (exploratory) | `129a075` |
| sequence TTN stage 2a | `81bbc04` (nominations) | `98e714d` |
| sequence TTN stage 3 | `04fe505` (preregistration and definition) | runs `07d15d6`, analysed `05c3ed6` |

## Reproduce

From the repository root, CPU only (`uv run --frozen` if the environment is not active):

```bash
# part 2, development (trunks and measurements on one CPU thread; arms on a 32-vCPU worker)
python -m studies.induction_attention.copy_transfer checks
python -m studies.induction_attention.copy_transfer trunk --seeds 0-9 --t_max 60
python -m studies.induction_attention.copy_transfer measure --seeds 0-9      # writes measure_0-9.json; summarize_measure merges
python -m studies.induction_attention.copy_transfer arms --spec studies/induction_attention/copy_transfer/dev/spec.json --jobs 30 --root runs/induction_attention/copy_transfer/dev_arms
python -m studies.induction_attention.copy_transfer export --root runs/induction_attention/copy_transfer/dev_arms --out studies/induction_attention/copy_transfer/dev/results/arms
python -m studies.induction_attention.copy_transfer_analysis dev
# part 2, fresh seeds
python -m studies.induction_attention.copy_forecast calibrate
python -m studies.induction_attention.copy_transfer trunk --seeds 200-219 --t_max 60 --interv interv_fresh --score eval_fresh
python -m studies.induction_attention.copy_transfer measure_fresh --seeds 200-219
python -m studies.induction_attention.copy_forecast forecast
python -m studies.induction_attention.copy_transfer arms --spec studies/induction_attention/copy_transfer/fresh/spec.json --jobs 32 --root runs/induction_attention/copy_transfer/fresh_arms
python -m studies.induction_attention.copy_transfer export --root runs/induction_attention/copy_transfer/fresh_arms --out studies/induction_attention/copy_transfer/fresh/results/arms
python -m studies.induction_attention.copy_forecast score
# part 3 (needs pilot 2's checkpoints under runs/induction_attention/pilot2/)
python -m studies.induction_attention.copy_keyswap
# figures
PYTHONPATH=. python studies/induction_attention/copy_transfer/plot.py dev fresh
PYTHONPATH=. python studies/induction_post/plot.py
```

The development arms take about 12 minutes on a 32-vCPU worker and the fresh arms about 27; trunks, measurements,
forecasts, scoring and part 3 run on one thread in minutes.

## Spend for this round

The user's budget for the round, verbatim: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah
push after each stage". Worker pods only, orch estimates (hourly rate x time) after every worker was deleted; the shared
coordinator is not counted.

| session | workers | spend |
|---|---|---|
| `ttn-seq` (sequence TTN) | `jnrkd0szhhyurx` $2.38; `g7x2qwkq9oen3r` $1.98 | $4.36 |
| attention, pilot 1 (stage 4a) | `oqoxvk4xwohq9t` | $0.22 |
| `ttn-attn2` (pilot 2, part 1) | retrain $0.81, path $0.27, step 4 $0.17 | $1.25 |
| `ttn-copy` (parts 2-4) | development $0.19, fresh $0.43 | $0.62 |
| total | | about $6.45 of $30; no worker left running |

No interactive artifact was made for the post; the brief asked for the figure and the draft only.
