# induction_dynamics status

Started 2026-12-06 from `BRIEF.md` on branch `induction-dynamics` (code base `e802c31` plus the brief commit
`5028577`). Opus 5.5 session in tmux on the coordinator; the machine shows 1 vCPU, shared with another session.

## Questions asked before launch

- The user's go-ahead, as handed over on 2026-12-06: implement and run the brief with Opus 5.5 agents, budget $50
  ("should be enough considering TTNs are small"). Experiments 1-5 run on the coordinator CPU at no cost; pod spend
  is only for Experiment 6, if it needs a GPU.

## Progress

| Step | State |
|---|---|
| `python -m studies.shared_feature.checks` | passed |
| Experiment 1 (`checks.py`) | **passed**, 59 of 59 checks; raw-prompt loss, gradient and projections agree with the repo network to 1.8e-15, finite differences to 8e-11 |
| Experiment 2 | **done**. Forecasts held: GD η = 0.005 first-sampled crossings 37.860 / 47.460 (shared), 148.905 / 182.090 (blocked), 37.865 / 182.090 (unshared), against ODE 37.844 / 47.438, 148.892 / 182.067, 37.850 / 182.067; every gap < 0.025 and first order in η. Wrong-source peak 0.98452 at t = 42.35 vs forecast 0.98441 at 42.339. Symmetric arm Δ_- = 0 exactly. |
| Experiment 3 | **done**. Clones identical to 1.1e-16; GD time to I = 1 within 0.05% of the forecast for all six; behavioral baseline off by −46% to +95% for γ ≠ 1. Early GD slopes within 0.2% of the exact initial slopes (Euler bias ηλ/4). |
| Experiment 4 | **done**. Predictions from checkpoint weights committed first. u-only pulse = predicted 4 r_C b_C r_D b_D to ≤ 9e-14 at all five checkpoints and all three h; R,B-only and all unshared blocks ≤ 2.2e-12; dense random weights match 4 M00 M11 (signed) to 1.4e-12. |
| Experiment 5 | **done**. Every half-time within 0.03 of its forecast (≤ 0.09%); independent sources = single source at 2t. |
| README | Experiments 1-5 written up; figures 1-4 (PDF + PNG) from `plot.py` |
| Experiment 6 | **running**. Preregistered at `3d5a265` (`seq/PLAN.md`), GPU amendment at `d321557`. Seed 0 done on the coordinator CPU: gate passed (t90 = 2,150); root C nominated at 400/800/1,000 by both rules; held-out sign agreement 30-31/31 blocks, Spearman 0.99-1.00; the step-4 jump fades within a few hundred updates and no crossing moves by a grid step (0/9 nominated pairs). Seeds 1 and 2 on two H100 workers (the user asked, relayed 20:05 UTC), but on each worker the timing step found the 22-thread CPU faster per update (6.4/5.6 ms) than the H100 (8.7/9.4 ms), so by the definitions' rule they run on the worker CPU. Gates passed; nominations committed at `6c55376` (seed 1: C at 500/800/900; seed 2: C at 500, blank leaf A_15 at 900/1,000); pulses and branches running since 20:22 UTC. |

No prediction in Experiments 2-5 failed; no forecast input was changed after training.

## Spend

Two H100 80GB HBM3 workers at $4.39/h each, launched 20:11 and 20:13 UTC with a 1.5 h cap and a $7 budget each:
worst case $13.17 for both. Projected total, if both finish by about 21:00 UTC: about $6.5. Experiments 1-5 and
seed 0 cost $0. The brief's cap is $50.
