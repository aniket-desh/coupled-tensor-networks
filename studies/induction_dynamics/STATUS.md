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
| Experiment 6 | **running on CPU** (no pod, $0). Plan and code committed as the preregistration at `3d5a265` (`seq/PLAN.md`, decisions in its section 8): regenerate `retrieval_tree32` seeds 0-2 with dense checkpoints (the original saved no weights), matched key-swap probe families with discovery and held-out banks, nomination by largest discovery <grad_b C, grad_b D>, held-out pulses, paired Adam branches to update 4,000 with threshold D* = D_Bayes/2 = 1.258. Projected about 1.9 CPU-hours per seed. |

No prediction in Experiments 2-5 failed; no forecast input was changed after training.

## Spend

$0 so far. Projected total: $0. Experiment 6 fits on the coordinator CPU (about 5.7 h for three seeds); a GPU alternative was costed at about $0.45-0.75 on one A40 and not needed.
