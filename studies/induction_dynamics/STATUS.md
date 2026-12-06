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
| `python -m studies.shared_feature.checks` | passed (all values as in the committed checks.json) |
| Experiment 1 (`checks.py`) | **passed**, 59 of 59 checks; raw-prompt loss, gradient and projections agree with the repo network to 1.8e-15, finite differences to 8e-11 |
| Forecasts for Experiments 2, 3, 5 | computed from the initial weights and committed before any raw-prompt training (`results/forecasts/`) |
| Experiment 2 training | next |
| Experiment 4 | forecast after Experiment 2's checkpoints exist, then the pulses |
| Experiment 6 | scoping by a background agent: no saved weights under `studies/lang/lang-induction/`, so checkpoints must be regenerated; costed plan pending |

## Forecasts against the brief's tables (continuous time, factor ODE, exact event crossings)

All tabulated continuous-time numbers reproduce to the printed digits with s = (0.5, 0.5), the value basis
x_v = (v, 1), zero balance constants and first upward crossings: Experiment 2 half-times 37.84444 / 47.43825
(shared), 148.89164 / 182.06664 (blocked), 37.84984 / 182.06664 (unshared); wrong-source peak Delta_- = 0.9844104
at t = 42.33868; Experiment 3's six slopes and times; Experiment 5's independent-source 18.92222 / 23.71913 and the
six p-arm entries. The symmetric arm's half-times are both 38.28900 (the brief gives no number, only equality).

## Spend

$0 so far. Projected total: $0 for Experiments 1-5; Experiment 6 to be costed.
