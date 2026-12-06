# induction_dynamics status

FINAL: done

All six experiments of `BRIEF.md` are finished, written up in `README.md` and committed on the local branch
`induction-dynamics`. Nothing is pushed or merged from this session; the planning session does the push. No worker is
running (`orch ls`: "no running workers for this project"). Final update 2026-12-06, about 21:10 UTC.

## Questions asked before launch

- The user's go-ahead, as handed over on 2026-12-06: implement and run the brief with Opus 5.5 agents, budget $50
  ("should be enough considering TTNs are small").
- Relayed by the planning session at 20:05 UTC, verbatim: "if there's only 2 other seeds, maybe spin up a h100 for
  each? seeds 1 and 2". This was the go-ahead for two GPU workers in parallel, within the $50 total.
- Relayed at 19:40 UTC, verbatim: "once the final experiment is done, push the code, plots, results, write-ups for
  the TTN induction stuff. give me a link to the commit". The planning session does the push.

## Results

| Experiment | Result |
|---|---|
| 1, raw-prompt interface | 59/59 checks pass; raw prompts agree with the repo network to 1.8e-15 |
| 2, trajectory and blocked copy update | every forecast held: GD η = 0.005 crossings within 0.023 of the ODE (37.860 / 47.460 shared, 148.905 / 182.090 blocked, 37.865 / 182.090 unshared); wrong-source peak 0.98452 at t = 42.35 against 0.98441 at 42.339 |
| 3, identical behavior, different futures | clones identical to 1.1e-16 reach I = 1 at 5.3 / 10.2 / 19.0 (d = 1e-4), within 0.05% of the forecasts from weights; the behavioral baseline misses by −46% to +95% |
| 4, block localization | the u-only pulse equals 4 r_C b_C r_D b_D to ≤ 9e-14; R,B-only and every unshared block ≤ 2.2e-12; dense weights match the signed 4 M00 M11 |
| 5, two sources | every half-time within 0.03 (≤ 0.09%) of its forecast; independent sources = single source at 2t |
| 6, sequence TTN transfer | nomination transfers to held-out prompts in 9/9 (seed, checkpoint) cases (signs 278/279, Spearman ≥ 0.991, nominee beats control 9/9), but pulses don't make selective copying arrive earlier (0 grid steps in 27/27 nominated pairs, nothing censored); under Adam |

No forecast input was changed after training, and no numerical prediction failed. Each forecast and each Experiment 6
nomination was committed before the run it predicts.

Deviations from the plan, all recorded:
- Seeds 1-2 ran on worker CPUs, because the H100 was slower per update for this 470k-parameter model.
- `seq/checks.py` now tolerates float32 rounding differences (7e-7 relative) on other CPUs; on the coordinator the comparison is still bitwise.

## Spend

Two H100 80GB HBM3 workers, about 30 minutes each at $4.39/h: about $4.28 in total by orch's estimate ($2.17 and
$2.11; Runpod's bill had not posted). Both were deleted as soon as their results were collected. Experiments 1-5 and
seed 0 ran on the coordinator at $0. Budget: $50.

## Where things are

- `README.md`: the write-up, with forecast-versus-measured tables for every experiment.
- `figures/`: fig1-fig6, as PDF and PNG.
- `results/` and `results/forecasts/`: Experiments 1-5.
- `seq/`: Experiment 6, including `PLAN.md` (the preregistration and its amendment), `RESULTS.md` (the fact sheet) and `results/`.
- `gpu-s1/` and `gpu-s2/`: the worker definitions, with their outcomes.
- Experiment 6 checkpoints for all three seeds (188 MB each) are git-ignored, under `runs/induction_dynamics/seq/` on the coordinator. The worker seeds' copies also stay on the global volume with each worker's published results.

Nothing is blocked, and nothing beyond the brief was started.
