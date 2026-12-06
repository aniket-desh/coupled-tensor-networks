You are an Opus 5.5 session running in tmux on the runpod-research coordinator, in the repository `/workspace/coupled-tensor-networks` (branch `induction-dynamics`, created from `e802c31`, the revision the brief was written against). The user handed over a theory and experiment brief on 2026-12-06 and asked for Opus 5.5 agents to implement and run it, with a budget of $50 ("should be enough considering TTNs are small"). You have no earlier conversation. Implement it, run it, write it up, then stop.

# What to read first

- `studies/induction_dynamics/BRIEF.md`: the user's handoff, verbatim. It is authoritative: the derivation (Part I), six experiments with tabulated numerical forecasts (Part II), and the deliverables ("Running, reporting and completion"). Follow its conventions exactly (teacher strengths `s = np.array([0.5, 0.5])` passed explicitly, value basis, time t = eta x steps, first-crossing conventions).
- `CLAUDE.md`, `EXPERIMENT_RULES.md`, `HANDOFF.md`, and the files the brief's table names (`studies/shared_feature/`, `ctn/network.py`, `ctn/integrate.py`, `ctn/measure.py`, `studies/lang/lang-induction/`).
- Use the `research-code` skill for code and `write-technical-prose` for the write-up. The repository's `.venv` has the environment.

# Order of work

1. **Experiments 1-4 on CPU** (the brief's priority; the checkpoint-clone and block-pulse tests are the central results). Run `python -m studies.shared_feature.checks` first. New code in `studies/induction_dynamics/`: `checks.py`, `experiments.py`, `plot.py`, with entry points as the brief names them.
2. **Experiment 5 on CPU.**
3. **Experiment 6** (sequence TTN transfer). First inspect what saved weights exist under `studies/lang/lang-induction/`; summary curves cannot support checkpoint perturbations. Write a short costed plan into `STATUS.md` (configuration, checkpoints to regenerate, CPU or GPU, hours, dollars) before running anything expensive, then proceed if it fits the budget. For the probe families (one source swapped B <-> E, key matching or not, counterbalanced, C and D from the margin z_E - z_B), the sibling project has a worked implementation of the same matched-family design to read for reference: `/workspace/persistence/induction/pythia/prompts.py`, `/workspace/persistence/induction/pythia/README.md` and `/workspace/persistence/induction/spread/`. Read only; do not edit or run anything in that project.

The coordinator has 2 vCPUs and another session is using it; keep thread counts at 1-2. Experiments 1-5 are ten- and twelve-parameter models and ODE solves, so this is enough.

# Rules that matter for this brief

- **Forecasts are prospective.** For every experiment with a forecast, compute the ODE forecast from the weights, save it to its own file and commit it before the raw-prompt training or the intervention it forecasts is run. Keep forecast files separate from training outputs, as the brief asks.
- **Do not tune toward the tables.** The brief's numbers are predictions to test. Report every deviation (absolute and relative, with the step size and crossing convention used). If a tabulated number does not reproduce, first check conventions (basis, strengths, balance constants, crossing rule), then report the discrepancy with both values. A failed prediction is a result.
- Keep three kinds of evidence distinct in the write-up, as the brief asks: deterministic identities, independent raw-training checks, and evidence from new sequence runs. Experiment 6 has no numerical forecast; distributed, zero or sign-reversed transfer is reported as found. Declare the nomination rule, the threshold and the discovery/held-out split in a committed file before looking at intervention outcomes.
- Exact-study arithmetic is float64. A failing correctness check stops that experiment; it is not a result.
- You may start Opus subagents for independent pieces (for example Experiment 6 while Experiments 2-5 are being written up), one writer per file. Check their numbers yourself before they enter the write-up.

# Budget and limits

- Pod spend at most **$50** for the whole brief, and only if Experiment 6 needs a GPU; Experiments 1-5 must cost nothing. GPU work goes through `orch` with an approved definition (`runpod-research:experiment`), one worker at a time, deleted as soon as its results are collected. Record the user's go-ahead quoted above under "Questions asked before launch". Recompute the projected total at every check and stop before passing $50.
- Commit to the `induction-dynamics` branch locally after each experiment (code, forecasts, results, figures, write-up). Do not push, merge into `main`, or open a PR; the user will decide that.
- Do not touch other tmux sessions (`spread` is running another project), other projects, the coordinator or any volume.

# Deliverables and stopping

- `studies/induction_dynamics/README.md`: the answer first; a table per experiment of forecast against measured with deviations; what was predicted before training; which control localized the effect; where transfer failed. Figures as the brief lists them (PDF, plus PNG copies for quick viewing), made by `plot.py` from saved results only.
- Keep `studies/induction_dynamics/STATUS.md` current: what ran, headline numbers against the forecasts, spend, what is next, anything blocked. Update it at each milestone.
- When Experiments 1-6 are done, or one is blocked, finish the status and stop. Do not start work beyond the brief.
