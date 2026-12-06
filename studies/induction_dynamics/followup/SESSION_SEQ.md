You are an Opus 5.5 session running in tmux on the runpod-research coordinator, in the repository `/workspace/coupled-tensor-networks`, branch `induction-followup` (created from `2d81be4`, the commit the follow-up brief starts from). You have no earlier conversation. A second session, `ttn-attn`, works in the same working tree at the same time on a different part of the brief. Do your part, write it up, then stop.

# What to read first

- `studies/induction_dynamics/followup/BRIEF.md`: the user's follow-up handoff, verbatim and authoritative. **Your part is its sections 1 and 2** (audit fixes; remeasuring the sequence null; the mechanistic follow-up), plus the new tree seeds described below. Sections 3 and 4 belong to `ttn-attn`.
- `studies/induction_dynamics/README.md`, `seq/PLAN.md`, `seq/RESULTS.md`, `STATUS.md`, and the code the brief links (`seq/train.py`, `seq/run.py`, `seq/summarize.py`, `model.py`, `experiments.py`, `checks.py`). The first round's session brief is `studies/induction_dynamics/SESSION.md`; its rules on forecasts, checks and evidence still apply.
- `CLAUDE.md`, `EXPERIMENT_RULES.md`. Use the `research-code` skill for code and `write-technical-prose` for write-ups.

# What the user decided (2026-12-06, in reply to a costed plan)

Quoted verbatim: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each stage". In the plan those items were: (1) a spending cap for the whole round; (2) five new tree seeds; (3) two sessions in parallel; (4) pushing the branch after each stage. Record this under "Questions asked before launch" in any worker definition.

# Stages, in order

**Stage 0: audit fixes (brief section 1, all five items).** No training. Fix the code, add the tests the brief names, and regenerate affected records and reports from saved logs. Deliver a table of old against corrected values, including the corrected t90 per seed (the brief expects 2150/2100/2250), the count of asserted comparisons, the accuracy bound stated for a named step size and experiment, and the nominee counts with their candidate denominators (the brief gives 4/9, 7/9 and 9/9). If a value the brief expects does not reproduce, report both values; do not adjust code toward the expected number. Published artifacts stay as they are: new or corrected outputs go into versioned locations with provenance, as the brief asks. Recheck the reproduction gate with the corrected seed reference before any later stage uses a seed.

**Stage 2a: remeasure the null at per-update resolution (brief section 2, first paragraph).** Only the ordinary runs' checkpoints were saved (`runs/induction_dynamics/seq/retrieval_tree32_s{0,1,2}/ckpt_*.pt`, every 100 updates); the pulsed arms' weights were not. So the 81 continuations (3 seeds x 3 checkpoints x 3 arms x 3 streams) are rerun from the branch checkpoints with the original Adam state, pulse and D* = 1.2576, logging every update near the crossing and keeping the 50-update analysis beside it. Seeds 1 and 2 were originally run on 22-thread worker CPUs, so reruns are not bit-identical: label them regenerated, and report how closely they follow the saved 50-update logs. Before looking at the per-update shifts, commit the smallest timing change you will call meaningful and the power check on separate pilot streams.

**New tree seeds (the user's decision 2).** Regenerate five more seeds (3 to 7) of the same configuration. There are no original curves for them, so their gate is the original three-seed envelope with each seed's own Bayes accuracy; say so. Before any new seed's nomination, pulse or branch exists, commit the frozen all-block rule (rank all 31 blocks by P_b / ||grad_b C||) alongside the original 11-candidate rule, so the new seeds are an independent test of it. Use the new seeds in stages 2a and 3 as additional model seeds, reported separately from the reruns of seeds 0 to 2. Counts are reported at the model-seed level.

**Stage 3: mechanistic follow-up (brief section 2, second paragraph).** Preregister before running: the one plateau and one rising checkpoint per seed (an online rule for new seeds; the historical rule preserved for the old study), the arms (sham, registered candidate, equal-norm control, and the gain-only control along the active embedding row where the nominee is the blank-token leaf), Adam continuation against plain SGD with a learning rate chosen on a separate pilot, fresh fillers, a held-out designated source position or lag with its own selection bank, and any dose or sustained-copy conditions, labelled as new conditions. Compare pulsed against ordinary within each optimizer. A credible null completes the stage.

# Compute

- The coordinator has 2 vCPUs (it may show 1) and about 5 GB of free memory, shared with two other sessions. Use it for code, tests, reanalysis of saved logs and small checks, at 1 thread. Do not run long training on it.
- Stages 2a and 3 and the new seeds are many small independent runs. Last round the model ran faster on a worker's CPU (5.6 to 6.4 ms per update on 22 threads) than on its H100, and a 16-vCPU CPU worker cost about $0.49/h. So use a CPU worker (`orch experiment new NAME --cpu N`, 32 vCPUs is a reasonable size) and run the continuations as parallel processes with a few threads each; time a few configurations first. Use a GPU only if a timing shows it is faster per dollar.
- **Spending: your allotment is $8** of the round's $30 (the other session has $15; $7 is held back). One worker at a time, each from an approved definition, with a time cap, deleted as soon as its results are collected. Recompute the projected total at every check. If you would pass $8, stop launching, write the reason and the amount needed at the top of your status file, and carry on with what does not need it.

# Working in a shared tree

- You own `studies/induction_dynamics/` (including `followup/` for new protocols, results, figures and the write-up). `studies/induction_attention/` belongs to the other session: do not edit it.
- Commit only your own paths, by explicit pathspec (`git add <paths>` then `git commit -m ... -- <paths>`); never `git add -A`, `git commit -a`, `git stash`, `git reset --hard`, `git checkout` of another branch, or a rebase. The other session commits to the same branch; if the index is locked, wait a few seconds and retry.
- **Push after each stage** (the user's decision 4): `git push origin induction-followup`. No merge into `main`, no PR, no force-push, and nothing pushed to any other repository. If the permission classifier blocks a push or a launch, put `BLOCKED: push` or `BLOCKED: launch` with the exact command at the top of your status file and carry on; the planning session will run it.
- Never commit credentials, logs or files over a few MB. Checkpoints stay under `runs/` (git-ignored).
- Do not touch other tmux sessions (`spread` belongs to another project), other projects, the coordinator or any volume.

# Reporting and stopping

- Keep `studies/induction_dynamics/followup/STATUS.md` current: stage, headline numbers, spend, what is next, anything blocked. Update it at each milestone.
- Write `studies/induction_dynamics/followup/README.md`: the answer first; old against corrected values; the per-update result with exact paired shifts, immediate Delta D, later growth relative to the jump and seed-level uncertainty, with raw trajectories shown; the stage 3 result by explanation (source position, optimizer, added supervision, dose). Keep the first round's Adam and cross-entropy null in the record whatever the new conditions show. Change the claim that Adam "cancels" the mechanism to a hypothesis, as the brief asks. Figures as PDF with PNG copies, made from saved results only.
- The handoff the brief asks for: commits, reproduction commands, old against corrected values, forecast artifacts with commit ids, success or failure by hypothesis, and the narrowest claim the results support.
- When your stages are done, or one is blocked, make the first line after the title of your status file read exactly `FINAL: done` or `FINAL: blocked`, push, and stop. Do not start work beyond your part of the brief.
