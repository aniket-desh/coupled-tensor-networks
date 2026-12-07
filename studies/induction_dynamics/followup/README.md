# Follow-up: audit fixes, the sequence null at per-update resolution, and what changes it

This is the sequence half of the follow-up brief ([`BRIEF.md`](BRIEF.md) sections 1 and 2, plus five new tree seeds); the attention half is in `studies/induction_attention/`. Everything here was preregistered in [`PLAN.md`](PLAN.md) before the data it governs existed, and the commits below show the order.

**The answer.** The first round's null survives a measurement at every update. A copy pulse along the nominated block's ∇C, the block whose gradient product predicts held-out selective copying, does not make selective copying arrive meaningfully earlier in the width-32 retrieval TreeTN under Adam. Measured at per-update resolution against a smallest meaningful change of 10 updates fixed in advance, the seed-level mean shift of the D* crossing is −2.0 updates for the three original seeds (90% interval −8.1 to +4.2) and −1.2 for five new seeds (−5.2 to +2.7). The pulse's jump in D would, if kept as a head start, move the crossing about 18 updates earlier, so the jump is lost before the crossing; only the blank-leaf nominations keep part of it, and even they move the crossing by about 2 updates. Stage 3 finds the same null under plain SGD at the rise checkpoint, where the pulse's jump fades even faster than under Adam, so the lost head start isn't Adam's doing there. At the copy plateau, a pulse four times larger, or the same total spread over 200 updates, delays the crossing by 30-35 updates instead of advancing it, and neither a fresh-filler bank nor a second source position reveals an effect the held-out bank missed. The audit corrections change no conclusion of the first round, and the all-block nomination rule chosen after the fact on seeds 0-2 is confirmed on the new seeds (13 of 15 checkpoints).

## 1. Audit fixes: old against corrected values

Every correction in brief section 1 was made in code with a regression test (`tests.py`, 9 tests), and every affected record was regenerated from saved logs into versioned locations; the first round's files are unchanged. The values the brief expected all reproduce. The full table, the crossing conventions and the code changes are in [`STAGE0.md`](STAGE0.md).

| Item | Published | Corrected |
|---|---|---|
| t90 per seed, reproduction gate (updates) | 2,150 / **2,050** / 2,250 | 2,150 / **2,100** / 2,250, each seed's own Bayes accuracy; all gates still pass |
| asserted comparisons in the toy checks | "59" | **57** (2 were diagnostics); 69 after adding the key-blind copier f = v and its two-source analogue, 0 failed |
| GD vs ODE crossing accuracy at η = 0.005 | "within 0.1%" | E2 ≤ 0.02336 (0.046%); E3 clones ≤ 0.01977 (**0.220%**); E5 ≤ 0.02766 (0.088%); all three ≤ **0.02766**, first-sampled crossings |
| historical nominee = held-out winner over all 31 blocks | not reported (9/9 among its 11 candidates) | **4/9** |
| always the root = held-out winner among the 11 | not reported | **7/9** |
| all-block rule (largest P_b/‖∇_b C‖ over 31) = held-out winner over 31 | not reported | **9/9**, exploratory, frozen before seeds 3-7 |
| ODE half-time event | fixed at 0.25 | s/2 or an explicit threshold; no saved forecast changes (all used s = (0.5, 0.5)) |
| step-3 α without a stable value | scored | marked invalid and excluded; 0 of 9 in the saved data |
| end-to-end toy rerun into `results/toy/` | | bit-identical to every published forecast and result (1,204 numbers, 118 arrays) |

The first round's README said Adam's per-coordinate normalization "cancels" the mechanism the theory relies on. Nothing measured that, so it is recorded as a hypothesis, which stage 3 tests by running the same pulses under plain SGD.

## 2. Five new seeds and the all-block rule

Seeds 3-7 of the same configuration were regenerated on a CPU worker. There are no original curves for them, so their gate is the original three-seed envelope with each seed's own Bayes accuracy. All five pass: t90 = 2,150, 2,000, 2,150, 2,150 and 2,150 updates, with every diagnostic loss inside the widened envelope. Their branch checkpoints come from an online plateau rule (first checkpoint ≥ 300 with C ≥ 1.0 and D ≥ 0.02), which gave 400, 400, 500, 500 and 500.

The registered rule nominated the root C at every plateau checkpoint and the blank query-side leaf A_15 at 7 of the 10 rise checkpoints (the root at the other 3). The all-block rule named the root at the plateaus and a left-half level-1 node, W1_0 or W1_2, at every rise checkpoint. Those nodes merge the key and value of pairs 0-2, which are competitor positions in half of the probe families and never the designated source.

**The all-block rule holds on the new seeds.** It named the block with the largest held-out equal-norm response over all 31 blocks at 13 of 15 checkpoints, and at every checkpoint in 4 of the 5 seeds. The preregistered bar was at least 12 of 15 and more than both baselines on the same data. Always naming the root gets 5/15, and the largest raw P_b over all 31 blocks gets 12/15, so the rule clears the stronger baseline by one checkpoint. The registered 11-candidate rule picks the held-out winner among its own candidates at 12 of 15 checkpoints (9/9 on seeds 0-2). Signs of the held-out response agree with discovery P_b in 456 of 465 block-checkpoint pairs.

## 3. Stage 2a: the sequence null at per-update resolution

**What was rerun.** The first round's 81 continuations (seeds 0-2 × 3 branch checkpoints × ordinary, nominated and control arms × 3 minibatch streams) restart from the saved ordinary checkpoints with the saved Adam state, the same pulse and ε, and D* = 1.2576, to update 4,000. Seeds 3-7 ran the same protocol at their own checkpoints and nominations (135 runs). Held-out D is logged every update for 50 updates after the pulse and every 10 updates within 200 of the expected crossing. The first logged D ≥ D* is refined to every update from buffered model states, which gives values identical to per-update logging (PLAN amendment 2). All runs were on a worker CPU, so they are regenerated, not bit-identical. For seeds 0-2 they follow the first round's saved 50-update logs to within 1.4e-6 in D, with the same 50-update grid crossing in all 81 runs.

**What counts as meaningful, and the power to see it** (committed before any rerun shift was inspected). The smallest meaningful timing change is 10 updates: the pulse adds 0.25 nats of copy, about 40 updates of copy learning, and 10 updates is under 1% of the time to D*. On separate pilot streams, an equal-norm sham pulse in the nominee's block shifted the crossing by −0.08 ± 0.30 updates (mean ± SD over 27 pairs). By resampling, the decision rule then says "no meaningful timing change" with probability 1.00 when the true shift is 0. It calls "meaningful acceleration" with power ≥ 0.8 for any true shift of 10.25 updates or more, and finds an interval above zero for any shift of 2 or more. The pilot also measured what the first round's resolution could see: interpolating the 50-update grid misplaces a run's crossing by a median of 7.1 updates and at most 29.9. That error is as large as the first round's interpolated shifts.

**Result.** Shifts are t*_ordinary − t*_arm, positive when the pulsed arm crosses earlier, at per-update resolution, with the seed as the unit (each seed's mean over its 3 checkpoints × 3 streams).

| | seed means (updates) | mean | 90% t-interval | preregistered decision | 50-grid shift = 0 |
|---|---|---|---|---|---|
| nominated, seeds 0-2 | −5.89, −1.33, +1.33 | −1.96 | −8.1 to +4.2 | no meaningful timing change | 27/27 |
| nominated, seeds 3-7 | +1.22, −8.00, +1.44, +1.56, −2.44 | −1.24 | −5.2 to +2.7 | no meaningful timing change | 38/45 |
| control, seeds 0-2 | −8.56, −1.33, −2.33 | −4.07 | −10.7 to +2.5 | inconclusive | 26/27 |
| control, seeds 3-7 | −9.44, −6.67, −0.56, −4.00, −1.78 | −4.49 | −7.9 to −1.0 | no meaningful timing change | 40/45 |

None of the 216 runs is censored, and every crossing was located at per-update resolution. Pair-level shifts of the nominated arm range from −17 to +2 updates (seeds 0-2) and −41 to +8 (seeds 3-7). The large delays come from single pairs where D runs almost flat just under D*, so a deficit of about 0.01 in D moves the crossing by tens of updates. The control pulses, which barely change D at the branch, delay the crossing by about 4 updates on average, and the largest delays (up to 43 updates) are at the plateau checkpoints. That matches the first round's later dip after fusion-block controls.

**Figure 7** ([PDF](figures/fig7_2a_shifts.pdf), ![](figures/fig7_2a_shifts.png)). Paired shifts for every pair, per update (filled) against the first round's interpolated 50-update grid (open), with seed means as bars and the ±10-update band.

**The jump does not last.** The nominated pulse raises held-out D by a median of 0.005 at the plateau and 0.035-0.048 at the rise checkpoints. The shift a pure translation along the ordinary curve would give (the jump divided by the ordinary arm's dD/dt at the branch) is a median of 18.5 updates for both seed groups. The observed shifts are near zero, so the head start disappears before D reaches D*. The growth of the advantage relative to the jump, ΔD(τ)/ΔD(0), depends on the block, and the new seeds reproduce the first round's pattern:

| nominee, checkpoint | pairs (seeds) | τ = 50 | τ = 200 | τ = 500 | τ = 1,000 | ΔD(1,000) |
|---|---|---|---|---|---|---|
| root C, plateau | 24 (all 8) | 0.48 | 2.39 | 5.40 | −3.17 | −0.018 |
| root C, rise | 21 (0, 1, 4, 7) | 0.07 | 0.10 | −0.36 | −0.45 | −0.023 |
| blank leaf A_15, rise | 27 (2, 3, 5, 6, 7) | 0.12 | 0.13 | 0.22 | 0.30 | +0.014 |

(medians over pairs). At the copy plateau the root pulse's advantage grows for a few hundred updates and then reverses into a deficit. At the rise it decays and reverses. Only the blank-leaf pulse keeps a fraction of its jump for 1,000 updates, and its median crossing shift is still +2 updates.

**Figure 8** ([PDF](figures/fig8_2a_trajectories.pdf), ![](figures/fig8_2a_trajectories.png)). Left and middle: raw held-out D of seed 0's three arms from its early-rise checkpoint on stream 0 (the preregistered example), with the refined per-update points at the crossing. Right: ΔD(τ)/ΔD(0) for every nominated pair.

## 4. Stage 3: optimizer, source position, supervision and dose

**Design** (PLAN.md section 3, committed at `04fe505` before any stage-3 run). Each of the 8 seeds branches at one plateau checkpoint and one rise checkpoint (the first with D ≥ 0.25 D*, update 800 or 900), on continuation streams 1 and 2. Each explanation of the null is varied one at a time from the stage 2a baseline:

- *optimizer*: the same pulses followed by plain SGD (no momentum, constant LR 0.1 from the section 3a pilot, fresh optimizer, to step0 + 4,000) instead of the carried-over Adam state and schedule (to update 3,000);
- *dose* (new condition, Adam only): 4ε along the nominee's ∇C;
- *added supervision* (new condition, Adam only): the same 4ε total added as ε/50 per update over the first 200 updates, along the nominee's current unit ∇C, recomputed every 10 updates;
- *source position and fillers* (Adam only): every Adam run is also read on a fresh-filler bank and on a bank whose designated source sits at position 1 instead of 3, each with D* = 1.2576.

Every condition has an equal-norm sham in the nominee's block, orthogonal to its ∇C and ∇D, and the registered equal-norm control. At the rise checkpoint there are two more arms: a pure gain change of the blank token's embedding row where the nominee is A_15 (4 seeds), and the frozen all-block nominee where it differs from the nominee and control (7 seeds). Each pulsed arm is compared with the ordinary arm of the same optimizer, checkpoint and stream. The primary cell pools all 8 seeds (n = 8 seed means). All 364 runs finished, and none is censored.

Ordinary SGD is slower: from the branch to D* it takes a mean of 2,406 updates from the plateau and 787 from the rise, against Adam's 732 and 379. So SGD's smallest meaningful change scales by the ratio of medians, to 33.5 updates at the plateau and 21.1 at the rise.

**Figure 9** ([PDF](figures/fig9_stage3.pdf), ![](figures/fig9_stage3.png)). Seed means, 90% intervals and decisions for every primary cell, each with its own ±δ_min band. **Figure 10** ([PDF](figures/fig10_stage3_growth.pdf), ![](figures/fig10_stage3_growth.png)). Growth of the pulse's advantage relative to its jump, ΔD(τ)/ΔD(0), for every nominated and dose4 pair.

| primary cell (all 8 seeds, held-out bank) | mean shift | 90% t-interval | δ_min | decision |
|---|---|---|---|---|
| SGD rise: nominated | −0.1 | −0.4 to +0.1 | 21.1 | no meaningful timing change |
| SGD rise: sham / control | −2.5 / −2.7 | −7.4 to +2.3 / −7.5 to +2.1 | 21.1 | no meaningful timing change (both) |
| SGD rise: gain / all-block | 0.0 / 0.0 | 0.0 to +0.1 / 0.0 to 0.0 | 21.1 | no meaningful timing change (both) |
| SGD plateau: nominated | −11.1 | −23.4 to +1.1 | 33.5 | inconclusive |
| SGD plateau: sham / control | −3.3 / −4.1 | −17.1 to +10.5 / −9.2 to +0.9 | 33.5 | inconclusive / no meaningful timing change |
| Adam rise: nominated | −0.9 | −7.5 to +5.7 | 10 | inconclusive |
| Adam rise: sham / control | 0.0 / −0.9 | −0.1 to +0.1 / −1.9 to 0.0 | 10 | no meaningful timing change (both) |
| Adam rise: gain / all-block | +5.2 / +3.9 | −0.5 to +10.9 / +1.4 to +6.3 | 10 | inconclusive (both) |
| Adam rise: dose4 / sustained (new) | −5.0 / −3.0 | −20.2 to +10.3 / −15.2 to +9.2 | 10 | inconclusive (both) |
| Adam plateau: nominated | −2.1 | −4.1 to −0.1 | 10 | no meaningful timing change |
| Adam plateau: sham / control | +0.1 / −5.7 | −0.3 to +0.4 / −8.0 to −3.4 | 10 | no meaningful timing change / inconclusive |
| Adam plateau: dose4 (new) | −35.3 | −52.8 to −17.9 | 10 | **meaningful delay** |
| Adam plateau: sustained (new) | −30.7 | −44.9 to −16.5 | 10 | **meaningful delay** |

Seeds 0-2 and 3-7 separately, every bank, the arm-minus-sham decisions and every pair are in `results/stage3/mech.json`. The dose4 and sustained delays at the plateau appear in both seed groups (−20.0 and −15.0 for seeds 0-2, −44.5 and −40.1 for seeds 3-7), and each group alone reaches "meaningful delay".

**Optimizer.** The first round's hypothesis predicts a null under Adam and acceleration under SGD. At the rise checkpoint SGD gives a clean null for every arm, and the nominated pulse's mean shift is a tenth of an update. The pulse does take effect: it raises D by a median of 0.036, the same jump as under Adam. Under SGD the jump falls to 23% of its size within 10 updates and to 10% within 50, while under Adam it is still at 57% after 10 updates and at 13% after 50 (figure 10, right). So the head start is erased under both optimizers, and faster under SGD, and Adam's normalization isn't needed to explain the null at the rise. The Adam rise cell is inconclusive only because two of its eight seed means fall outside ±10: seed 6 at +11.9 and seed 7 at −22.3. Its interval, −7.5 to +5.7, lies inside the band.

At the plateau the SGD test cannot resolve the effect. Near D*, held-out D under SGD at LR 0.1 moves by about 0.05 from one update to the next, against 0.002 under Adam. D drops back below D* after first crossing it in 140 of the 150 SGD runs, so the first crossing is defined only to within tens of updates. Two pairs of the 16 decide the nominated cell, seed 2 stream 2 (−50) and seed 5 stream 2 (−100), and the sham moves the same two crossings by +47 and −100. The growth ratios are paired differences in D at fixed delays and don't depend on locating the crossing. Under SGD the plateau pulse's advantage is 0.29 of its jump after 50 updates, 0.76 after 200, 1.88 after 500 and 0.29 after 1,000, which is no sustained growth beyond the jump.

This noise also limits PLAN amendment 2's equivalence. Refining the first logged crossing from the previous 50 states gives the per-update crossing when D rises smoothly, as it does under Adam (16 of 214 Adam runs drop back below D* inside the refined window). Under SGD it gives the first crossing within the 50 updates before the first logged one, which can be later than an earlier brief crossing between grid points.

**Dose (new condition).** Four times the pulse gives four times the jump: 0.021 against 0.0052 at the plateau, and 0.144 against 0.036 at the rise. At the rise the larger jump decays in the same proportion, to 10% after 50 updates and to about zero by 500, and the mean shift is −5.0 with seed means from −42.5 to +22.0. At the plateau it delays the crossing by 35 updates, and the arm-minus-sham decision is also "meaningful delay". By the preregistered mapping, only "no meaningful timing change" counts against an explanation, so the verdict is inconclusive, but the measured direction is the opposite of the prediction.

**Added supervision (new condition).** Spreading the same 4ε over 200 updates gives the same picture as dose4: a 31-update delay at the plateau ("meaningful delay", also against the sham) and an inconclusive −3.0 at the rise. A longer push along ∇C doesn't help where a single push doesn't.

At the copy plateau the advantage under Adam follows the shape stage 2a found for root pulses (figure 10, left). It grows to 2.4 times the jump after 200 updates and 5.5 times after 500, then turns into a deficit of 3.2 times the jump by 1,000, after the ordinary crossing at about 730. With the nominated ε the deficit arrives too late to move the crossing by more than 2 updates; dose4 and sustained push the same shape far enough to delay the crossing by 30-35.

**Source position and fillers.** The nominated pulse gives "no meaningful timing change" on the fresh-filler bank (−2.5 at the plateau, 0.0 at the rise) and on the position-1 bank (−2.1, +0.2), so no bank shows an effect the held-out bank hides. Verdict: against. Descriptively, on a separate position-1 selection bank, the frozen all-block rule names the root C at every plateau checkpoint, as the position-3 nominee does, and a left-half level-1 node (W1_0, W1_2 or W1_3) at every rise checkpoint, where the registered position-3 nominee ranks 2nd to 6th.

**Gain and all-block arms.** These are the only arms with positive mean shifts under Adam: +5.2 for the blank-row gain change and +3.9 for the all-block nominee at the rise, both inconclusive and both below 10 updates. They are also the only pulses that keep part of their jump under Adam, about 46% (gain) and 35% (all-block) after 1,000 updates. Under SGD, where both shift the crossing by 0.0, they keep 8% and 4%. Where Adam differs from SGD here, it preserves the pulse slightly better.

## 5. What the results support

| Hypothesis | Test | Outcome |
|---|---|---|
| The first round's grid-level null reflects a real absence of a meaningful timing effect, not the 50-update resolution | stage 2a, nominated arm, both seed groups | **supported**: no meaningful timing change at per-update resolution; power ≥ 0.8 for shifts ≥ 10.25 updates |
| The all-block rule (frozen after stage 0) identifies the block with the largest held-out response | step 3 on seeds 3-7 | **supported**: 13/15, above both baselines (5/15, 12/15) |
| The registered nominee is the held-out winner among its 11 candidates | step 3 on seeds 3-7 | holds at 12/15 (9/9 on seeds 0-2) |
| Adam's per-coordinate normalization removes the speed-up a copy pulse would give ("Adam cancels") | stage 3, nominated arm under SGD against Adam | **against at the rise**: SGD gives no meaningful timing change (−0.1, −0.4 to +0.1), and the jump fades faster under SGD than under Adam. **Inconclusive at the plateau**: SGD crossing times are too noisy to resolve δ_min = 33.5 (−11.1, −23.4 to +1.1; the sham is inconclusive too) |
| The pulse is too small | dose4, Adam (new condition) | inconclusive by the preregistered mapping; at the plateau a **meaningful delay** of 35 updates, the opposite of the predicted acceleration; at the rise −5.0 (−20.2 to +10.3) |
| A single pulse is too brief | sustained, Adam (new condition) | inconclusive by the mapping; at the plateau a **meaningful delay** of 31 updates; at the rise −3.0 (−15.2 to +9.2) |
| The held-out bank hides an effect at other fillers or another source position | fresh-filler and position-1 banks | **against**: no meaningful timing change on both banks at both checkpoints |

**The narrowest claim.** In the width-32 retrieval TreeTN trained with Adam on cross-entropy, a block's discovery gradient product predicts how a copy pulse on that block changes held-out selective copying at the moment of the pulse, and the all-block version of that prediction transfers to new seeds. But a one-shot copy pulse of 0.25 nats on the nominated block does not move the onset of selective copying by 10 updates or more, at either the copy plateau or the rise: its effect on D is gone, or reversed, by the time D reaches half its Bayes value. Under plain SGD the same pulse at the rise checkpoint also leaves the onset unchanged, and its jump fades at least as fast, so for this model Adam's normalization isn't needed to explain the null there. "Adam cancels" stays an untested hypothesis only at the plateau, where SGD's noisy crossing times leave the test inconclusive. Making the pulse four times larger, or spreading it over 200 updates, delays the onset at the plateau instead of advancing it. The first round's Adam/cross-entropy null stands as published.

## 6. Handoff

**Commits** (branch `induction-followup`, each pushed when made):

| commit | what it fixed before the data it governs |
|---|---|
| `eb9c4e2` | stage 0 fixes, tests, corrected records; PLAN.md sections 1-2 (new-seed protocol, frozen all-block rule, stage 2a's δ_min, decision rule and power check) |
| `84f6d38` | worker definition, analysis code, amendment 1 (pilot streams 3-5, all-block criterion and baselines), section 3a (SGD LR rule) |
| `81bbc04` | seeds 3-7 gates and nominations, before their step 3 or branches |
| `f9d616f` | amendment 2 (refined crossing logging), before any pilot or rerun |
| `44cd8c8` | the power check, before any rerun shift was inspected |
| `6ad0a56`, `98e714d` | stage 2a results (seeds 0-2; then all, with seeds 3-7's step 3) |
| `de8c651` | SGD LR pilot (rule picked 0.1) |
| `04fe505` | stage 3 preregistration (PLAN.md section 3), code and definition, before any stage-3 run |
| `07d15d6` | stage 3 runs (364) and position-1 nominations, published by `orch finish` |
| `{ANALYSIS}` | stage 3 analysis, figures 9-10, this README; two reporting fixes in `analyze.mech` found on the SGD runs alone, before any Adam run was analysed |

The run files of the first worker record the commit it was launched at (`84f6d38`). The code that ran was that commit plus the files sent with `orch push`: `f9d616f`'s logging and `a8c8056`'s one-line fix to `run.pulse`, which creates its output folder.

**Reproduce** (from the repository root; `FOLLOWUP_RESULTS` selects where runs are written):

```bash
python -m studies.induction_dynamics.followup.tests                    # regression tests (9)
python -m studies.induction_dynamics.checks                            # toy checks (69) -> followup/results/toy/
python -m studies.induction_dynamics.experiments                       # whole toy study -> followup/results/toy/
python -m studies.induction_dynamics.followup.audit                    # stage 0 table -> followup/results/stage0/
python -m studies.induction_dynamics.seq.train --seed 3 --threads 6    # a new seed (likewise 4-7), then:
python -m studies.induction_dynamics.followup.seqrun nominate --seed 3
python -m studies.induction_dynamics.followup.seqrun pulse --seed 3
python -m studies.induction_dynamics.followup.seqrun run pilot_2a --seeds 0 1 2 --procs 16 --threads 2
python -m studies.induction_dynamics.followup.seqrun run rerun_2a --seeds 0 1 2 3 4 5 6 7 --procs 16 --threads 2
python -m studies.induction_dynamics.followup.seqrun run sgd_pilot --seeds 0 1 2 --procs 15 --threads 2
python -m studies.induction_dynamics.followup.seqrun nominate_pos1 --seed 0 --threads 1   # likewise 1-7
python -m studies.induction_dynamics.followup.seqrun run mech_sgd --seeds 0 1 2 3 4 5 6 7 --procs 12 --threads 2
python -m studies.induction_dynamics.followup.seqrun run mech_adam --seeds 0 1 2 3 4 5 6 7 --procs 16 --threads 2
python -m studies.induction_dynamics.followup.analyze power|seeds|rerun|sgd_lr|mech
python -m studies.induction_dynamics.followup.plot fig7 fig8 fig9 fig10
```

The branch runs need the git-ignored checkpoints under `runs/induction_dynamics/seq/retrieval_tree32_s<seed>/` (on the coordinator, and in the workers' published tars on the global volume).

**Spend.** Worker 1 (`worker/EXPERIMENT.md`, 32-vCPU CPU pod at $0.96/h): about 2.47 h, about $2.37. Worker 2 (`worker-mech/EXPERIMENT.md`, same flavour): about 2.07 h (00:35-02:39 UTC), $1.98 estimated by `orch spend` ($1.07 billed when it was deleted). Session total about $4.36 of the $8 allotment; the coordinator ran no training.

**What was checked and what wasn't.** Implementation: the regression tests, the toy checks, `seq/checks.py` (bitwise on the coordinator, and also on the worker), a bitwise reproduction of the first round's seed-0 branch logs by the new branch code on the coordinator, refined logging identical to per-update logging on an Adam run (under SGD's noisy D it finds the first crossing within the 50 updates before the first logged one; see section 4), and smoke tests of every new arm before stage 3. Not done: no run under gradient flow or with a different loss; one model width and one task; the new seeds' step-3 responses cover three checkpoints each; stage 2a and stage 3 measure timing against the threshold D* = D_Bayes/2 only; and at SGD's LR 0.1 the per-update noise in D makes plateau crossing times too uncertain to resolve SGD's δ_min, a gap a smoothed-crossing endpoint or a smaller LR would close.
