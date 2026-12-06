# Follow-up plan: new tree seeds, the per-update rerun and the mechanistic test

This file preregisters the sequence part of the follow-up (sections 1 and 2 of [`BRIEF.md`](BRIEF.md)). Each section is committed before the data it governs exists, and later sections are appended, never edited; changes go under "Amendments" with a time and a reason. The first round's preregistration is [`../seq/PLAN.md`](../seq/PLAN.md); everything not changed here is as there (model, Adam configuration, probe banks, D* = 1.2576, nomination and control rules, the step-4 pulse norm ε = 0.25/‖∇_nominee C_disc‖, horizon 4,000). Stage 0's corrections are in [`STAGE0.md`](STAGE0.md).

Outputs of sequence runs go to `followup/worker/results/` (the worker experiment's folder). Code: `seq/run.py` (`branch_rule`, `arm_recipes`, `branch_run`), `seq/protocol.py` (validated protocol directories), `followup/seqrun.py` (protocol definitions and the parallel driver), `followup/analyze.py` (summaries, written before the data it summarizes are inspected).

## 1. Five new tree seeds (committed before any seed-3..7 checkpoint exists)

**Configuration.** Seeds 3, 4, 5, 6 and 7 of `retrieval_tree32`, exactly as seeds 0-2 (`seq/train.py`: untied 16-leaf TreeTN, r = 32, Adam at peak LR 3e-4 on the 60,000-update cosine schedule stopped at 6,000, batch 256, float32, CPU minibatch generator seeded `ONLINE_SEED + 1000 s`, init seed s, data `pseed = s`). The original pilot chose the LR for seeds 0-2 only, so `original_lr` has no entry for seeds 3-7; they use 3e-4, the value all three original seeds used. They run on a CPU worker with a few threads each, so they are regenerated in the same sense as seeds 1 and 2 (worker CPU), not bit-reproducible on the coordinator.

**Reproduction gate.** There are no original curves for these seeds, so the gate is the original three-seed envelope with each seed's own Bayes accuracy: t90 (the first logged step with diagnostic accuracy ≥ 0.9 × that seed's Bayes accuracy, computed on its own diagnostic set) inside [0.85 × 2,091, 1.15 × 2,250] = [1,777, 2,588], and the diagnostic loss at updates 500, 1,000, ..., 6,000 inside the min-max envelope of the original seeds 0-2 widened by 0.05 nats. The loss envelope comes from other seeds' diagnostic sets, so it is a check on the regime, not a seed-matched replication. A seed that fails the gate is reported as failed and kept out of later stages; it is not rerun or replaced.

**Branch checkpoints (online rule).** For seeds 3-7 the plateau checkpoint is the first checkpoint ≥ 300 with held-out C ≥ 1.0 and D ≥ 0.02, decided from that checkpoint's own values; if D there is already ≥ 0.04 D* the plateau is "unavailable" for that seed. Early and mid rise are the first checkpoints with D ≥ 0.25 D* and ≥ 0.5 D* (already online). On seeds 0-2 the online plateau rule would give 400, 400 and 500 (the historical rule gave 400, 500, 500); seeds 0-2 keep the historical rule and their published nominations. A stage that is not reached by update 4,000 is recorded with that outcome and the seed stays in every denominator.

**Nomination rules, all saved in `worker/results/nominations/nomination_s<seed>.json` and committed before that seed's step-3 pulses or branches run:**
- the registered rule: largest P_b = ⟨∇_b C_disc, ∇_b D_disc⟩ among the 11 candidates, control = smallest |P_b| in its size class (`pulse.nominate`);
- the secondary rule: largest P_perp among the candidates;
- **the frozen all-block rule** (`pulse.nominate_all`): rank all 31 blocks by s_b = P_b/‖∇_b C_disc‖ on the discovery bank and nominate the largest, if positive. It gave 9/9 on seeds 0-2, but it was chosen after looking at those data (stage 0), so only seeds 3-7 test it.

**Step 3 on seeds 3-7** (`seqrun pulse`, as `seq/run.py pulse`): held-out common-step and equal-norm responses for all 31 blocks at α ∈ {1e-3, 1e-2, 1e-1}, with the stability check of `summarize.step3` (an unstable measurement is invalid and excluded, and counted). Predictions tested, each at every valid (seed, checkpoint) and summarized per model seed:
- the all-block nominee has the largest held-out equal-norm response over all 31 blocks;
- the registered nominee has the largest held-out equal-norm response among the 11 candidates (the first round's 9/9);
- sign agreement between held-out J_b and discovery P_b over 31 blocks.

These are reported as "k of n checkpoints" and as the number of model seeds at which the prediction holds at every valid checkpoint.

## 2. Stage 2a: the sequence null at per-update resolution (committed before any rerun exists)

**What is rerun.** The 81 continuations of the first round (seeds 0-2 × 3 branch checkpoints × ordinary, nominated and control arms × streams 0-2), from the saved ordinary checkpoints with the saved Adam state and schedule position, the same nominee, control, ε and pulse, to update 4,000 (protocol `rerun_2a`). The fourth "secondary" arm runs only where the P_perp nominee differs from both nominee and control, which never happened on seeds 0-2. Seeds 3-7 run the same protocol at their own branch checkpoints and nominations, as additional model seeds, reported separately. All reruns are on a worker CPU, so none is bit-identical to the first round: they are labelled regenerated, and for seeds 0-2 the report gives the largest difference between each rerun and the saved 50-update log, and the difference in the 50-grid and interpolated crossings.

**Logging.** Held-out C and D every 50 updates (the original grid, kept as the replication analysis), and at every update in [step0, step0 + 50] (the jump and its first 50 updates) and in [t50 − 200, t50 + 200], where t50 is the first 50-grid crossing of D* in that seed's ordinary regen log (1,200, 1,150 and 1,250 for seeds 0-2). Diagnostics every 200 updates.

**Endpoints, per paired (seed, checkpoint, arm, stream), relative to ordinary training on the same stream:**
- exact paired shift Δt = t*_ordinary − t*_arm (positive = the pulsed arm crosses earlier), with t* the first logged update with D ≥ D* at per-update resolution, and the linearly interpolated crossing between the straddling updates as secondary; censored if either run doesn't cross by 4,000, or if a crossing falls outside the dense window (then it is reported on the 50-grid and flagged);
- immediate jump ΔD(0) = D_arm(step0) − D_ordinary(step0), right after the pulse;
- later growth relative to the jump, ΔD(τ)/ΔD(0), at every τ = 1..50 and at τ = 200, 500, 1,000;
- the original 50-update analysis (first grid step and interpolated grid crossing) computed from the same runs, beside the per-update one.

**Seed-level uncertainty.** The unit of replication is the model seed. For each seed and arm, the mean paired shift over its 3 checkpoints × 3 streams; across seeds, the mean, the range and a two-sided 90% t-interval (n = 3 for seeds 0-2, n = 5 for seeds 3-7, each reported separately). Pair-level values are shown in full.

**Smallest meaningful timing change: δ_min = 10 updates.** The nominated pulse raises discovery C by 0.25 nats, about 40 updates of copy learning at the plateau's fastest rate (`seq/PLAN.md` section 3). A pulse whose effect on the onset of selective copying is under a quarter of that, and under 1% of the roughly 1,150-1,250 updates to D*, is not a meaningful acceleration. The first round's interpolated shifts lie within −6.6 to +3.6 updates.

**Decision rule for the nominated arm, per seed group (seeds 0-2; seeds 3-7):**
- *meaningful acceleration* if the across-seed mean shift is ≥ δ_min and the 90% t-interval's lower end is > 0;
- *no meaningful timing change* if every seed's mean shift lies in (−δ_min, δ_min) and the 90% t-interval lies inside (−δ_min, δ_min);
- *meaningful delay* symmetrically; otherwise *inconclusive*.
The same rule is applied to the control arm and reported beside it.

**Power check on separate pilot streams (protocol `pilot_2a`, run and committed before the rerun's shifts are inspected).** Seeds 0-2 at their three branch checkpoints, streams 11, 12 and 13 (never used by any analysis run), arms ordinary and sham (streams 3-5 after amendment 1). The sham pulse has the nominee's norm ε and lies in the nominee's block, along a seeded random direction orthogonal to ∇_b C_disc and ∇_b D_disc, so to first order it changes neither C nor D; its paired shifts measure how much an equal-size perturbation of the same block moves the crossing with no copy or selection content. From them:
- the pair-level and seed-level spread of null shifts;
- by resampling the sham shifts within seeds (10,000 draws, 3 seeds × 9 pairs), the probability that the decision rule declares "no meaningful timing change" when the true shift is 0, and "meaningful acceleration" when δ_min is added to every pair;
- the resolution gain: on the pilot ordinary runs, the difference between the interpolated 50-grid crossing and the per-update crossing.
If the simulated power to detect δ_min is below 0.8, the write-up says the rerun is underpowered at δ_min and gives the smallest shift it can detect with power 0.8; δ_min itself does not change.

## 3a. Stage 3's SGD learning rate, chosen on a separate pilot (committed before the pilot runs)

Stage 3 compares Adam continuation with plain SGD, so SGD needs a learning rate that produces ordinary learning, chosen without reference to any pulse. Protocol `sgd_pilot`: ordinary arm only, plain SGD (`torch.optim.SGD`, no momentum, constant LR, fresh optimizer) from each of seeds 0-2's historical plateau checkpoint (400, 500, 500), pilot stream 6 (amendment 1; used by no analysis run), to step0 + 4,000, at LR ∈ {0.003, 0.01, 0.03, 0.1, 0.3}. The rule (`analyze.sgd_lr`):
- an LR is *stable* for a seed if every logged diagnostic loss after the branch is finite and at most 0.05 nats above the diagnostic loss at the branch;
- it *learns* for a seed if held-out D crosses D* by step0 + 4,000;
- the stage-3 SGD LR is the largest LR that is stable and learns in all three seeds; if none learns in all three, the largest LR stable in all three, and stage-3 SGD crossings may then be censored (reported as such); if none is stable, SGD is dropped from stage 3 and the write-up says so.
Stage 3's SGD runs use the same horizon, step0 + 4,000. Stage 3's full preregistration is appended as section 3 before any stage-3 run.

## 3. Stage 3: the mechanistic follow-up (committed before any stage-3 run exists)

**Question.** The first round's Adam continuations showed no lasting effect of the nominated copy pulse. Which of four explanations, varied one at a time from that baseline, changes the outcome: the optimizer (plain SGD instead of Adam), the source position and fillers the effect is read on, added copy supervision, or the pulse dose? A credible null on all four completes the stage.

**Checkpoints, one plateau and one rising per seed, fixed before any stage-3 run.** Seeds 0-2: the historical plateau (400, 500, 500) and the first checkpoint with D ≥ 0.25 D* (800, 800, 900). Seeds 3-7: the online plateau (400, 400, 500, 500, 500) and the first checkpoint with D ≥ 0.25 D* (800 for all five). These are the published and committed nominations' checkpoints; no new nomination is made.

**Arms** (`run.arm_recipes`; every pulse has the norm ε = 0.25/‖∇_nominee C_disc‖ of the registered nominee unless stated):
- *ordinary*: no pulse;
- *sham*: ε along a seeded random direction in the nominee's block, projected exactly off span{∇_b C_disc, ∇_b D_disc} with a QR basis (no first-order change in C or D: about 1e-16 on a check), and for the blank leaf A_15 restricted to its one active row (the blank token's), so that its whole norm reaches the network. This differs from the stage-2a pilot's sham, which projected the two gradients off one after the other and was not row-restricted;
- *nominated*: ε along ∇_b C_disc of the registered nominee (largest P_b among the 11 candidates), as in the first round;
- *control*: ε along ∇_b C_disc of the registered equal-norm control;
- *gain* (only where the nominee is the blank leaf A_15): ε along A_15's active row (the blank token's embedding) scaled along itself, a pure gain change of the query side's level-1 input. At seed 2's update 900 its first-order ΔC is 0.227 against the nominee's 0.25, so it is nearly parallel to the nominated pulse and can separate "gain" from "the specific direction" only weakly;
- *all_blocks* (only where the frozen all-block nominee differs from the nominee and control): ε along its ∇_b C_disc;
- *dose4* (new condition, Adam only): 4ε along the nominee's ∇_b C_disc;
- *sustained* (new condition, added copy supervision, Adam only): 4ε in total, added as ε/50 per update over the first 200 updates after the branch along the current unit ∇_b C_disc of the nominee's block, re-evaluated every 10 updates.

**Optimizers.** *Adam*: the saved Adam state and LR schedule carried over, to update 3,000 (protocol `mech_adam`). *SGD*: plain SGD, no momentum, constant LR = **0.1** chosen by section 3a's rule on the pilot (`results/stage3_sgd_lr.json`: 0.1 is the largest LR stable and learning in all three seeds; ordinary SGD from the plateau reached D* after 2,850, 2,050 and 2,150 updates; 0.3 was unstable for seed 0), a fresh optimizer from the same weights, to step0 + 4,000 (protocol `mech_sgd`). Both use continuation streams 1 and 2, so the minibatches and the objective (cross-entropy on the same online data) are identical across optimizers, and each optimizer has its own ordinary arm. Pulsed arms are compared only with the ordinary arm of the same optimizer, checkpoint and stream.

**One factor at a time.** SGD runs carry ordinary, sham, nominated, control, gain and all_blocks, read on the held-out bank. Source position, dose and supervision vary under Adam only. The SGD runs, which test the first round's hypothesis, run first.

**Banks.** The held-out bank at m* = 3 (primary; D* = 1.2576); under Adam also the fresh-filler bank (same cells, new fillers, seed 60,003) and the held-out position bank (designated source m* = 1 on leaves 2-3, 11 leaves before the query, seed 60,012), each with its own D* = D_Bayes/2 = 1.2576 (the Bayes margin doesn't depend on position). The pulses are selected on the m* = 3 discovery bank only. A separate position-1 selection bank (seed 60,011) is used descriptively, to report which block the registered and all-block rules would nominate for position 1 at the same checkpoints (`seqrun nominate_pos1`).

**Logging.** Held-out C, D every 50 updates and every 10 in [step0, step0 + 50], with the first crossing refined to every update from buffered states (`refine`, 50 states); the extra banks every 100 updates; diagnostics every 200.

**Endpoints and decisions** (`analyze.mech`). For each optimizer, checkpoint type (plateau, rise), arm and bank: paired crossing shifts (interpolated; censored pairs left out and counted), the jump ΔD(0), growth ΔD(τ)/ΔD(0) at τ = 50, 200, 500, 1,000, per-seed means and section 2's decision rule. δ_min is 10 updates under Adam; under SGD it is 10 × (median ordinary SGD time from branch to D*)/(median ordinary Adam time) at the same checkpoint type, computed from ordinary runs only. **The primary cell for each checkpoint type pools all 8 model seeds** (n = 8 seed means); seeds 0-2 and 3-7 are reported separately as secondary cells. Each pair also gets the shift a pure translation along the ordinary curve would give, ΔD(0) divided by the ordinary arm's dD/dt over the first 10 updates; a shift that doesn't exceed it is a preserved head start, not evidence of faster growth, and ΔD(τ)/ΔD(0) > 1 is read together with it.

**Verdict on each explanation** (primary cell, held-out bank; arm = nominated for the optimizer, dose4 for dose, sustained for supervision):
- *supported* if the arm's decision is "meaningful acceleration" and the sham's and the control's are both "no meaningful timing change", or if the decision rule applied to the per-seed mean of (arm shift − sham shift) on the same pairs gives "meaningful acceleration";
- *against* if the arm's decision is "no meaningful timing change";
- *inconclusive* otherwise.
For the optimizer the verdict is read on the SGD cell, with the Adam cell beside it (the hypothesis needs both: null under Adam, supported under SGD).

**What each explanation predicts.**
- *Optimizer.* If Adam's per-coordinate normalization removes the speed-up a larger shared gain would give (the first round's hypothesis), the nominated pulse should show "no meaningful timing change" under Adam and "meaningful acceleration" under SGD, with ΔD(τ)/ΔD(0) growing above 1 under SGD. Acceleration under SGD with sham and control near zero supports it; a null under SGD as well counts against it for this model.
- *Source position and fillers (a robustness check).* On ordinary checkpoints the fresh-filler and position-1 banks track the held-out bank's D closely (within about 0.1 nats at the crossing, all with the same D*), so this part mainly asks whether the held-out result depends on the particular bank. It counts as *supported* (a timing effect hidden by the choice of bank) only if the nominated arm is "meaningful acceleration" on the fresh-filler or position-1 bank while the held-out bank shows "no meaningful timing change", and *against* otherwise.
- *Added supervision.* If a single pulse is too brief, sustained copy updates of the same total norm as dose4 should produce acceleration where the single pulse doesn't.
- *Dose.* If ε is simply too small, dose4 should produce acceleration with a jump about 4 times the nominated arm's.

**Reporting.** Counts and decisions at the model-seed level, separately for seeds 0-2 and 3-7, with every pair shown. The first round's Adam/cross-entropy null stays in the record whatever these conditions show. dose4 and sustained are labelled as new conditions.

## Compute and spend

One CPU worker at a time from an approved definition (`orch experiment new ... --cpu 32`), runs as parallel processes with a few threads each, sized from a timing step. The allotment for this session is $8 of the round's $30. Phases on one worker, with publishing and commits on the coordinator between them: regenerate seeds 3-7 and nominate (commit nominations) → pilot streams (commit the power check) → step 3 for seeds 3-7, the 2a reruns and seeds 3-7's 2a runs → the SGD learning-rate pilot (section 3a). Stage 3's preregistration is appended as section 3 before any stage-3 run.

## Amendments

**1. 2026-12-06, before launch and before any seed-3..7, pilot or rerun data exist** (from an independent review of the worker definition):
- *Pilot streams.* Stream j is seeded `ONLINE_SEED + 1000 s + 100 j`, and retrieval minibatches don't depend on pseed, so streams 11-13 of seed s would replay streams 1-3 of seed s + 1. The power-check pilot uses streams **3, 4, 5** and the SGD learning-rate pilot stream **6**, which no other seed or analysis run uses (offsets below 1,000 are unique per seed).
- *All-block rule: criterion and baselines.* Chance is 1/31 per checkpoint, and always naming the root already matched the global held-out winner in 4/9 seed-0..2 cases. On the valid step-3 cases of seeds 3-7 (up to 15), the all-block rule is **supported** if it names the held-out equal-norm winner over all 31 blocks in at least 80% of cases *and* in more cases than each of two baselines scored on the same data: always the root C, and the largest raw P_b over all 31 blocks. Otherwise it is **not supported**. Counts are also given per model seed.
- *Censored and flagged pairs in the 2a summaries* (`analyze.seed_level`): a censored pair is left out of its seed's mean and counted; a pair whose crossing falls outside a dense window stays in, with the crossing interpolated between the straddling logged updates, and is counted as flagged; a seed whose pairs are all censored has no mean, is counted, and the decision uses the remaining seeds.
- *Gate wording.* The loss envelope is checked at the 8 steps the code and `seq/PLAN.md` use: 500, 1,000, 1,500, 2,000, 2,500, 3,000, 4,000 and 6,000.

**2. 2026-12-06, 22:35 UTC, after phase A (seeds 3-7 regenerated and nominated) and before any pilot or rerun run exists.** The worker's timing step showed that held-out evaluations, not updates, dominate a run's cost on its CPUs (a 300-update branch with 101 evaluations took 157 s per process at 16 processes x 2 threads, against 60 s at one thread on the coordinator), so logging every update in [t50 − 200, t50 + 200] would overrun the worker's cap. The logging changes, the endpoints don't:
- held-out C, D every update in [step0, step0 + 50] (unchanged), every 10 updates in [t50 − 200, t50 + 200] (was every update), every 50 elsewhere (unchanged);
- the Logger keeps the model states since the last logged step, and the first time a logged D reaches D* it evaluates the buffered states in between and inserts them (`train.Logger`, `refine`). The first crossing is therefore still located at per-update resolution, with values identical to per-update logging (checked on the coordinator before use: same D at every refined step to 0, same crossing);
- the raw trajectories shown are this mixed-resolution log; the per-update growth ratios ΔD(τ)/ΔD(0) for τ = 1..50 are unchanged.
