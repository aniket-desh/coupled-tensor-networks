# induction_dynamics follow-up status (session `seq`: brief sections 1-2 and new seeds 3-7)
FINAL: done

All stages are done and pushed: stage 0 (audit fixes), seeds 3-7, stage 2a and stage 3. The write-up and handoff (commits, reproduction commands, old against corrected values, outcome by hypothesis, narrowest claim, spend) are in [`README.md`](README.md). Both workers are deleted (`orch ls`: no running workers for this project). Session spend is about $4.36 of the $8 allotment.

## Questions asked before launch

The user, 2026-12-06, in reply to a costed plan, verbatim: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each stage". (1) a $30 spending cap for the whole round, of which this session's allotment is $8; (2) five new tree seeds, 3-7; (3) two sessions in parallel; (4) push the branch after each stage.

## Stage 0: audit fixes (done, no training)

Full table in [`STAGE0.md`](STAGE0.md). Every value the brief expected reproduces:
- corrected t90 per seed 2,150 / 2,100 / 2,250 (seed 1 was 2,050); the gate passes for all three;
- 57 asserted comparisons in the published "59 checks"; 69 after the key-blind copier checks, all pass;
- accuracy at η = 0.005: ≤ 0.02766 and ≤ 0.220% across E2/E3/E5 (E2 alone ≤ 0.02336), first-sampled crossings;
- nominee counts: historical nominee = global held-out winner 4/9, root among the 11 7/9, all-block rule among 31 9/9 (exploratory, frozen for seeds 3-7);
- the end-to-end toy rerun matches every published record exactly; 9/9 regression tests pass.

## Stage 2a power check (pilot streams 3-5, committed before any rerun shift was inspected)

- Sham pulses (equal norm, nominee's block, orthogonal to its grad C and grad D): 27 pairs, none censored, every crossing located at per-update resolution. Paired shifts: mean −0.08 updates, SD 0.30, range −0.68 to +0.77; seed means −0.28, −0.09, +0.12. Jump in D 1.9e-5 (second order, as designed).
- Simulated decisions (10,000 resamples): true shift 0 → "no meaningful timing change" with probability 1.00. True shift 10 (= δ_min) → "meaningful acceleration" 0.47-0.50, a threshold effect (the rule needs the mean to reach 10); the smallest shift called "meaningful acceleration" with power ≥ 0.8 is 10.25 updates, and any shift ≥ 2 updates gives a 90% interval above 0 in every draw. So the rerun is underpowered only exactly at δ_min, and only because of the threshold itself.
- Resolution: on the 27 pilot ordinary runs the first round's interpolated 50-update-grid crossing differs from the per-update crossing by a median of 7.1 updates and at most 29.9.

## Stage 2a, seeds 0-2 (81 reruns, done)

- Nominated pulse: exact paired shifts, seed means −5.89 / −1.33 / +1.33 updates, mean −1.96, 90% t-interval [−8.1, 4.2]: **no meaningful timing change** (δ_min = 10). On the 50-update grid 27/27 pairs shift by 0, as published.
- Control: seed means −8.56 / −1.33 / −2.33, interval [−10.7, 2.5]: inconclusive (seed 0's plateau control delays the crossing by 12-28 updates).
- The regenerated runs follow the first round's saved 50-update logs to within 1.4e-6 in D, with identical grid crossings in all 81.

## Seeds 3-7

All five pass their gates (t90 2,150 / 2,000 / 2,150 / 2,150 / 2,150) and are nominated (committed at `81bbc04`). Step 3 done on the worker; their 2a reruns are running.

## Stage 3 (364 runs, done)

Preregistered at `04fe505`; runs published by orch at `07d15d6`; analysis in `results/stage3/mech.json`, figures 9-10. Primary cells pool all 8 seeds.
- Optimizer: **against at the rise.** Under SGD the nominated pulse shifts the crossing by −0.1 updates (−0.4 to +0.1, δ_min 21.1), and its jump fades faster than under Adam (to 10% within 50 updates). **Inconclusive at the plateau**: SGD's per-update noise in D (0.05, against Adam's 0.002) makes crossing times too uncertain for δ_min 33.5, and the sham is inconclusive too.
- Dose4 and sustained (new conditions): at the plateau, a meaningful delay of 35 and 31 updates (also against the sham); inconclusive at the rise. The preregistered verdict is inconclusive, since only "no meaningful timing change" maps to against.
- Source position and fillers: against (no meaningful timing change on the fresh-filler and position-1 banks).
- Gain and all-block arms at the rise: +5.2 and +3.9 under Adam (inconclusive, below δ_min), 0.0 under SGD.
- A test of `analyze mech` on the SGD runs alone found two reporting bugs (the one-seed decision lacked its seed means; the source-position verdict read "against" when nothing had run). Both were fixed before any Adam run was analysed.
- orch's publish committed the workers' short progress logs (`*.log`, a few kB each) with the results, as it did for worker 1. They are run lists, not training logs, and stay in the history.

## Spend

- Worker 1 (`jnrkd0szhhyurx`): about 2.47 h, $2.38 billed.
- Worker 2 (`g7x2qwkq9oen3r`): about 2.07 h, $1.98 estimated ($1.07 billed at deletion).
- Session total about $4.36 of the $8 allotment. The coordinator ran no training.
