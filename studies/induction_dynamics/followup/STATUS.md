# induction_dynamics follow-up status (session `seq`: brief sections 1-2 and new seeds 3-7)

Stage 0 done; preparing the CPU worker for the new seeds and stage 2a.

## Questions asked before launch

The user, 2026-12-06, in reply to a costed plan, verbatim: "1. budget: $30 / 2. yep add them / 3. go ahead and parallelize / 4. yeah push after each stage". (1) a $30 spending cap for the whole round, of which this session's allotment is $8; (2) five new tree seeds, 3-7; (3) two sessions in parallel; (4) push the branch after each stage.

## Stage 0: audit fixes (done, no training)

Full table in [`STAGE0.md`](STAGE0.md). Every value the brief expected reproduces:
- corrected t90 per seed 2,150 / 2,100 / 2,250 (seed 1 was 2,050); the gate passes for all three;
- 57 asserted comparisons in the published "59 checks"; 69 after the key-blind copier checks, all pass;
- accuracy at η = 0.005: ≤ 0.02766 and ≤ 0.220% across E2/E3/E5 (E2 alone ≤ 0.02336), first-sampled crossings;
- nominee counts: historical nominee = global held-out winner 4/9, root among the 11 7/9, all-block rule among 31 9/9 (exploratory, frozen for seeds 3-7);
- the end-to-end toy rerun matches every published record exactly; 9/9 regression tests pass.

## Spend

$0 so far (allotment $8).

## Next

Commit the preregistration (`PLAN.md` sections 1-2), launch one 32-vCPU CPU worker: seeds 3-7 regeneration and nominations, then the pilot streams, then the 2a reruns.
