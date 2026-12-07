# copy_transfer status (session `ttn-copy`: brief parts 2-4)

FINAL: done

Parts 2, 3 and 4 done and pushed. No worker of this session is running (both deleted).

## Part 2 (copy-specific transfer test)
- Development (seeds 0-9, definition `5ab7b48` before any arm): removing the copy term from final V/O for 20 time
  units at t0 = 3-4 delays onset by 270-1041 (median 429, 10/10); sham median |delay| 6.9.
- Fresh seeds 200-219 (rule `2538437` before any fresh seed trained; per-seed forecasts `d133c3b` before any arm;
  results `d4f4ffe`, scored `07774e2`): the effect replicates 20/20 (delay 276-947, median 527; sham <= 33; none
  censored or missing). Preregistered per-seed forecast **not supported**: 13/20 within 40% (14 needed); median error
  227, beats zero (527) and overlap (548) but not the constant baseline (96). R 11/20 and gain deficit 16/20 within
  tolerance, both fewer than the constant. Absolute onset: no better than the population median (138 vs 143).
- Post hoc: R = (1 - delta)^-0.665 from the deficit measured at t0 + 20 puts 20/20 fresh ratios within 0.15.

## Part 3 (exploratory, `129a075`)
- Key swap at the later value position moves D by <= 2.7% of D up to onset; a third key there removes 36-45%.

## Part 4
- Figure `studies/induction_post/figures/fig_post.{pdf,png}`, draft `studies/induction_post/ZULIP_DRAFT.md`, handoff
  `studies/induction_post/README.md`, write-up `README.md` here.
- Sequence-TTN lines in the draft are provisional (`98e714d`; `ttn-seq` stage 3 still running).
- `EXPERIMENTS.md` left uncommitted: `ttn-seq`'s status is not FINAL.

## Spend
This session: $0.62 (development $0.19, fresh $0.43, orch estimates) of the $8 allotment.
