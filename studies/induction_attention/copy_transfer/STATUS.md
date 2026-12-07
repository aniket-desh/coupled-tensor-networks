# copy_transfer status (session `ttn-copy`: brief parts 2-4)

In progress: stage 2b. Rule preregistered and pushed (`2538437`, reviewed); fresh trunks 200-219 trained to their branch points (20/20 triggered); per-seed forecasts committed (this commit; delays 230-1339, T_ord 809-1872); worker `copy-fresh` (60 arms) launching. Part 3 done.

## Stage 2a (development, seeds 0-9)
- Trunks retrained from initialization with dense early checkpoints (coordinator). C reaches 0.25 at t = 3-4 and ~0.49
  by t0 + 20; D < 2e-4 throughout. Branch rule fires at t0 = 3-4 in 10/10 seeds.
- Decomposition exact on the balanced bank (<= 8e-16 in the gradient); update verification passes (`checks.json`).
- Nominated group: final V/O (`DEV_NOTES.md`): per unit of copying it raises the matching head's gain most
  (4.5 [3.8, 5.3] on seeds 0-5); its immediate response J1 has no consistent sign.
- Development arms (worker `copy-dev`, done, deleted): sub delay median 429 (270-1041), 10/10 positive; sham median
  |delay| 6.9 (max 43). Gain deficit 0.30-0.53 at window end, persistent. Lasting shift: yes.

## Part 3 (exploratory, done, `129a075`)
- Key swap at the later value position moves D by <= 3% of D (median 1.5% at onset); a third key there removes 36-45%.

## Spend
This session: about $0.4 (copy-dev worker). Allotment $8. Projected total about $1.5.
