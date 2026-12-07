# copy_transfer status (session `ttn-copy`: brief parts 2-4)

In progress: stage 2a, development arms launching.

## Stage 2a (development, seeds 0-9)
- Trunks retrained from initialization with dense early checkpoints (coordinator). C reaches 0.25 at t = 3-4 and ~0.49
  by t0 + 20; D < 2e-4 throughout. Branch rule fires at t0 = 3-4 in 10/10 seeds.
- Decomposition exact on the balanced bank (<= 8e-16 in the gradient); update verification passes (`checks.json`).
- Nominated group: final V/O (`DEV_NOTES.md`): per unit of copying it raises the matching head's gain most
  (4.5 [3.8, 5.3] on seeds 0-5); its immediate response J1 has no consistent sign.
- Next: worker `copy-dev` (30 arms), then the forecast (stage 2b).

## Spend
This session: $0 so far. Allotment $8.
