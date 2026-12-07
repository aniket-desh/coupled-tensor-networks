# Status: function-identical clone experiment

Stage 3 (held-out width 64) running on worker 9uno5a8feo1djk (A40, $0.59/h, cap 5 h / $5.5, launched 18:46 UTC, cap at 23:46): all 8 width-64 trunks triggered at update 700 (D = 0.33-0.47 D*); fork checks done. Forecasts: five of the first pass hit CUDA out-of-memory in the linearized Jacobian with four processes on the GPU; fixed by chunking (identical numbers, amendment 1 at 8bac691) and rerun with three processes. All 8 width-64 forecasts committed and pushed at 9f1d157 before any width-64 arm: every flow and linearized flow levels off at 0.42-0.59 D*, so the reduced model predicts no crossing on any width-64 seed. Width-64 arms (32 runs) launched 21:42 UTC with --forecast_commit 9f1d157. README.md drafted with width-64 placeholders.

Stage 2 (held-out width 32) done and pushed. PREREG at ad67798; forecasts committed at 4076d9b before any arm; arms and scores at ea60c86.
- Claim 1 (initial slope, exact check): holds at all 8 forks (worst error 2.6e-10 of the terms' magnitudes).
- Observed: gamma = 1/2 first and gamma = 2 last on 8/8 seeds, T_1/2 - T_2 = -102 to -406 updates (median -252); no censoring, no unstable arm; rotation within 0.0002 update of ordinary.
- Claim 2 (finite-time forecast): fails. The nine-coordinate model levels off at 0.29-0.37 D* and predicts no crossing on any seed; the linearized model likewise. Slope extrapolation: 5/8 predicted, wrong sign on all 5; initial-rate sign wrong on 8/8; shared onset (0) median error 252. The curve-ordering readout: 1/8 (flow), 4/8 (linearized), against 8/8 for a constant sign.
- Exploratory: at matched held-out cross-entropy the three clones have the same D; the cross-entropy at each clone's crossing differs by 0.003-0.018 nats, so the clones move at different speeds along one D-versus-loss curve.

Spend: about $3.6 before this worker plus about $0.3 so far on it; projected total about $6 of the $12 allotment.

## Development (exploratory, DEV.md)

- The clones separate robustly, in the opposite order to their initial slopes: at SGD LR 0.05, gamma = 1/2 (fourfold step on the subtree core A) crosses D* first and gamma = 2 (fourfold step on the root) last on all 8 seeds and 4 streams, T_1/2 - T_2 = -80 to -626 updates (9-36% of the ordinary time), stream-to-stream SD 26 updates. The rotation control tracks the ordinary arm to 1e-6 in D.
- The nine-coordinate reduced model never reaches D*: every flow levels off at 0.29-0.43 D* by t of about 20-50 (ordinary SGD crosses near t = 50), identically for the three clones; solver tolerance changes nothing and larger banks lower the level slightly.
- The initial-rate identity is exact (stage 0), but the rate on a finite bank is dominated by noise in the shared S_rest term; even on a 262K-draw bank gamma = 2 has the largest initial rate on 7 of 8 seeds, so slope extrapolation gets the sign of the delay wrong on 7 of 8.
- Locked for held-out: eta = 0.05 (LR 0.2 unstable for gamma = 2, 0.1 stable, the pre-stated rule takes half), horizon 5,000 updates, onset = first crossing of a centered 21-log moving average, delta_min = 50 updates, prediction bank 8,192, rate bank 262,144, LSODA rtol 1e-5.

## Stage 0 (results/stage0.json)

Clones gamma = 1/2, 2 are bit-identical in logits and under SGD (powers of two scale exactly); the rotation agrees to float32 rounding (4e-7) and 1e-15 in float64; the slope identity agrees with central differences to 1e-10 to 5e-9.

Blocked: nothing.
