# Status: function-identical clone experiment

Stage 2 (held-out width 32) running on worker 9uno5a8feo1djk (A40, $0.59/h, cap 5 h / $5.5, launched 18:46 UTC). PREREG.md final at ad67798 (reviewed; all P1s fixed and re-checked) before any held-out trunk. CUDA check passed (development seed 0's ordinary crossing 1,002.89 on CUDA against 1,002.89 on CPU; rotation within 0.0001 update). All 8 width-32 trunks triggered at update 800 (D = 0.26-0.34 D*). Forecasts running; next: commit and push them, then the arms.

Spend: about $3.6 before this worker; projected total about $6.5 of the $12 allotment.

## Headline from development (exploratory, DEV.md)

- The clones separate robustly, in the opposite order to their initial slopes: at SGD LR 0.05, gamma = 1/2 (fourfold step on the subtree core A) crosses D* first and gamma = 2 (fourfold step on the root) last on all 8 seeds and 4 streams, T_1/2 - T_2 = -80 to -626 updates (9-36% of the ordinary time), stream-to-stream SD 26 updates. The rotation control tracks the ordinary arm to 1e-6 in D.
- The nine-coordinate reduced model never reaches D*: every flow levels off at 0.29-0.43 D* by t of about 20-50 (ordinary SGD crosses near t = 50), identically for the three clones; solver tolerance changes nothing and larger banks lower the level slightly.
- The initial-rate identity is exact (stage 0), but the rate on a finite bank is dominated by noise in the shared S_rest term; even on a 262K-draw bank gamma = 2 has the largest initial rate on 7 of 8 seeds, so slope extrapolation gets the sign of the delay wrong on 7 of 8.
- Locked for held-out: eta = 0.05 (LR 0.2 unstable for gamma = 2, 0.1 stable, the pre-stated rule takes half), horizon 5,000 updates, onset = first crossing of a centered 21-log moving average, delta_min = 50 updates, prediction bank 8,192, rate bank 262,144, LSODA rtol 1e-5.

## Stage 0 (results/stage0.json)

Clones gamma = 1/2, 2 are bit-identical in logits and under SGD (powers of two scale exactly); the rotation agrees to float32 rounding (4e-7) and 1e-15 in float64; the slope identity agrees with central differences to 1e-10 to 5e-9.

Blocked: nothing.
