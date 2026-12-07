# Status: function-identical clone experiment

Stage 0 done (coordinator, no cost); stage 1 (development at width 32) being prepared.

Spend: $0 of the $12 allotment. No worker running.

## Stage 0 (results/stage0.json, `python -m studies.induction_clones.checks --ckpts 0:800 2:900 5:800`)

- Clones gamma = 1/2 and 2 give bit-identical logits to the original in float32 and float64 on prediction-bank draws, the discovery bank, the held-out position-1 layout and 4,096 uniformly random token strings: multiplying by a power of two is exact in binary floating point. The rotation control agrees to 4.4e-7 relative in float32 and 1.2e-15 in float64 (rounding of the 32-term sums).
- Slope identity dX_gamma/dt(0) = gamma^-2 S_A + gamma^2 S_B + S_rest for X = C, D: central differences along an actual gradient step on each clone agree to 1e-10 to 5e-9 relative at step 1e-4 (error falls as step^2, so the residual is the difference scheme, not the identity). This is the chain rule: a check, not a finding.
- 10 identical SGD steps (LR 0.1) on the actual clones equal SGD on the original with the steps multiplied by M_gamma bit for bit, in float32 and float64 (again exact because gamma is a power of two). The rotation control tracks ordinary SGD to 1e-15 in parameters (float64) and 3.6e-7 (float32), 3.8e-6 in logits (float32).
- Initial rates on these checkpoints: dD/dt(0) for gamma = 1/2, 1, 2 is 0.106, 0.111, 0.154 (seed 0, update 800), 0.014, 0.019, 0.039 (seed 2, 900), 0.060, 0.066, 0.078 (seed 5, 800). The root's term S_B is positive in all three, so gamma = 2 starts fastest.

## Next

Development worker at width 32 (seeds 0-7): learning-rate grid and ordinary-run spread, and the reduced-model forecasts with their convergence checks.
