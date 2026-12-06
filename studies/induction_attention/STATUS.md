# induction_attention status

Stage: 1 done (bridge); stage 4a (transformer pilot) in design.

## Stage 1: TTN-to-attention bridge (CPU, $0)

All three small-seed limits reproduce. On the 16 two-source prompts with C(0) = 0.5, D* = 0.05, the ODE forecast
of T(D0/10) - T(D0) at D0 = 1e-8 is 1.45054 (TTN), 2.30259 (head, beta = w_Q w_K) and 3.6e-8 (head, trained beta),
against the brief's 1.45054, 2.30259, 0. Raw-prompt GD matches with a first-order Euler bias (+0.0029 TTN, +0.0029
head_qk at eta = 0.005, halving at the smaller step); Richardson extrapolation from eta = 0.01, 0.005 recovers the
ODE to 4e-5. Gradient checks pass to 7e-12. Forecasts committed in 1f986a5 before GD.

## Spend

$0 of $15.

## Next

Stage 4a: build the two-layer attention-only model, the shifted-key control and the one-layer comparator; time CPU
vs GPU; write the pilot worker definition.
