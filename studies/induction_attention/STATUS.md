# induction_attention status

Stage: 1 done (bridge, pushed 5a3f7ea); stage 4a pilot running on worker oqoxvk4xwohq9t (A40, $0.59/h, launched 21:58 UTC, cap 2 h).

## Stage 1: TTN-to-attention bridge (CPU, $0)

All three small-seed limits reproduce. On the 16 two-source prompts with C(0) = 0.5, D* = 0.05, the ODE forecast
of T(D0/10) - T(D0) at D0 = 1e-8 is 1.45054 (TTN), 2.30259 (head, beta = w_Q w_K) and 3.6e-8 (head, trained beta),
against the brief's 1.45054, 2.30259, 0. Raw-prompt GD matches with a first-order Euler bias (+0.0029 TTN, +0.0029
head_qk at eta = 0.005, halving at the smaller step); Richardson extrapolation from eta = 0.01, 0.005 recovers the
ODE to 4e-5. Gradient checks pass to 7e-12. Forecasts committed in 1f986a5 before GD.

## Stage 4a: pilot (gate)

Definition `pilot/EXPERIMENT.md` (approved, committed b3bd828 with the code and the analysis script before launch).
Timing on the worker: CPU at 7 processes 314 steps/s aggregate against 211 on the A40, so the grid runs on CPU
(about 50 min for 24 runs: attn2/shift1/attn1 x seeds 0,1 x lr 0.1, 0.25 x init 1, 0.3).

## Spend

Pilot worker: $0.59/h, at most $1.18 (2 h cap). Projected total for this session so far: $1.2 of $15.

## Next

Collect the pilot, run `pilot_analysis.py`, decide the gate.
