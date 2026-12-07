# Stage 2a development notes (seeds 0-9, before any arm)

Written on the coordinator before the development arms ran. Exploratory: these numbers choose the branch rule and the
group; they are not a test. Data: `measure_dev.json` (per seed and the table below), trunks in
`runs/induction_attention/copy_transfer/trunks/` (git-ignored), code `../copy_transfer.py`.

**When copying is learned.** Retrained from initialization with a log and checkpoint every 10 steps (t = 1), C on the
intervention bank rises from about 0 to 0.25 at t = 3-4 and is within 0.002-0.027 of 0.5 by t0 + 20 in all ten seeds,
while D stays below 2e-4, inside its noise (selection-bank SE about 1e-4). So the copy-learning window is t of about
1 to 25, three orders of magnitude earlier than onset (t of about 800-1700 in pilot 2).

**The checkpoint rule** (`branch_point`): the first log with C >= 0.25 on the intervention bank, rising at each of the
two previous logs, and D on the selection bank below D* = 0.05. It fires at t0 = 3 (seven seeds) or 4 (three seeds), at
C0 = 0.255-0.349 (`dev/spec.json`).

**The decomposition** L = (C - 1/2)^2 + (D - 1/2)^2 + R holds on the balanced bank to 6e-17 in L and 8e-16 in the
gradient at initialization, mid-copy and at an inflated weight scale (`checks.json`), and to below 4e-16 in the
gradient at every measured checkpoint.

**Per-group copy terms at the branch point** (seeds 0-5, median [range]; u_{C,b} = 2 e_C grad_b C on bank 4141; the
transfer is the symmetric difference of the matching head's gain g = sigma_1(dD/dM)/sqrt(d_h) along +-u_{C,b}, per unit
time of that group's copy flow, relative to g):

| group | copy rate <grad_b C, u_{C,b}> | immediate response J1 = <grad_b D, u_{C,b}> | cos(grad_b C, grad_b D) | (1/g) dg/dt from b's copy flow | per unit of copy rate |
|---|---:|---:|---:|---:|---:|
| layer 1 | 0.041 [0.036, 0.044] | -1.8e-6 [-2.2e-5, 2.6e-5] | -0.02 [-0.21, 0.29] | 0.090 [0.062, 0.099] | 2.2 [1.4, 2.7] |
| final Q/K | 6e-5 | 2e-7 | 0.04 | 0.0004 | 5.9 |
| final V/O | 0.044 [0.039, 0.049] | -8.1e-6 [-2.5e-5, 5.3e-6] | -0.45 [-0.85, 0.39] | 0.197 [0.146, 0.258] | 4.5 [3.8, 5.3] |
| embeddings + readout | 0.092 [0.089, 0.118] | -1.7e-5 [-4.8e-5, 4.0e-5] | -0.09 [-0.22, 0.20] | 0.331 [0.280, 0.413] | 3.4 [3.1, 3.9] |

All three copy-carrying groups raise the gain in every seed, and the effect shrinks as copying completes (final V/O:
0.197 at t0, 0.051 at t0 + 10, 0.019 at t0 + 20). The immediate response of D has no consistent sign in any group and is
tiny: for final V/O, |J1| integrated over the window is a few times 1e-5, against D* = 0.05.

**The nominated group: final V/O (W_V, W_O of the second layer).** The TTN's shared value encoder u sits between the
value token and both readouts, so the copy gradient that grows it raises the gain on which the private induction factors
grow. In the two-layer model the final head is the matching head: its Q/K are the private induction factors (their gain
is g), and its V/O carry the attended value to the output in both unconditional copying (broad attention over the two
values) and selective copying (attention to the matching value). That is the closest structural analog of u, and the
measurements agree: final V/O carries a third of the copy learning, and per unit of copying it raises the matching
head's gain more than any other copy-carrying group (4.5 against 3.4 and 2.2; final Q/K carries almost no copying).
Embeddings + readout has the largest absolute transfer but mixes every token's embedding with the readout (the reason
pilot 2 step 4 also avoided it), and its copy path does not have to pass through the matching head.

**Smoke test** (seed 0, two time units of each arm on the coordinator): the sub arm's gain is 12% below the ordinary
arm's at t0 + 2 (5.18e-4 against 5.91e-4) and C is 0.022 lower; the sham arm's gain is within 0.3% and C within 1e-4.

Seeds 6-9 were still being measured when the definition was committed (`5ab7b48`). With them added (all ten seeds,
`measure_dev.json`), the transfer per unit of copy rate is 4.3 [3.0, 5.3] for final V/O, 3.4 [2.8, 3.9] for embeddings +
readout and 2.0 [1.4, 2.7] for layer 1; final V/O's copy rate is 0.045 [0.039, 0.053] and its J1 is -6.4e-6
[-2.5e-5, 2.4e-5], cos(grad C, grad D) -0.35 [-0.85, 0.74]. Final V/O keeps the largest median transfer per unit of
copying, but its range now overlaps that of embeddings + readout; the nomination stands as committed.

## Development arms (worker `copy-dev`, after the definition was committed)

Scored by `copy_transfer_analysis dev` (`dev_result.json`), D on the selection bank 2121, onset at D* = 0.05:

| seed | t0 | T ordinary | T sub | T sham | delay sub | delay sham | R = (T_sub - t0)/(T_ord - t0) | gain deficit at t0 + 20 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4 | 1189 | 1549 | 1185 | 359 | -4.5 | 1.30 | 0.30 |
| 1 | 4 | 1188 | 1651 | 1180 | 463 | -7.8 | 1.39 | 0.39 |
| 2 | 3 | 1015 | 1557 | 1027 | 542 | +11.9 | 1.54 | 0.50 |
| 3 | 3 | 992 | 1334 | 990 | 342 | -2.0 | 1.35 | 0.33 |
| 4 | 3 | 1679 | 2720 | 1636 | 1041 | -42.9 | 1.62 | 0.53 |
| 5 | 3 | 1233 | 1893 | 1220 | 660 | -13.0 | 1.54 | 0.48 |
| 6 | 3 | 1055 | 1720 | 1035 | 665 | -20.4 | 1.63 | 0.50 |
| 7 | 4 | 916 | 1201 | 914 | 285 | -2.1 | 1.31 | 0.31 |
| 8 | 3 | 937 | 1207 | 943 | 270 | +6.0 | 1.29 | 0.36 |
| 9 | 3 | 794 | 1189 | 795 | 395 | +1.0 | 1.50 | 0.48 |

- **A lasting copy-specific shift is present** by the definition's criterion: median sub delay 429 (range 270-1041), all
  10 positive; median |sham delay| 6.9 (range -42.9 to +11.9). No arm censored or missing.
- The gain deficit (1 - g_sub/g_ord on bank 4141) is 0.30-0.53 at the window's end and stays within a few hundredths of
  that value at every later gain log through t of about 300 (`dev_result.json`, `gain_rel_sub`); the sham's gain is
  within -1.6% to +3.5%. C at the window's end is the same in all three arms to 0.005: the other groups take over the
  copying, so final V/O never receives the copy feature afterwards.
- Exploratory relations that the stage-2b forecast is built on (development seeds only): the log gain deficit
  -log(1 - delta) correlates with the checkpoint quantity P = (1/g) dg/dt (final V/O copy flow) x e_C / (total copy
  rate) at r = 0.89 (ratio 2.0-3.1); log R correlates with -log(1 - delta) at r = 0.95 (ratio 0.56-0.75, where the TTN's
  rate proportional to the gain would give 1); and T_ord - t0 correlates with 1/g0 at r = 0.85.
