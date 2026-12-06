# Stage 0: audit fixes, old against corrected values

Every correction in section 1 of [`BRIEF.md`](BRIEF.md) leaves the first round's conclusions standing, and every value the brief expected reproduces exactly. The one number that moves is seed 1's t90 in the sequence reproduction gate, from 2,050 to 2,100 updates, and the gate still passes for all three seeds. The toy study, rerun end to end from a single command into a versioned folder, matches every published forecast and training record to the last bit. No training was run for this stage.

All values below come from [`results/stage0/audit.json`](results/stage0/audit.json) (`python -m studies.induction_dynamics.followup.audit`), which reads only the first round's published records and the versioned toy rerun in `results/toy/`. The published files in `../results/`, `../results/forecasts/` and `../seq/results/` are unchanged.

## Old against corrected values

| Item | Published | Corrected | Brief expected |
|---|---|---|---|
| 1. t90, seed 0 (updates) | 2,150 | 2,150 | 2,150 |
| 1. t90, seed 1 | 2,050 (seed 0's Bayes accuracy 0.95485) | **2,100** (its own, 0.95790) | 2,100 |
| 1. t90, seed 2 | 2,250 | 2,250 (its own, 0.95510) | 2,250 |
| 1. gate, seeds 0 / 1 / 2 | passed / passed / passed | passed / passed / passed, window 1,777-2,588, no loss point outside the widened envelope | inside the window |
| 3. ODE half-time event | hard-coded C, D = 0.25 | s / 2 (or an explicit threshold) | |
| 3. saved forecasts changed by the event fix | | none (every forecast used s = (0.5, 0.5), so s / 2 = 0.25) | |
| 3. step-3 measurements without a stable α | scored anyway (fallback to smallest α) | marked invalid and left out of counts: 0 of 9 in the saved data | all stable |
| 4. accuracy, GD vs ODE crossing, η = 0.005 | "within 0.1%" for every crossing | E2: ≤ 0.02336 (≤ 0.046%); E3: ≤ 0.01977 (≤ **0.220%**, d = 1e-6, γ = 2); E5: ≤ 0.02766 (≤ 0.088%); E2+E3+E5: ≤ **0.02766**, ≤ 0.220% | 0.220%, 0.02766, 0.02336 |
| 4. nominee = held-out equal-norm winner, own pool of 11 candidates | 9/9 | 9/9 (0 invalid) | |
| 4. nominee = held-out winner over all 31 blocks | (not reported) | **4/9** | 4/9 |
| 4. always the root = held-out winner among the 11 | (not reported) | **7/9** | 7/9 |
| 4. all-block rule (largest discovery P_b/‖∇_b C‖ over 31) = held-out winner over 31 | (not reported) | **9/9**, exploratory: chosen on these data | 9/9 |
| 4. key-blind copier checks | absent | 12 new asserted comparisons, all pass | |
| 5. checks counted | "59 checks" | **57** asserted comparisons + 2 diagnostics in the published file; 69 asserted after item 4's additions, 0 failed | 57 |
| 5. toy rerun against published records | | 0.0 largest absolute difference over 1,204 JSON numbers and 118 arrays | |

**Crossing conventions.** The accuracy row uses the first sampled GD step at or above the threshold, t = ηn, against the ODE's exact event time. With linear interpolation between the straddling steps the bounds at η = 0.005 are E2 0.02148 (0.042%), E3 0.01478 (0.169%), E5 0.02407 (0.084%), all three 0.02407 (0.169%). At η = 0.001 (E3 only) the first-sampled bound is 0.00377 (0.048%), and at η = 0.0025 (E2 only) it is 0.01175 (0.025%). The published README's single "within 0.1%" sentence therefore holds for E2 and E5 at η = 0.005 and fails for the E3 clones at that step, where the d = 1e-6, γ = 2 clone's crossing is off by 0.220%.

**Which blocks win over all 31.** In the five cases where the historical nominee is not the global held-out winner, the winner is a level-1 fusion node on the left half, W1_1 (three cases) or W1_2 (two), and W1_0 to W1_2 fill most of the top three elsewhere (`audit.json`, `nominees.cases`). Those nodes combine the key and value of pairs 0-2, which are competitor positions in half the probe families and never the designated source. So the 11-candidate pool, chosen from the designated source and query paths, leaves out the blocks whose copy pulse moves held-out D most per unit norm at the later checkpoints (seed 0 at 800 and 1,000, seed 1 at 900, seed 2 at 900 and 1,000). The root wins over all 31 only at the plateau checkpoints and at seed 1's update 800. The all-block rule was chosen after seeing this, so these nine cases can't validate it: it is frozen in [`PLAN.md`](PLAN.md) and tested only on new seeds 3-7.

**Adam.** The first round's README says Adam's per-coordinate normalization "cancels the mechanism the theory relies on". Nothing in the first round measured that, so it is now a hypothesis: Adam's normalization may remove the speed-up a larger shared gain gives the private factors under gradient flow. Stage 3 tests it by running the same pulses under plain SGD.

## What changed in the code

- `seq/train.py`: `compare(log, seed)` uses `bayes_diag(seed)`, the saved original value for seeds 0-2 and, for new seeds, the same computation on that seed's own diagnostic set (a test checks that the computation reproduces the saved values for seeds 0-2). New study records go to `followup/results/regen/` and never overwrite an existing file. `advance` and `Logger` gain optional per-update windows, extra probe banks, a constant-LR hook for SGD and a post-update hook; the defaults are unchanged (`seq/checks.py`'s bitwise comparison with `regen_s0` still holds).
- `seq/run.py`: `branch_rule` returns each stage's checkpoint or an explicit outcome ("stage not reached by the horizon", "plateau unavailable: ..."), never a substituted step 300. The historical plateau rule is kept and reproduces the published branch points; an online rule (first checkpoint ≥ 300 with C ≥ 1.0 and D ≥ 0.02, unavailable if D there is already ≥ 0.04 D*) is added for new seeds. The first round's `branch` is replaced by `branch_run`, which writes one file per run into a protocol directory (`seq/protocol.py`) and accepts a cached run only if the protocol spec, run spec, checkpoint SHA-256 and logged steps all match; otherwise it raises.
- `seq/summarize.py`: no stable α marks the measurement invalid (also when every held-out product is zero); `counts` reports valid successes with the invalid count. The declared fallback threshold for censored ordinary arms is implemented (`fallback_threshold`, `crossing_outcome`). The corrected summary is written to `followup/results/stage0/summary.json`.
- `seq/pulse.py`: `nominate_all`, the frozen all-block rule. `seq/probes.py`: banks at another source position and with fresh fillers; the discovery and held-out banks are bit-identical to before.
- `model.py`: `solve_factors(..., thresholds=None)` with default s / 2.
- `checks.py`: only asserted comparisons are counted; the key-blind copier f = v (C = 1, D = 0) and its two-source analogue F = v1 + v2 (agreeing margin 2, conflicting margin 0) are new checks; output goes to `--out` (default `followup/results/toy/`).
- `experiments.py`: with no arguments it runs the whole toy study in dependency order into `--out` (default `followup/results/toy/`) and refuses to write `results/`. The E5 runs save their own time axes (`<run>_t`), and `plot.py` uses them (`followup/figures/fig4_two_source.pdf`).
- `followup/tests.py`: nine regression tests, one per failure named in the brief (seed reference changes the crossing; no-rise and missing-plateau logs; censoring fallback; protocol refusal of changed spec, terminal step, cadence and checkpoint; ODE event at s = (1, 1); empty stable set and zero response; new banks; all-block rule).

## Reproduce

```bash
python -m studies.induction_dynamics.followup.tests                       # 9 regression tests
python -m studies.induction_dynamics.checks                               # 69 asserted comparisons -> followup/results/toy/checks.json
python -m studies.induction_dynamics.experiments                          # whole toy study -> followup/results/toy/ (about 15 min, one core)
python -m studies.induction_dynamics.seq.summarize                        # corrected Exp. 6 summary -> followup/results/stage0/summary.json
python -m studies.induction_dynamics.followup.audit                       # this table -> followup/results/stage0/audit.json
```
