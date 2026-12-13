"""Data for the "TTNs predict and accelerate induction" slides, read from saved results on the induction-followup
branch with `git show` (no training, no branch switch). Writes figures/ind_*.dat and prints the numbers quoted on the
slides.

Toy TTN (studies/induction_dynamics, Experiment 2): the three-core TTN on the eight-prompt single-source task, teacher
s = (s_C, s_D) = (0.5, 0.5). C is unconditional copying, D selective copying (induction; I = 4D). Two arms:
  shared   ordinary gradient descent;
  blocked  the copy residual's update of the shared value encoder u is removed.
Curves: the factor-ODE forecast (results/forecasts/e2.npz, committed before training) as lines, and raw-prompt
gradient descent at eta = 0.005 (results/e2.npz) as dots. Plotted as C / s_C and D / s_D against gradient-flow time.

Attention model (studies/induction_attention/copy_transfer, fresh seeds 200-219): a two-layer attention-only
transformer. Arms fork at the moment copying is being learned (t0 = 3-4): ordinary SGD; sub, which removes the copy
term from the final head's V/O update for 20 time units; sham, an equal-norm update orthogonal to the copy and
induction gradients. Onset = first log with D >= 0.05 (fresh_result.json, T_obs).

Usage: python slides/learning-dynamics/induction_data.py   (from the repository root)
"""
import io
import json
import subprocess
from pathlib import Path

import numpy as np

BRANCH = "induction-followup"
OUT = Path(__file__).parent / "figures"
T_MAX = 230.0      # toy plot's time axis: past the blocked arm's induction half-time (182.1)


def show(path):
    return subprocess.run(["git", "show", f"{BRANCH}:{path}"], capture_output=True, check=True).stdout


def save(name, x, y, every=1, header=""):
    np.savetxt(OUT / f"{name}.dat", np.c_[x, y][::every], fmt="%.5f", header=header)


if __name__ == "__main__":
    rev = subprocess.run(["git", "rev-parse", "--short", BRANCH], capture_output=True, text=True).stdout.strip()
    print(f"{BRANCH} at {rev}")
    OUT.mkdir(exist_ok=True)

    f = np.load(io.BytesIO(show("studies/induction_dynamics/results/forecasts/e2.npz")))
    g = np.load(io.BytesIO(show("studies/induction_dynamics/results/e2.npz")))
    k = f["t"] <= T_MAX
    kg = g["t"] <= T_MAX
    for arm in ("shared", "blocked"):
        for c in ("C", "D"):
            save(f"ind_toy_{arm}_{c}_ode", f["t"][k] / T_MAX, f[f"{arm}_{c}"][k] / 0.5, every=4,
                 header=f"{rev} forecasts/e2.npz {arm}_{c}: t / {T_MAX}, value / 0.5")
            save(f"ind_toy_{arm}_{c}_gd", g["t"][kg] / T_MAX, g[f"{arm}_eta0.005_{c}"][kg] / 0.5, every=120,
                 header=f"{rev} e2.npz {arm}_eta0.005_{c}: t / {T_MAX}, value / 0.5")
    e2 = json.loads(show("studies/induction_dynamics/results/e2.json"))
    for arm in ("shared", "blocked"):
        r = e2["runs"][f"{arm}_eta0.005"]
        print(f"toy {arm}: copy half-time {r['copy']['interp']:.2f}, induction half-time {r['induction']['interp']:.2f}")

    fr = json.loads(show("studies/induction_attention/copy_transfer/fresh_result.json"))
    rows = [r for r in fr["rows"] if not r["missing"]]
    T = {a: np.array([r["T_obs"][a] for r in rows]) for a in ("ordinary", "sub", "sham")}
    np.savetxt(OUT / "ind_attn_onsets.dat", np.c_[[r["seed"] for r in rows], T["ordinary"], T["sub"], T["sham"]],
               fmt=["%d", "%.2f", "%.2f", "%.2f"], header=f"{rev} fresh_result.json: seed, onset ordinary, sub, sham")
    # the slide draws one row per seed, sorted by ordinary onset: \attnonsets = row/ordinary/sub/sham,...
    order = np.argsort(T["ordinary"])
    rows_tex = ",".join(f"{i}/{T['ordinary'][j]:.1f}/{T['sub'][j]:.1f}/{T['sham'][j]:.1f}" for i, j in enumerate(order))
    (OUT / "ind_attn_onsets.tex").write_text(f"% {rev} fresh_result.json, written by induction_data.py\n"
                                             f"\\def\\attnonsets{{{rows_tex}}}\n")
    d_sub, d_sham = T["sub"] - T["ordinary"], T["sham"] - T["ordinary"]
    print(f"attention: n = {len(rows)}; onset ordinary {T['ordinary'].min():.0f}-{T['ordinary'].max():.0f}; "
          f"copy-removed delay median {np.median(d_sub):.0f} (range {d_sub.min():.0f}-{d_sub.max():.0f}, "
          f"{(d_sub > 0).sum()}/{len(rows)} positive); sham |delay| max {np.abs(d_sham).max():.0f}")
