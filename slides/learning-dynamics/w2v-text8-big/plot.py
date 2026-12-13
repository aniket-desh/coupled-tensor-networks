"""Figures and summary for w2v-text8-big, from results/ only. Usage: python plot.py (from this folder or anywhere).

sweep.pdf, left: final Google analogy accuracy and the rank of 'queen' for king - man + woman in each run.
sweep.pdf, right: for the paper-scale runs (V = 10000, d = 200, seeds 0-2), analogy accuracy over training on top of
the loss, rescaled as (L(0) - L(t)) / (L(0) - L(end)) so both read 0 -> 1, on a log time axis. Steps in the loss are
modes of M* switching on; the question is whether accuracy jumps at the same times.
Prints one line per run, the convergence check and the step alignment summary.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RUNS = ["v1500_d20", "v2000_d50", "v5000_d50", "v5000_d100", "v10000_d100", "v10000_d200", "v10000_d200_s1",
        "v10000_d200_s2", "v20000_d200", "v20000_d300"]
BLUE, TEAL, INK, GREY = "#3577FC", "#11E8C3", "#031A26", "#8c8c8c"


def load(run):
    return np.load(HERE / "results" / run / "w2v_run.npz")


def jumps(t, y, frac=0.02):
    """Times where y rises by more than frac of its total range within one readout interval."""
    dy = np.diff(y)
    return t[1:][dy > frac * (y.max() - y.min())]


if __name__ == "__main__":
    rows = []
    for r in RUNS:
        d = load(r)
        gap = (d["loss"][-1] - d["loss_floor"]) / d["loss_floor"]
        rows.append((r, float(d["acc"][-1]), int(d["queen_rank"][-1]), float(d["analogy_cos"]), int(d["n_questions"]),
                     gap))
        print(f"{r:16s} acc {d['acc'][-1]:.3f} on {int(d['n_questions'])}  queen rank {int(d['queen_rank'][-1])}  "
              f"cos {float(d['analogy_cos']):.2f}  loss above floor {100 * gap:.4f}%  top5 {list(d['analogy_top'])}")
    print("all within 0.5% of the floor:", all(g < 0.005 for *_, g in rows))

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    a = ax[0]
    x = np.arange(len(rows))
    a.bar(x, [r[1] for r in rows], color=BLUE)
    for k, r in enumerate(rows):
        a.text(k, r[1] + 0.01, f"q#{r[2]}", ha="center", fontsize=7, color=INK)
    a.set_xticks(x, [r[0] for r in rows], rotation=45, ha="right", fontsize=7)
    a.set(ylabel="Google analogy accuracy (in-vocabulary questions)",
          title="final accuracy; q#k: queen is the k-th nearest to king - man + woman")

    a = ax[1]
    for r, ls in (("v10000_d200", "-"), ("v10000_d200_s1", "--"), ("v10000_d200_s2", ":")):
        d = load(r)
        L = d["loss"]
        a.plot(d["t"][1:], ((L[0] - L) / (L[0] - L[-1]))[1:], color=GREY, ls=ls, lw=1)
        a.plot(d["t_an"][1:], d["acc"][1:] / d["acc"][-1], color=BLUE, ls=ls, lw=1.4)
        j = jumps(d["t_an"], d["acc"])
        print(f"{r}: accuracy jumps (>2% of its range per readout) at t = {np.round(j, 4)}")
    a.set_xscale("log")
    a.set(xlabel="time (lr x steps)", ylabel="fraction of final value",
          title="V=10000, d=200, 3 seeds: loss drop (grey), analogy accuracy (blue)")
    fig.tight_layout()
    fig.savefig(HERE / "sweep.pdf")
    print("wrote", HERE / "sweep.pdf")
