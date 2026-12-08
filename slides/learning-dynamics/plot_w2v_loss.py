"""Loss curve of word2vec_text8.py's run for the slide: figures/w2v_run.npz -> figures/w2v_loss.dat.

Keeps t <= T_PLOT (the first, visibly separate steps; past them text8's dense eigenvalues merge the steps into a
ramp) and rescales both axes to [0, 1] so the TikZ plot box sets the size. The y axis is
(L(t) - L(T_PLOT)) / (L(0) - L(T_PLOT)): the loss above its value at the right edge, as a fraction of the drop.
"""
import sys
from pathlib import Path
import numpy as np

T_PLOT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.06
fig = Path(__file__).parent / "figures"
d = np.load(fig / "w2v_run.npz")
t, L = d["t"], d["loss"]
k = t <= T_PLOT
t, L = t[k], L[k]
y = (L - L[-1]) / (L[0] - L[-1])
np.savetxt(fig / "w2v_loss.dat", np.c_[t / T_PLOT, y][::2], fmt="%.4f")
print(f"T_PLOT={T_PLOT}  points={k.sum()//2}")
