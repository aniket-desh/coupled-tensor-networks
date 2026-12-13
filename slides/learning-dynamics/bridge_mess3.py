"""Belief-state fractal of the Mess3 process for the closing slide's icon: -> figures/bridge_mess3.dat.

Mess3 (Marzen & Crutchfield 2017; the process of Shai et al. 2024, "Transformers represent belief state geometry
in their residual stream") is a hidden Markov model with 3 hidden states and 3 tokens. With b = (1 - a)/2 and
y = 1 - 2x, the labelled transition matrices are

    T^(k)_ij = P(token k, next state j | state i) = A_ij E_jk,   A_ij = y if i == j else x,   E_jk = a if j == k else b,

so the state stays put with probability y and the token names the new state with probability a. An observer who
sees token k updates its belief eta (a distribution over the hidden states) by Bayes' rule,

    eta' = eta T^(k) / (eta T^(k) 1),

starting from the stationary distribution (1/3, 1/3, 1/3). The beliefs reached by all token sequences form a
fractal in the 2-simplex. This script enumerates every sequence up to length DEPTH, projects the beliefs to an
equilateral triangle of circumradius 1 centred at the origin (state 0 bottom-left, 1 bottom-right, 2 top), and
keeps one point per CELL x CELL grid cell so that dense regions do not pile up dots smaller than a pixel.

Output columns: x y w0 w1 w2. The integers w_i are colour-mix weights for the three corner colours: the belief
in state i, stretched linearly so that the smallest belief in the set maps to 0 and the largest to 100, rounded to
a multiple of STEP. Rows are sorted by the weights so that dots of one colour are consecutive. The first two
columns alone work with TikZ `plot file`. figures/bridge_theory.tex reads the file.

Run: python3 bridge_mess3.py [x a DEPTH CELL OUT]
"""
import sys
from pathlib import Path
import numpy as np

X = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15
A = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
DEPTH = int(sys.argv[3]) if len(sys.argv) > 3 else 10
CELL = float(sys.argv[4]) if len(sys.argv) > 4 else 0.008    # in units of the circumradius
STEP = 10                                                    # colour weights are rounded to this many percent
OUT = Path(sys.argv[5]) if len(sys.argv) > 5 else Path(__file__).parent / "figures" / "bridge_mess3.dat"

b, y = (1 - A) / 2, 1 - 2 * X
trans = np.where(np.eye(3, dtype=bool), y, X)                # A_ij
emit = np.where(np.eye(3, dtype=bool), A, b)                 # E_jk
T = np.stack([trans * emit[:, k] for k in range(3)])         # T[k, i, j] = A_ij E_jk
assert np.allclose(T.sum(0).sum(1), 1)                       # sum_k T^(k) is row-stochastic

level = np.full((1, 3), 1 / 3)                               # stationary prior
beliefs = [level]
for _ in range(DEPTH):
    nxt = np.einsum("ni,kij->nkj", level, T).reshape(-1, 3)  # eta T^(k) for every belief and token
    level = nxt / nxt.sum(1, keepdims=True)
    beliefs.append(level)
eta = np.concatenate(beliefs)

corners = np.array([[np.cos(t), np.sin(t)] for t in np.deg2rad([210, 330, 90])])
xy = eta @ corners
# One belief per grid cell, shallowest sequence first (np.unique returns the first occurrence).
_, keep = np.unique(np.floor(xy / CELL).astype(int), axis=0, return_index=True)
keep.sort()
xy, eta = xy[keep], eta[keep]
# Colour weights: beliefs stretched so that the three tips of the fractal get the pure corner colours (the
# beliefs themselves only span [eta.min(), eta.max()], which would leave every dot a muddy mixture).
stretched = (eta - eta.min()) / (eta.max() - eta.min())
w = STEP * np.rint(100 * stretched / STEP).astype(int)
order = np.lexsort(w.T)                                      # equal colours consecutive: one PDF path per colour
xy, w = xy[order], w[order]
np.savetxt(OUT, np.c_[xy, w], fmt="%.4f %.4f %d %d %d", header=f"Mess3 x={X} a={A} depth={DEPTH} cell={CELL}: x y w0 w1 w2")
print(f"x={X} a={A} depth={DEPTH} cell={CELL}: {3 ** (DEPTH + 1) // 2} beliefs -> {len(xy)} points, "
      f"{len(np.unique(w, axis=0))} colours -> {OUT}")
