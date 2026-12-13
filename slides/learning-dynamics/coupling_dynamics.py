"""Data for the "Sharing a core couples features" slide: a one-layer TTN, root C with left and right cores L, R,

    T_oij = sum_ab C_oab L_ai R_bj,

trained by population gradient flow (all 2*2*2 + 2*2 + 2*2 = 16 parameters) on a two-feature teacher
T* = s1 (one-hot at o=0) + s2 (one-hot at o=1), s = (1, 0.2), from the balanced aligned init of size delta.

  independent: feature k uses its own entry of every core, k -> (C_kkk, L_kk, R_kk). Each c_k is then a product of
               three scalars, and balanced gradient flow gives exactly the depth-3 DLN mode equation
               dc/dt = 3 c^(4/3) (s - c), solved separately here and overlaid as the prediction.
  shared:      both features use the same left entry, k -> (C_k0k, L_00, R_kk). This is the aligned sector of
               studies/shared_feature's shared model (c_k = a r_k b_k with a shared), at the same rho = 0.2 and
               delta = 0.01 as its experiment e1.

Writes figures/coupling_{indep,dln,shared}_{1,2}.dat (time / T_PLOT, c_k / s_k) and prints the half-times.
Usage: python slides/learning-dynamics/coupling_dynamics.py   (from the repository root, so `ctn` imports)
"""
from pathlib import Path

import numpy as np

from ctn import integrate
from ctn.measure import half_time
from ctn.network import Network

S = np.array([1.0, 0.2])
DELTA, T_PLOT = 0.01, 600.0
DIMS = dict(o=2, a=2, b=2, i=2, j=2)
SPEC = 'oab,ai,bj->oij'
INDEP = Network(SPEC, DIMS, [dict(o=k, a=k, b=k, i=k, j=k) for k in range(2)])
SHARED = Network(SPEC, DIMS, [dict(o=k, a=0, b=k, i=0, j=k) for k in range(2)])
OUT = Path(__file__).parent / 'figures'


def flow(net):
    """Gradient flow on all parameters from the balanced aligned init; returns a time grid and c_k(t)."""
    T = net.teacher(S)
    sol = integrate.solve(lambda th: -net.grad(th, T), net.aligned(DELTA), T_PLOT, max_step=0.5)
    t = np.linspace(0, T_PLOT, 1201)
    return t, net.coeffs(sol.sol(t))


def dln(c0, s):
    """Depth-3 deep linear network mode, balanced: dc/dt = 3 c^(4/3) (s - c)."""
    sol = integrate.solve(lambda c: 3 * np.abs(c) ** (4 / 3) * (s - c), np.array([c0]), T_PLOT, max_step=0.5)
    t = np.linspace(0, T_PLOT, 1201)
    return sol.sol(t)[0]


if __name__ == '__main__':
    t, ci = flow(INDEP)
    pred = np.array([dln(DELTA ** 3, sk) for sk in S])      # each independent entry starts at delta, c = delta^3
    print('max |c_TTN - c_DLN| / s:', np.abs(ci - pred).max(axis=1) / S)
    ts, cs = flow(SHARED)
    h = {name: [half_time(tt, c[k], S[k]) for k in range(2)] for name, tt, c in (('independent', t, ci),
                                                                                  ('shared', ts, cs))}
    print('half-times', h, ' speedup of feature 2:', h['independent'][1] / h['shared'][1])
    OUT.mkdir(exist_ok=True)
    for name, tt, c in (('indep', t, ci), ('dln', t, pred), ('shared', ts, cs)):
        for k in range(2):                                      # TikZ's plot file reads two columns
            np.savetxt(OUT / f'coupling_{name}_{k + 1}.dat', np.c_[tt / T_PLOT, c[k] / S[k]][::3], fmt='%.5f',
                       header=f'{name}, feature {k + 1}: time / {T_PLOT}, c/s  (s = {S.tolist()}, delta = {DELTA})')
