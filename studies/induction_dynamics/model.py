"""Induction in the three-core TTN: raw-prompt model, output projections, and the factor flows that forecast it.

Task (BRIEF.md Part I). A prompt is (k, v, q) in {-1, +1}^3; the target is y = v 1{k = q} = v/2 + qkv/2, so the
teacher strengths are s = (s_C, s_D) = (0.5, 0.5), passed explicitly (the repo usually sets s_1 = 1).

Value basis (the repo's): x_v = (v, 1), x_k = (1, k), x_q = (1, q). The value sits in coordinate 0, matching
g = (1, 0). The cell is

    f(k, v, q) = (u . x_v) x_q^T R B x_k                     (shared, 10 parameters: u, R, B)
    f(k, v, q) = sum_o x_q,o (U[o] . x_v) (R B x_k)_o          (unshared control, 12 parameters: U, R, B)

which are the repo's SHARED ('i,oa,aj->oij') and CONTROL ('oi,oa,aj->oij') networks with theta = [u|U, R, B]
flattened row-major. The torch code here contracts the three cores with the raw tokens and never builds the
tensor T, so it is an independent route to the same loss and gradient.

Projections, for any scalar predictor on the eight balanced prompts:
    C = E[v f],  D = E[qkv f],  Delta_g = 2(C + g D),  I = Delta_+ - Delta_- = 4 D.

Aligned factor flow (Section 4), with mode weights w scaling the residuals (Section 8: the two-source task with
agreement probability p has w = (4p, 4(1-p)); the single-source task has w = (1, 1)):
    shared:   da = r_C b_C w_C e_C + r_D b_D w_D e_D,  dr_m = a b_m w_m e_m,  db_m = a r_m w_m e_m
    blocked:  the same without the copy term in da (u's update minus e_C grad_u C)
    unshared: da_m = r_m b_m w_m e_m, dr_m = a_m b_m w_m e_m, db_m = a_m r_m w_m e_m.
"""
import itertools

import numpy as np
import torch
from scipy.integrate import solve_ivp

from studies.shared_feature.model import CONTROL, SHARED

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

S_TEACHER = np.array([0.5, 0.5])
G = np.array([1.0, 0.0])

# ------------------------------------------------------------------ prompts
# Single source: all eight (k, v, q), uniform.
PROMPTS = np.array(list(itertools.product([-1, 1], repeat=3)), float)  # columns k, v, q


def target(P):
    k, v, q = P.T
    return v * (k == q)


# Two sources: keys (k, -k), values (v1, v2), query q; label is the value of the matching key.
PROMPTS2 = np.array(list(itertools.product([-1, 1], repeat=4)), float)  # columns k, q, v1, v2


def target2(P):
    k, q, v1, v2 = P.T
    return np.where(q == k, v1, v2)


def weights2(p):
    """Probability of each of the 16 tuples when v2 = v1 with probability p: p/8 agreeing, (1-p)/8 conflicting."""
    agree = PROMPTS2[:, 2] == PROMPTS2[:, 3]
    return np.where(agree, p / 8, (1 - p) / 8)


# ------------------------------------------------------------------ raw-prompt forward passes (torch, float64)
def embed(P):
    k, v, q = (torch.as_tensor(P[:, i]) for i in range(3))
    one = torch.ones_like(k)
    return torch.stack([v, one], 1), torch.stack([one, k], 1), torch.stack([one, q], 1)


def cell(params, P):
    """Scalar output on prompts P (n, 3) from the three cores; params = (u or U, R, B) torch tensors."""
    U, R, B = params
    xv, xk, xq = embed(P)
    key = xk @ B.T @ R.T  # (n, o): R B x_k for each prompt
    if U.ndim == 1:
        return (xv @ U) * (xq * key).sum(1)
    return torch.einsum('no,oi,ni,no->n', xq, U, xv, key)


def two_source(params, P2):
    """F = f(k, v1, q) + f(-k, v2, q) with one tied cell."""
    k, q, v1, v2 = P2.T
    return cell(params, np.stack([k, v1, q], 1)) + cell(params, np.stack([-k, v2, q], 1))


def half_mse(params, P=PROMPTS, w=None):
    f = cell(params, P)
    y = torch.as_tensor(target(P))
    w = torch.full((len(P),), 1 / len(P)) if w is None else torch.as_tensor(w)
    return 0.5 * (w * (f - y) ** 2).sum()


def half_mse2(params, w):
    F = two_source(params, PROMPTS2)
    return 0.5 * (torch.as_tensor(w) * (F - torch.as_tensor(target2(PROMPTS2))) ** 2).sum()


# ------------------------------------------------------------------ readouts
def deltas(f_of):
    """Delta_g = 1/2 sum_q [f(k=gq, v=+1, q) - f(k=gq, v=-1, q)] for g = +1, -1, from a function of prompts."""
    out = []
    for g in (1, -1):
        P = np.array([[g * q, v, q] for q in (-1, 1) for v in (1, -1)], float)
        f = f_of(P)
        out.append(0.5 * ((f[0] - f[1]) + (f[2] - f[3])))
    return np.array(out)


def readout(params):
    """C, D, I, Delta_+, Delta_- from the swap differences (Section 5), as floats."""
    with torch.no_grad():
        dp, dm = deltas(lambda P: cell(params, P).numpy())
    return dict(C=(dp + dm) / 4, D=(dp - dm) / 4, I=dp - dm, Dp=dp, Dm=dm)


def projections(params):
    """Differentiable C = E[v f] and D = E[qkv f] over the eight prompts."""
    f = cell(params, PROMPTS)
    k, v, q = (torch.as_tensor(PROMPTS[:, i]) for i in range(3))
    return (v * f).mean(), (q * k * v * f).mean()


def projections2(params):
    """Two-source probe at p = 0.5 (uniform 16 tuples): C = E[X F]/2, D = E[Z F]/2."""
    k, q, v1, v2 = (torch.as_tensor(PROMPTS2[:, i]) for i in range(4))
    F = two_source(params, PROMPTS2)
    return (F * (v1 + v2)).mean() / 2, (F * q * k * (v1 - v2)).mean() / 2


def margins2(params):
    """Mean label margin y F on agreeing and on conflicting tuples, and the conflicting-value accuracy."""
    with torch.no_grad():
        F = two_source(params, PROMPTS2).numpy()
    y = target2(PROMPTS2)
    agree = PROMPTS2[:, 2] == PROMPTS2[:, 3]
    return dict(agree_margin=(y * F)[agree].mean(), conflict_margin=(y * F)[~agree].mean(),
                conflict_acc=(np.sign(F) == y)[~agree].mean())


# ------------------------------------------------------------------ parameters: torch <-> repo theta <-> factors
def to_torch(theta, shared=True):
    net = SHARED if shared else CONTROL
    return tuple(torch.tensor(c.copy(), requires_grad=True) for c in net.unpack(np.asarray(theta, float)))


def to_theta(params):
    return np.concatenate([p.detach().numpy().ravel() for p in params])


def aligned_theta(a, r, b, shared=True):
    """Dense parameters of an aligned state: u = a g (or U[m] = a_m g), R = diag(r), B = diag(b)."""
    a = np.atleast_1d(np.asarray(a, float))
    U = a[0] * G if shared else np.outer(a if a.size == 2 else np.repeat(a, 2), G)
    return np.concatenate([U.ravel(), np.diag(r).ravel(), np.diag(b).ravel()])


def factors_of(theta, shared=True):
    """Factor state y = (a, r_C, r_D, b_C, b_D) or (a_C, a_D, r_C, r_D, b_C, b_D) from aligned dense parameters."""
    U, R, B = (SHARED if shared else CONTROL).unpack(np.asarray(theta, float))
    a = [U[0]] if shared else [U[0, 0], U[1, 0]]
    return np.array(a + [R[0, 0], R[1, 1], B[0, 0], B[1, 1]])


def theta_of(y, shared=True):
    na = 1 if shared else 2
    return aligned_theta(y[:na], y[na:na + 2], y[na + 2:], shared)


def unshare(theta):
    """Clone the shared u into both rows of the unshared value encoder: identical predictions, independent paths."""
    u, R, B = SHARED.unpack(np.asarray(theta, float))
    return np.concatenate([np.outer([1, 1], u).ravel(), R.ravel(), B.ravel()])


def clone(theta, gamma):
    """u' = gamma u, R' = R/sqrt(gamma), B' = B/sqrt(gamma): every prediction unchanged (Section 6)."""
    u, R, B = SHARED.unpack(np.asarray(theta, float))
    return np.concatenate([gamma * u, (R / np.sqrt(gamma)).ravel(), (B / np.sqrt(gamma)).ravel()])


# ------------------------------------------------------------------ factor flows
def coeffs(y, shared=True):
    if shared:
        a, rC, rD, bC, bD = y
        return np.array([a * rC * bC, a * rD * bD])
    aC, aD, rC, rD, bC, bD = y
    return np.array([aC * rC * bC, aD * rD * bD])


def factor_rhs(y, s=S_TEACHER, w=(1.0, 1.0), arm='shared'):
    """Time derivative of the factor state for arm in {'shared', 'blocked', 'unshared'}."""
    shared = arm != 'unshared'
    e = np.asarray(w) * (np.asarray(s) - coeffs(y, shared))
    if shared:
        a, rC, rD, bC, bD = y
        da = (0.0 if arm == 'blocked' else rC * bC * e[0]) + rD * bD * e[1]
        return np.array([da, a * bC * e[0], a * bD * e[1], a * rC * e[0], a * rD * e[1]])
    aC, aD, rC, rD, bC, bD = y
    return np.array([rC * bC * e[0], rD * bD * e[1], aC * bC * e[0], aD * bD * e[1], aC * rC * e[0], aD * rD * e[1]])


TOL = dict(method='DOP853', rtol=1e-12, atol=1e-14, max_step=0.5)


def solve_factors(y0, t_end, s=S_TEACHER, w=(1.0, 1.0), arm='shared', t0=0.0, thresholds=None):
    """Dense-output factor flow with exact event times for the first upward crossings C = thr_C, D = thr_D
    (default thresholds = s / 2, half the requested teacher's strengths) and the local maxima of
    Delta_- = 2(C - D) (zeros of d(C - D)/dt crossed downward).
    (Correction, follow-up audit 2026-12-06: the event was hard-coded to 0.25, which is s / 2 only for the default
    teacher s = (0.5, 0.5); every saved forecast used that teacher, so none changes.)"""
    shared = arm != 'unshared'
    thr = np.asarray(s, float) / 2 if thresholds is None else np.broadcast_to(np.asarray(thresholds, float), (2,))

    def ev(i):
        f = lambda t, y: coeffs(y, shared)[i] - thr[i]
        f.direction = 1
        return f

    def dm_rate(t, y):
        # d(C - D)/dt = grad(C - D) . ydot, computed by a centered difference of exact polynomials along ydot.
        yd = factor_rhs(y, s, w, arm)
        h = 1e-7 / max(np.abs(yd).max(), 1e-300)
        cp, cm = coeffs(y + h * yd, shared), coeffs(y - h * yd, shared)
        return ((cp[0] - cp[1]) - (cm[0] - cm[1])) / (2 * h)
    dm_rate.direction = -1
    return solve_ivp(lambda t, y: factor_rhs(y, s, w, arm), (t0, t_end), np.asarray(y0, float), dense_output=True,
                     events=[ev(0), ev(1), dm_rate], **TOL)


def first_up(sol, i):
    """First upward crossing time of event i (0: C = thr_C, 1: D = thr_D; s / 2 = 0.25 for the default teacher), or nan
    if never within the horizon."""
    te = sol.t_events[i]
    return float(te[0]) if len(te) else float('nan')


def peak_dm(sol):
    """Largest local maximum of Delta_- along the solution (time, value), from the dense interpolant's events."""
    shared = len(sol.y) == 5
    best = (float('nan'), -np.inf)
    for t, y in zip(sol.t_events[2], sol.y_events[2]):
        c = coeffs(y, shared)
        if 2 * (c[0] - c[1]) > best[1]:
            best = (float(t), float(2 * (c[0] - c[1])))
    return best


def curves(sol, t, shared=True):
    """C, D at times t from the dense interpolant."""
    Y = sol.sol(t)
    return np.array([coeffs(Y[:, i], shared) for i in range(Y.shape[1])]).T


# ------------------------------------------------------------------ initial states used by the brief
def exp2_init(symmetric=False):
    """Experiment 2: r_C = b_C = 0.05, r_D = b_D = 0.001, a = sqrt(0.05^2 + 0.001^2) (zero balance constants).
    The symmetric arm gives all four private factors sqrt((0.05^2 + 0.001^2)/2), preserving a."""
    a = np.hypot(0.05, 0.001)
    r = np.full(2, a / np.sqrt(2)) if symmetric else np.array([0.05, 0.001])
    return np.concatenate([[a], r, r])


def checkpoint_init(d, sC=0.5):
    """Section 6 balanced checkpoint with C = s_C and D = d."""
    a = (sC + d) ** (1 / 3)
    r = np.sqrt(np.array([sC, d]) / a)
    return np.concatenate([[a], r, r])


def clone_factors(y, gamma):
    return np.concatenate([[gamma * y[0]], y[1:] / np.sqrt(gamma)])


def clone_slope(d, gamma, sC=0.5, sD=0.5):
    """Exact initial d log I/dt of a clone (Section 6): (s_D - d)[d/(gamma^2 a^2) + 2 gamma a]."""
    a = (sC + d) ** (1 / 3)
    return (sD - d) * (d / (gamma ** 2 * a ** 2) + 2 * gamma * a)
