"""Experiment 1 and the correctness checks the later experiments rely on.
Usage: python -m studies.induction_dynamics.checks [--out DIR]
(writes DIR/checks.json, default followup/results/toy/; the first round's results/checks.json stays as published;
exits 1 if any check fails)

Only asserted comparisons (check()) are counted in n_checks. Values recorded for information are in `diagnostics`.
(Correction, follow-up audit 2026-12-06: the first version counted the diagnostics e1_asym_C and e1_asym_D, so its
"59 checks" were 57 asserted comparisons.)

Each check targets an error that would corrupt a forecast-versus-training comparison: a wrong contraction or
flattening (raw prompts vs the repo's einsum network), a wrong gradient (finite differences), a wrong readout
(teacher, zero predictor, both swap orientations and query signs, the alternative value basis), a factor flow that
is not the parameter flow (dense repo flow vs factor ODE, per arm), and the identities Experiments 3-5 use.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from ctn import io
from studies.shared_feature.model import CONTROL, SHARED, TARGET

from . import model as m

HERE = Path(__file__).parent
_ap = argparse.ArgumentParser()
_ap.add_argument('--out', default=str(HERE / 'followup' / 'results' / 'toy'))
OUT = Path(_ap.parse_args().out)
s = m.S_TEACHER
T = TARGET(s)
out, diagnostics, fails = {}, {}, []


def check(name, value, tol):
    out[name] = float(value)
    if not abs(value) <= tol:
        fails.append(f'{name} = {value:.3g} > {tol:g}')


def raw_grad(params, loss_fn):
    for p in params:
        p.grad = None
    loss_fn(params).backward()
    return np.concatenate([p.grad.numpy().ravel() for p in params])


# ------------------------------------------------------------------ 1-2. raw prompts vs the repo network
for name, net, shared in [('shared', SHARED, True), ('unshared', CONTROL, False)]:
    errs = dict(loss=0.0, grad=0.0, C=0.0, D=0.0, proj=0.0, pack=0.0, fd=0.0)
    for seed in range(5):
        th = net.random(0.7, np.random.default_rng(seed))
        errs['pack'] = max(errs['pack'], np.abs(net.pack(net.unpack(th)) - th).max())
        P = m.to_torch(th, shared)
        errs['pack'] = max(errs['pack'], np.abs(m.to_theta(P) - th).max())
        loss = m.half_mse(P).item()
        g = raw_grad(P, m.half_mse)
        errs['loss'] = max(errs['loss'], abs(loss - net.loss(th, T)))
        errs['grad'] = max(errs['grad'], np.abs(g - net.grad(th, T)).max())
        r, c = m.readout(P), net.coeffs(th)
        errs['C'] = max(errs['C'], abs(r['C'] - c[0]))
        errs['D'] = max(errs['D'], abs(r['D'] - c[1]))
        pc, pd = m.projections(P)
        errs['proj'] = max(errs['proj'], abs(pc.item() - r['C']), abs(pd.item() - r['D']))
        # Independent finite-difference gradient of the raw scalar loss (step 1e-5, central).
        h, fd = 1e-5, np.zeros(th.size)
        for i in range(th.size):
            e = np.zeros(th.size)
            e[i] = h
            fd[i] = (m.half_mse(m.to_torch(th + e, shared)).item() - m.half_mse(m.to_torch(th - e, shared)).item()) / (2 * h)
        errs['fd'] = max(errs['fd'], np.abs(fd - g).max())
    for k, v in errs.items():
        check(f'e1_{name}_max_abs_{k}' + ('_vs_autograd' if k == 'fd' else ''), v, 1e-8 if k == 'fd' else 1e-10)

# ------------------------------------------------------------------ 3. teacher, zero predictor, truth table
teacher = m.to_torch(m.aligned_theta(1.0, [1.0, 1.0], s))  # u = g, R = I, B = S, so T = g x S
zero = m.to_torch(np.zeros(10))
with torch.no_grad():
    ft, f0 = m.cell(teacher, m.PROMPTS).numpy(), m.cell(zero, m.PROMPTS).numpy()
y = m.target(m.PROMPTS)
check('e1_teacher_output_minus_label', np.abs(ft - y).max(), 1e-14)
rt, r0 = m.readout(teacher), m.readout(zero)
check('e1_teacher_I_minus_2', rt['I'] - 2, 1e-14)
check('e1_teacher_Dminus', rt['Dm'], 1e-14)
check('e1_zero_I', r0['I'], 0)
truth = [dict(k=int(k), v=int(v), q=int(q), label=float(yy), teacher=float(a), zero=float(b))
         for (k, v, q), yy, a, b in zip(m.PROMPTS, y, ft, f0)]

# Both swap orientations and both query signs: every per-q swap difference of the teacher is 2 on a match and 0
# on a mismatch, and swapping in the opposite order flips the sign.
per_q = {}
with torch.no_grad():
    for g in (1, -1):
        for q in (-1, 1):
            Pp, Pm = np.array([[g * q, 1, q]], float), np.array([[g * q, -1, q]], float)
            fwd = (m.cell(teacher, Pp) - m.cell(teacher, Pm)).item()
            rev = (m.cell(teacher, Pm) - m.cell(teacher, Pp)).item()
            per_q[f'g{g:+d}_q{q:+d}'] = fwd
            check(f'e1_teacher_swap_g{g:+d}_q{q:+d}', fwd - (2 if g == 1 else 0), 1e-14)
            check(f'e1_teacher_swap_reverse_g{g:+d}_q{q:+d}', fwd + rev, 0)

# Asymmetric aligned state: C, D distinct and read back from outputs.
y_asym = np.array([0.9, 0.6, 0.3, 0.6, 0.3])
P = m.to_torch(m.theta_of(y_asym))
ra = m.readout(P)
cC, cD = m.coeffs(y_asym)
check('e1_asym_C_readout_error', ra['C'] - cC, 1e-14)
check('e1_asym_D_readout_error', ra['D'] - cD, 1e-14)
check('e1_asym_Dplus_is_2(C+D)', ra['Dp'] - 2 * (cC + cD), 1e-14)
check('e1_asym_Dminus_is_2(C-D)', ra['Dm'] - 2 * (cC - cD), 1e-14)
diagnostics['e1_asym_C'], diagnostics['e1_asym_D'] = ra['C'], ra['D']

# Key-blind copier f = v (follow-up audit item 4): u = g, R = B = diag(1, 0), so x_q^T R B x_k = 1 and f = v for
# every prompt. It copies with full strength and no key dependence: C = 1, D = 0, Delta_+ = Delta_- = 2, I = 0.
blind = m.to_torch(m.aligned_theta(1.0, [1.0, 0.0], [1.0, 0.0]))
with torch.no_grad():
    check('e1_keyblind_output_minus_v', np.abs(m.cell(blind, m.PROMPTS).numpy() - m.PROMPTS[:, 1]).max(), 0)
rb = m.readout(blind)
check('e1_keyblind_C_minus_1', rb['C'] - 1, 1e-15)
check('e1_keyblind_D', rb['D'], 1e-15)
check('e1_keyblind_Dplus_minus_2', rb['Dp'] - 2, 1e-15)
check('e1_keyblind_Dminus_minus_2', rb['Dm'] - 2, 1e-15)
check('e1_keyblind_I', rb['I'], 1e-15)
# Its two-source analogue F = v1 + v2: margin 2 on agreeing tuples, 0 on conflicting ones (so conflicting-value
# accuracy 0), and the p = 0.5 probe gives C = 1, D = 0.
with torch.no_grad():
    F = m.two_source(blind, m.PROMPTS2).numpy()
check('e1_keyblind2_output_minus_v1_plus_v2', np.abs(F - m.PROMPTS2[:, 2] - m.PROMPTS2[:, 3]).max(), 0)
mb = m.margins2(blind)
check('e1_keyblind2_agree_margin_minus_2', mb['agree_margin'] - 2, 1e-15)
check('e1_keyblind2_conflict_margin', mb['conflict_margin'], 1e-15)
check('e1_keyblind2_conflict_acc', mb['conflict_acc'], 0)
c2b = [x.item() for x in m.projections2(blind)]
check('e1_keyblind2_C_minus_1', c2b[0] - 1, 1e-15)
check('e1_keyblind2_D', c2b[1], 1e-15)
# Alternative value basis x_v = (1, v): swapping u's value coordinate (and the teacher's) gives identical outputs.
with torch.no_grad():
    u, R, B = P
    k, v, q = (torch.as_tensor(m.PROMPTS[:, i]) for i in range(3))
    xv_alt = torch.stack([torch.ones_like(v), v], 1)
    _, xk, xq = m.embed(m.PROMPTS)
    f_alt = (xv_alt @ u.flip(0)) * (xq * (xk @ B.T @ R.T)).sum(1)
    check('e1_alt_value_basis_output_diff', (f_alt - m.cell(P, m.PROMPTS)).abs().max().item(), 1e-15)

# ------------------------------------------------------------------ factor flow = parameter flow, per arm
E_C = np.zeros((2, 2, 2))
E_C[0, 0, 0] = 1.0  # one-hot of C in T, so pull_back(theta, E_C) = grad C


def dense_rhs(arm):
    if arm == 'unshared':
        return lambda th: -CONTROL.grad(th, T)
    def f(th):
        g = -SHARED.grad(th, T)
        if arm == 'blocked':  # u's update minus e_C grad_u C
            eC = s[0] - SHARED.coeffs(th)[0]
            g[:2] -= eC * SHARED.pull_back(th, E_C)[:2]
        return g
    return f


y0 = m.exp2_init()
tt = np.linspace(0, 120, 241)
for arm in ['shared', 'blocked', 'unshared']:
    shared = arm != 'unshared'
    yy = y0 if shared else np.concatenate([[y0[0]], y0])
    th0 = m.theta_of(yy, shared)
    sol_f = m.solve_factors(yy, 120, arm=arm)
    from scipy.integrate import solve_ivp
    sol_d = solve_ivp(lambda t, x: dense_rhs(arm)(x), (0, 120), th0, dense_output=True, **m.TOL)
    net = SHARED if shared else CONTROL
    cd = net.coeffs(sol_d.sol(tt))
    check(f'factor_vs_dense_flow_{arm}_max_abs_coeff', np.abs(m.curves(sol_f, tt, shared) - cd).max(), 1e-9)
    # The aligned sector is closed: off-diagonal entries stay exactly zero along the dense flow.
    U, R, B = net.unpack(sol_d.y[:, -1])
    check(f'dense_flow_{arm}_offsector', max(np.abs(U[..., 1]).max(), abs(R[0, 1]), abs(R[1, 0]), abs(B[0, 1]), abs(B[1, 0])), 0)

# Blocked raw update at a checkpoint equals the factor equation da = r_D b_D e_D.
yc = m.solve_factors(y0, 40, arm='shared').y[:, -1]
P = m.to_torch(m.theta_of(yc))
g = raw_grad(P, m.half_mse)  # loss gradient
C, _ = m.projections(P)
gC = torch.autograd.grad(C, P[0])[0].numpy()
gu_blocked = g[:2] + (s[0] - C.item()) * gC  # add e_C grad_u C to u.grad
a, rC, rD, bC, bD = yc
eD = s[1] - a * rD * bD
check('blocked_raw_u_update_vs_factor', np.abs(-gu_blocked - np.array([rD * bD * eD, 0.0])).max(), 1e-14)

# ------------------------------------------------------------------ identities for Experiments 3-5
# Clones: identical outputs on all eight prompts.
th = m.theta_of(m.checkpoint_init(1e-4))
with torch.no_grad():
    f1 = m.cell(m.to_torch(th), m.PROMPTS)
    check('clone_output_diff', max((m.cell(m.to_torch(m.clone(th, gm)), m.PROMPTS) - f1).abs().max().item()
                                   for gm in (0.5, 2.0)), 1e-15)

# Gradient dot products: shared 4<grad D, grad C> = 4 M00 M11 for dense weights, all of it through u; unshared 0.
for seed in range(3):
    th = SHARED.random(0.7, np.random.default_rng(10 + seed))
    P = m.to_torch(th)
    C, D = m.projections(P)
    gC = torch.autograd.grad(C, P, retain_graph=True)
    gD = torch.autograd.grad(D, P)
    _, R, B = SHARED.unpack(th)
    M = R @ B
    dot_u = (gC[0] * gD[0]).sum().item()
    dot_RB = sum((a * b).sum().item() for a, b in zip(gC[1:], gD[1:]))
    check(f'dot_u_vs_M00M11_seed{seed}', dot_u - M[0, 0] * M[1, 1], 1e-14)
    check(f'dot_RB_zero_seed{seed}', dot_RB, 1e-15)
    P = m.to_torch(m.unshare(th), shared=False)
    C, D = m.projections(P)
    gC, gD = torch.autograd.grad(C, P, retain_graph=True), torch.autograd.grad(D, P)
    check(f'dot_unshared_zero_seed{seed}', sum((a * b).sum().item() for a, b in zip(gC, gD)), 1e-15)

# Two sources with a tied cell: the p = 0.5 probe recovers the single-source C, D for any dense weights; on aligned
# states the p-weighted loss is 2p e_C^2 + 2(1-p) e_D^2 and its gradient is the single-source one with the
# residuals reweighted by (4p, 4(1-p)), which is what the weighted factor flow assumes.
for seed in range(3):
    th = SHARED.random(0.7, np.random.default_rng(20 + seed))
    P = m.to_torch(th)
    c2 = [x.item() for x in m.projections2(P)]
    c1 = SHARED.coeffs(th)
    check(f'two_source_probe_vs_single_seed{seed}', np.abs(np.array(c2) - c1).max(), 1e-14)
for p in (0.2, 0.5, 0.8):
    y_ = np.array([0.4, 0.3, 0.2, 0.5, 0.1])
    P = m.to_torch(m.theta_of(y_))
    eC, eD = s - m.coeffs(y_)
    check(f'two_source_loss_p{p}', m.half_mse2(P, m.weights2(p)).item() - (2 * p * eC ** 2 + 2 * (1 - p) * eD ** 2), 1e-15)
    g2 = raw_grad(P, lambda Q: m.half_mse2(Q, m.weights2(p)))
    ydot = m.factor_rhs(y_, w=(4 * p, 4 * (1 - p)))
    check(f'two_source_grad_vs_weighted_factor_p{p}', np.abs(-g2 - m.theta_of(ydot)).max(), 1e-14)

n_checks = len(out)
for k, v in out.items():
    print(f'{k:52s} {v:.3g}')
print(f'{n_checks} asserted comparisons, {len(fails)} failed; diagnostics (not counted): {diagnostics}')
io.save_json(OUT / 'checks.json', dict(checks=out, n_checks=n_checks, n_failed=len(fails), failed=fails,
                                       diagnostics=diagnostics, truth_table=truth, per_q_swap=per_q,
                                       teacher_readout=rt, zero_readout=r0, keyblind_readout=rb,
                                       keyblind_two_source=dict(mb, C=c2b[0], D=c2b[1])))
if fails:
    print('FAILED:', *fails, sep='\n  ')
    sys.exit(1)
print('all checks passed')
