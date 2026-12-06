"""Stage 1: the TTN-to-attention bridge on the exact sixteen two-source prompts (followup/BRIEF.md section 3).

Usage (from the repository root):
    python -m studies.induction_attention.bridge checks     # gradient and output checks; must pass first
    python -m studies.induction_attention.bridge forecast   # ODE forecasts -> results/bridge/forecast.json
    python -m studies.induction_attention.bridge train      # raw-prompt GD at two steps -> results/bridge/gd.json

Task. A prompt is (k, q, v1, v2) in {-1, +1}^4, all sixteen uniform. The raw token sequence is

    position:  0   1    2    3    4
    token:     k   v1   -k   v2   q

so the source at value position 1 has key k and the source at position 3 has key -k; exactly one key matches q and
the label is the matching value, y = X/2 + Z/2 with X = v1 + v2 and Z = qk(v1 - v2). For any model whose output is
F = C X + D Z, the half-MSE is (1/2) E[(F - y)^2] = e_C^2 + e_D^2 with e = (0.5, 0.5) - (C, D), because
E[X^2] = E[Z^2] = 2 and XZ = 0 on every prompt. C = E[X F]/2 and D = E[Z F]/2 are read from outputs.

Three models, all with C(0) = 0.5 and D(0) = D_0, hence identical outputs on all sixteen prompts at t = 0:

  ttn       the three-core cell f(k, v, q) = (u . x_v) x_q^T R B x_k of studies/induction_dynamics, tied across the
            two sources and summed. Balanced checkpoint (BRIEF Section 6): a = (0.5 + D_0)^(1/3), r_m = b_m.
  head_qk   a shifted-key softmax head. The query is the token at position 4; each value position j in {1, 3}
            is scored by its preceding token, s_j = beta q x_{j-1}, with beta = w_Q w_K; the output is
            F = a sum_j softmax_j(s) x_j. On these prompts F = (a/2) X + (a/2) tanh(beta) Z, so C = a/2 and
            D = (a/2) tanh(beta). Initialization: a = 1, w_Q = w_K = sqrt(beta_0), beta_0 = artanh(2 D_0).
  head_beta the same head with beta itself trained (a, beta), beta(0) = beta_0 exactly.

Small-seed limits (followup BRIEF section 4: for D ~ g u w with balanced small factors, lambda = 4 s_D g):
ttn g = a* = 0.5^(1/3), lambda = 1.5874; head_qk g = a/2 = 1/2, lambda = 1; head_beta has D linear in beta and
dD/dt -> a^2 s_D / 2 = 1/4 at D -> 0, so T is linear in D_0. Hence T(D_0/10) - T(D_0) -> log(10)/lambda =
1.45054, 2.30259 and 0 in gradient-flow units.

Thresholds. The seeded early-onset threshold is D* = 0.05. The toy half-strength threshold D = 0.25 is reported
separately and is not used for the decade differences.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp

from ctn import io
from studies.induction_dynamics import model as tm

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

HERE = Path(__file__).parent
OUT = HERE / 'results' / 'bridge'
S = np.array([0.5, 0.5])
D_STAR, D_HALF = 0.05, 0.25
D0S = [10.0 ** -e for e in range(2, 10)]  # 1e-2 ... 1e-9: decade pairs (D0/10, D0) for D0 = 1e-2 ... 1e-8
ETAS = [0.01, 0.005]
HORIZON = 60.0
MODELS = ['ttn', 'head_qk', 'head_beta']
LIMITS = dict(ttn=1.45054, head_qk=2.30259, head_beta=0.0)
P2 = tm.PROMPTS2  # columns k, q, v1, v2
Y2 = torch.as_tensor(tm.target2(P2))
CONV = dict(prompts='16 uniform (k, q, v1, v2); sequence (k, v1, -k, v2, q)', loss='half-MSE, uniform weights',
            teacher_s=[0.5, 0.5], time='gradient-flow time t = eta * steps', D_star=D_STAR, D_half=D_HALF,
            readout='C = E[X F]/2, D = E[Z F]/2, X = v1 + v2, Z = qk(v1 - v2)',
            crossing='first upward crossing; GD reported as first sampled step (t = eta n) and linear interpolation',
            solver=dict(method='DOP853', rtol=1e-12, atol=1e-14, max_step=0.05))


# ------------------------------------------------------------------ raw-prompt models
def sequences(P=P2):
    k, q, v1, v2 = (torch.as_tensor(P[:, i]) for i in range(4))
    return torch.stack([k, v1, -k, v2, q], 1)


SEQ = sequences()


def head_out(a, beta, seq=SEQ):
    """F = a sum_{j in {1,3}} softmax_j(beta q x_{j-1}) x_j: the query reads values scored by their predecessors."""
    vpos = [1, 3]
    scores = torch.stack([beta * seq[:, 4] * seq[:, j - 1] for j in vpos], 1)
    return a * (torch.softmax(scores, 1) * seq[:, vpos]).sum(1)


def output(name, P):
    if name == 'ttn':
        return tm.two_source(P, P2)
    if name == 'head_qk':
        a, wq, wk = P
        return head_out(a, wq * wk)
    a, beta = P
    return head_out(a, beta)


def loss(name, P):
    return 0.5 * ((output(name, P) - Y2) ** 2).mean()


def proj(F):
    k, q, v1, v2 = (torch.as_tensor(P2[:, i]) for i in range(4))
    return (F * (v1 + v2)).mean() / 2, (F * q * k * (v1 - v2)).mean() / 2


def CD(name, P):
    with torch.no_grad():
        c, d = proj(output(name, P))
    return c.item(), d.item()


# ------------------------------------------------------------------ initial states (factor coordinates)
def init_state(name, d0):
    """ttn: (a, r_C, r_D, b_C, b_D); head_qk: (a, w_Q, w_K); head_beta: (a, beta)."""
    if name == 'ttn':
        return tm.checkpoint_init(d0)
    b0 = np.arctanh(2 * d0)
    return np.array([1.0, np.sqrt(b0), np.sqrt(b0)]) if name == 'head_qk' else np.array([1.0, b0])


def to_params(name, y):
    if name == 'ttn':
        return tm.to_torch(tm.theta_of(y))
    return tuple(torch.tensor(float(x), requires_grad=True) for x in y)


# ------------------------------------------------------------------ reduced flows (the forecast route)
def coeffs(name, y):
    if name == 'ttn':
        return tm.coeffs(y)
    a = y[0]
    beta = y[1] * y[2] if name == 'head_qk' else y[1]
    return np.array([a / 2, a / 2 * np.tanh(beta)])


def rhs(name, y):
    """-grad of L = e_C^2 + e_D^2 in factor coordinates. For the TTN this is the induction_dynamics factor flow with
    residual weights (2, 2) (two sources, p = 0.5). For the heads, dC/da = 1/2, dD/da = tanh(beta)/2,
    dD/dbeta = (a/2) sech^2(beta)."""
    if name == 'ttn':
        return tm.factor_rhs(y, S, w=(2.0, 2.0))
    e = S - coeffs(name, y)
    a = y[0]
    beta = y[1] * y[2] if name == 'head_qk' else y[1]
    da = e[0] + e[1] * np.tanh(beta)
    dbeta = a * e[1] / np.cosh(beta) ** 2  # -dL/dbeta
    if name == 'head_qk':
        return np.array([da, dbeta * y[2], dbeta * y[1]])
    return np.array([da, dbeta])


def solve(name, y0, t_end=HORIZON):
    def ev(thr):
        f = lambda t, y: coeffs(name, y)[1] - thr
        f.direction = 1
        return f
    sol = solve_ivp(lambda t, y: rhs(name, y), (0, t_end), np.asarray(y0, float), dense_output=True,
                    events=[ev(D_STAR), ev(D_HALF)], method='DOP853', rtol=1e-12, atol=1e-14, max_step=0.05)
    first = lambda i: float(sol.t_events[i][0]) if len(sol.t_events[i]) else float('nan')
    return sol, first(0), first(1)


def decade_table(times):
    """T(D0/10) - T(D0) for consecutive decades; times[i] belongs to D0S[i]."""
    return {f'{D0S[i]:g}': times[i + 1] - times[i] for i in range(len(D0S) - 1)}


def local_rate(name, d0):
    """Exact initial d log D/dt = (grad D . ydot)/D from the reduced flow; grad D . ydot by a complex step."""
    y = init_state(name, d0)
    h = 1e-30
    return coeffs(name, y + 1j * h * rhs(name, y))[1].imag / h / coeffs(name, y)[1]


# ------------------------------------------------------------------ commands
def checks():
    """Raw-prompt gradients against the reduced flow and central finite differences; matched outputs at t = 0;
    F = C X + D Z exactly; the label decomposition. A failure raises."""
    rng = np.random.default_rng(0)
    worst = {}
    X = torch.as_tensor(P2[:, 2] + P2[:, 3])
    Z = torch.as_tensor(P2[:, 1] * P2[:, 0] * (P2[:, 2] - P2[:, 3]))
    assert torch.allclose(Y2, X / 2 + Z / 2) and float((X * Z).abs().max()) == 0
    for name in MODELS:
        errs = []
        states = [init_state(name, d) for d in (1e-2, 1e-6)]
        if name == 'ttn':  # dense random parameters for the raw-vs-autograd check; aligned states for the flow
            dense = [np.concatenate([rng.normal(0, .7, 2), rng.normal(0, .7, 8)]) for _ in range(3)]
        else:
            states += [rng.uniform(0.2, 1.5, len(states[0])) for _ in range(3)]
            dense = []
        for y in states:
            P = to_params(name, y)
            g = torch.autograd.grad(loss(name, P), P)
            g = np.concatenate([x.detach().numpy().ravel() for x in g])
            if name == 'ttn':
                # factor-coordinate gradient = chain rule through theta_of: entries u0, R00, R11, B00, B11
                g = g[[0, 2, 5, 6, 9]]
            errs.append(np.abs(-g - rhs(name, y)).max())
            F = output(name, P).detach()
            c, d = coeffs(name, y)
            Xt = torch.as_tensor(P2[:, 2] + P2[:, 3])
            errs.append(float((F - (c * Xt + d * Z)).abs().max()))
            errs.append(abs(0.5 * float(((F - Y2) ** 2).mean()) - ((S - [c, d]) ** 2).sum()))
        for th in dense:  # finite differences of the raw loss for dense TTN parameters
            P = tm.to_torch(th)
            g = np.concatenate([x.ravel().numpy() for x in torch.autograd.grad(loss(name, P), P)])
            for i in range(len(th)):
                e = np.zeros_like(th); e[i] = 1e-6
                fd = (loss(name, tm.to_torch(th + e)).item() - loss(name, tm.to_torch(th - e)).item()) / 2e-6
                errs.append(abs(fd - g[i]) / 10)  # FD truncation/rounding ~1e-10; scaled into the 1e-10 test
        if name != 'ttn':
            y = states[-1]
            P = to_params(name, y)
            g = np.array([x.item() for x in torch.autograd.grad(loss(name, P), P)])
            for i in range(len(y)):
                e = np.zeros_like(y); e[i] = 1e-6
                fd = (loss(name, to_params(name, y + e)).item() - loss(name, to_params(name, y - e)).item()) / 2e-6
                errs.append(abs(fd - g[i]) / 10)
        worst[name] = float(max(errs))
    for d0 in (1e-2, 1e-6):  # matched outputs on all sixteen prompts at t = 0
        outs = [output(nm, to_params(nm, init_state(nm, d0))).detach().numpy() for nm in MODELS]
        cd = [CD(nm, to_params(nm, init_state(nm, d0))) for nm in MODELS]
        worst[f'matched_outputs_d{d0:g}'] = float(max(np.abs(o - outs[0]).max() for o in outs))
        worst[f'C0_D0_err_d{d0:g}'] = float(max(abs(c - 0.5) + abs(d - d0) / d0 for c, d in cd))
    print(worst)
    bad = {k: v for k, v in worst.items() if not v < 1e-10}
    assert not bad, bad
    io.save_json(OUT / 'checks.json', dict(max_abs_error=worst, tolerance=1e-10, conventions=CONV))
    print('checks passed')


def forecast():
    rec = dict(conventions=CONV, D0=D0S, limits_brief=LIMITS, models={})
    for name in MODELS:
        tstar, thalf, rates = [], [], []
        for d0 in D0S:
            _, t1, t2 = solve(name, init_state(name, d0))
            tstar.append(t1); thalf.append(t2); rates.append(local_rate(name, d0))
        rec['models'][name] = dict(T_Dstar=tstar, T_Dhalf=thalf, initial_dlogD_dt=rates,
                                   decade_diff_Dstar=decade_table(tstar), decade_diff_Dhalf=decade_table(thalf),
                                   init_states={f'{d:g}': init_state(name, d).tolist() for d in D0S})
        print(name, decade_table(tstar))
    io.save_json(OUT / 'forecast.json', rec)


def gd_run(name, d0, eta, t_end=HORIZON):
    """Plain GD on the raw-prompt loss; C, D after every step; stops a little after D passes D_HALF."""
    P = to_params(name, init_state(name, d0))
    t, C, D = [0.0], *[[x] for x in CD(name, P)]
    n = 0
    while n * eta < t_end - 1e-12 and D[-1] < 0.3:
        g = torch.autograd.grad(loss(name, P), P)
        with torch.no_grad():
            for p, gi in zip(P, g):
                p -= eta * gi
        n += 1
        c, d = CD(name, P)
        t.append(n * eta); C.append(c); D.append(d)
    return np.array(t), np.array(C), np.array(D)


def cross(t, x, thr):
    i = int(np.argmax(x >= thr))
    if x[i] < thr:
        return dict(first_sampled=float('nan'), interp=float('nan'))
    ti = t[i] if i == 0 else t[i - 1] + (thr - x[i - 1]) / (x[i] - x[i - 1]) * (t[i] - t[i - 1])
    return dict(first_sampled=float(t[i]), interp=float(ti))


def train():
    rec = dict(conventions=CONV, D0=D0S, etas=ETAS, runs={})
    arrays = {}
    for name in MODELS:
        for eta in ETAS:
            star, half = [], []
            for d0 in D0S:
                t, C, D = gd_run(name, d0, eta)
                star.append(cross(t, D, D_STAR)); half.append(cross(t, D, D_HALF))
                stride = max(1, int(round(0.05 / eta)))
                arrays[f'{name}_eta{eta}_d{d0:g}_C'] = C[::stride]
                arrays[f'{name}_eta{eta}_d{d0:g}_D'] = D[::stride]
            ti = [s['interp'] for s in star]
            tf = [s['first_sampled'] for s in star]
            rec['runs'][f'{name}_eta{eta}'] = dict(
                model=name, eta=eta, T_Dstar=star, T_Dhalf=half, decade_diff_Dstar_interp=decade_table(ti),
                decade_diff_Dstar_first_sampled=decade_table(tf),
                decade_diff_Dhalf_interp=decade_table([s['interp'] for s in half]))
            print(name, eta, decade_table(ti), flush=True)
    io.save_json(OUT / 'gd.json', rec)
    np.savez_compressed(OUT / 'gd_curves.npz', **arrays)


def summary():
    """Forecast vs GD: absolute crossing times, decade differences, and the Richardson extrapolation
    2 T(eta/2) - T(eta), which removes the first-order Euler bias of GD."""
    fc, gd = io.load_json(OUT / 'forecast.json'), io.load_json(OUT / 'gd.json')
    rec = dict(conventions=CONV, D0=D0S, models={})
    for name in MODELS:
        f = fc['models'][name]
        g = {eta: gd['runs'][f'{name}_eta{eta}'] for eta in ETAS}
        ti = {eta: np.array([s['interp'] for s in g[eta]['T_Dstar']]) for eta in ETAS}
        th = {eta: np.array([s['interp'] for s in g[eta]['T_Dhalf']]) for eta in ETAS}
        rich = 2 * ti[ETAS[1]] - ti[ETAS[0]]
        dd = lambda x: x[1:] - x[:-1]  # T(D0/10) - T(D0), indexed by D0 = D0S[:-1]
        rec['models'][name] = dict(
            limit_brief=LIMITS[name], ode_decade_diff=dd(np.array(f['T_Dstar'])).tolist(),
            gd_decade_diff={str(eta): dd(ti[eta]).tolist() for eta in ETAS}, richardson_decade_diff=dd(rich).tolist(),
            ode_T_Dstar=f['T_Dstar'], gd_T_Dstar={str(eta): ti[eta].tolist() for eta in ETAS},
            max_abs_err_T_Dstar={str(eta): float(np.abs(ti[eta] - f['T_Dstar']).max()) for eta in ETAS},
            max_abs_err_T_Dstar_richardson=float(np.abs(rich - f['T_Dstar']).max()),
            ode_T_Dhalf=f['T_Dhalf'], gd_T_Dhalf={str(eta): th[eta].tolist() for eta in ETAS},
            max_abs_err_T_Dhalf={str(eta): float(np.abs(th[eta] - f['T_Dhalf']).max()) for eta in ETAS},
            smallest_D0_decade=dict(ode=dd(np.array(f['T_Dstar']))[-1], gd_eta_small=dd(ti[ETAS[1]])[-1],
                                    richardson=dd(rich)[-1], limit=LIMITS[name]))
        print(name, rec['models'][name]['smallest_D0_decade'], rec['models'][name]['max_abs_err_T_Dstar'],
              rec['models'][name]['max_abs_err_T_Dstar_richardson'])
    io.save_json(OUT / 'summary.json', rec)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    io.snapshot(OUT, HERE)
    for cmd in sys.argv[1:]:
        globals()[cmd]()
