"""Experiments 2-5 of BRIEF.md.

    python -m studies.induction_dynamics.experiments [--out DIR] [name ...]

With no names it runs the whole toy study end to end, in dependency order (f2 f3 f5 e2 f4 e3 e4 e5), into DIR
(default followup/results/toy/, with forecasts in DIR/forecasts/ and a source snapshot in DIR/source/). It never
writes the first round's results/, which stay as published; followup/compare_toy.py compares a run against them.
(Correction, follow-up audit 2026-12-06: the first version defaulted to f2 f3 f5 and wrote into results/forecasts/,
so a bare invocation could rewrite committed forecasts.) The full run takes about 10-20 minutes on one core.

Forecasts and training are separate functions writing separate files, and every forecast is committed before the
run it forecasts:
  f2 f3 f5   ODE forecasts from the initial weights      -> results/forecasts/e{2,3,5}.{json,npz}
  e2         raw-prompt GD, Experiment 2 (also saves the shared-run checkpoints Experiment 4 branches from)
  f4         block-response predictions from those checkpoint weights -> results/forecasts/e4.json
  e3 e4 e5   raw-prompt GD from the clones, the block pulses, and two-source GD -> results/e{3,4,5}.{json,npz}

Conventions for every record: teacher s = (0.5, 0.5); value basis x_v = (v, 1), x_k = (1, k), x_q = (1, q);
uniform prompts unless a p is given; time t = eta x steps for GD; ODE crossings are exact event times of the DOP853
dense interpolant (rtol 1e-12, atol 1e-14, max step 0.5); GD crossings are reported both as the first sampled step
with C >= 0.25 (or I >= 1), t = eta n, and linearly interpolated between the two straddling steps.
"""
from pathlib import Path

import numpy as np
import torch

from ctn import io
from ctn.measure import half_time
from studies.shared_feature.model import solve_reduced, reduced_c

from . import model as m

HERE = Path(__file__).parent
RESULTS = HERE / 'followup' / 'results' / 'toy'  # set from --out in __main__
FORECASTS = RESULTS / 'forecasts'
s = m.S_TEACHER
CONVENTIONS = dict(
    teacher_s=[0.5, 0.5], value_basis='x_v=(v,1), x_k=(1,k), x_q=(1,q); value in coordinate 0, g=(1,0)',
    solver=dict(method='DOP853', rtol=1e-12, atol=1e-14, max_step=0.5, crossings='exact event of dense output'),
    time='gradient-flow time; GD t = eta * steps',
    crossing='copy half-time: first upward crossing C = 0.25; induction half-time: first upward crossing I = 1 (D = 0.25)',
    gd_crossing='first_sampled: t = eta*n at the first step with value >= threshold; interp: linear between steps')
ARMS2 = ['shared', 'blocked', 'unshared', 'symmetric']
ETAS2 = [0.01, 0.005, 0.0025]
T2 = 250.0
CKPT_TIMES = [30, 38, 42, 47, 55]
D3, GAMMAS = [1e-4, 1e-6], [0.5, 1.0, 2.0]
T3, ETAS3 = 40.0, [0.005, 0.001]
P5, T_SWITCH, T5 = [0.2, 0.5, 0.8], 40.0, 150.0
STEPS_H = [1e-2, 1e-3, 1e-4]


def save(path, obj, **arrays):
    io.save_json(Path(path).with_suffix('.json'), obj)
    if arrays:
        np.savez_compressed(Path(path).with_suffix('.npz'), **arrays)


def arm_state(arm):
    """Factor state and arm for the ODE: Experiment 2's asymmetric init, cloned into U for the unshared control."""
    y0 = m.exp2_init(symmetric=arm == 'symmetric')
    if arm == 'unshared':
        return np.concatenate([[y0[0]], y0]), 'unshared'
    return y0, ('blocked' if arm == 'blocked' else 'shared')


# ================================================================== forecasts
def f2():
    grid = np.arange(0, T2 + 1e-9, 0.05)
    rec, arrays = dict(task='single source, 8 uniform prompts', conventions=CONVENTIONS, horizon=T2, arms={}), {}
    for arm in ARMS2:
        y0, kind = arm_state(arm)
        sol = m.solve_factors(y0, T2, arm=kind)
        t_pk, v_pk = m.peak_dm(sol)
        c = m.curves(sol, grid, kind != 'unshared')
        rec['arms'][arm] = dict(init_factors=y0.tolist(), ode_arm=kind, copy_half_time=m.first_up(sol, 0),
                                induction_half_time=m.first_up(sol, 1), peak_Dminus=v_pk, peak_Dminus_time=t_pk,
                                max_abs_Dminus_on_grid=float(np.abs(2 * (c[0] - c[1])).max()))
        arrays[f'{arm}_C'], arrays[f'{arm}_D'] = c
        if arm == 'shared':
            rec['shared_at_checkpoints'] = {str(t): dict(zip(['a', 'rC', 'rD', 'bC', 'bD'], sol.sol(t).tolist()))
                                            for t in CKPT_TIMES}
    rec['brief_table'] = dict(shared=[37.84444, 47.43825], blocked=[148.89164, 182.06664],
                              unshared=[37.84984, 182.06664], peak_Dminus=[0.9844104, 42.33868])
    save(FORECASTS / 'e2', rec, t=grid, **arrays)
    print({a: (r['copy_half_time'], r['induction_half_time']) for a, r in rec['arms'].items()})


def f3():
    grid = np.arange(0, T3 + 1e-9, 0.01)
    rec, arrays = dict(task='single source, 8 uniform prompts; resume from a cloned checkpoint',
                       conventions=CONVENTIONS, horizon=T3, clones=[]), {}
    for d in D3:
        base = m.checkpoint_init(d)
        # Behavioral baseline: the reduced (balanced-branch) flow from the current C, D only. It is the same for
        # every clone, so it issues the gamma = 1 forecast three times.
        red = solve_reduced(m.coeffs(base), s, t_max=T3, stop_loss=1e-30, max_step=0.05)
        tr, cr = reduced_c(red)
        t_behav = half_time(tr, cr[1], s[1])
        for gm in GAMMAS:
            y0 = m.clone_factors(base, gm)
            sol = m.solve_factors(y0, T3)
            c = m.curves(sol, grid)
            rec['clones'].append(dict(d=d, gamma=gm, init_factors=y0.tolist(), exact_initial_slope=m.clone_slope(d, gm),
                                      slope_limit_d0=2 * gm * s[0] ** (1 / 3) * s[1],
                                      ode_time_to_I1=m.first_up(sol, 1), behavioral_baseline_time_to_I1=t_behav))
            arrays[f'd{d:g}_g{gm:g}_I'] = 4 * c[1]
    rec['brief_table'] = {'1e-4': [[0.397115, 19.02813], [0.793674, 10.22209], [1.587209, 5.31547]],
                          '1e-6': [[0.396853, 30.63023], [0.793700, 16.02430], [1.587399, 8.21693]]}
    save(FORECASTS / 'e3', rec, t=grid, **arrays)
    for c in rec['clones']:
        print(c['d'], c['gamma'], c['exact_initial_slope'], c['ode_time_to_I1'], c['behavioral_baseline_time_to_I1'])


def switched_solve(y0, w1, w2, t_switch, t_end):
    """Factor flow with residual weights w1 until t_switch, then w2 from the preserved weights; first crossings."""
    a = m.solve_factors(y0, t_switch, w=w1)
    b = m.solve_factors(a.y[:, -1], t_end, w=w2, t0=t_switch)
    times = [m.first_up(a, i) if len(a.t_events[i]) else m.first_up(b, i) for i in (0, 1)]
    return a, b, times


def f5():
    grid = np.arange(0, T5 + 1e-9, 0.05)
    rec, arrays = dict(task='two sources, tied cell, summed votes; probe = uniform 16 tuples (p = 0.5)',
                       conventions=CONVENTIONS, horizon=T5), {}
    # Independent sources (p = 0.5): residual weights (2, 2), so c_two(t) = c_single(2t).
    y0 = m.exp2_init()
    sol = m.solve_factors(y0, T5, w=(2.0, 2.0))
    single = m.solve_factors(y0, 2 * T5)
    c2, c1 = m.curves(sol, grid), m.curves(single, 2 * grid)
    rec['independent'] = dict(init_factors=y0.tolist(), weights=[2, 2], copy_half_time=m.first_up(sol, 0),
                              induction_half_time=m.first_up(sol, 1), max_abs_diff_vs_single_at_2t=float(np.abs(c2 - c1).max()),
                              brief=[18.92222, 23.71913])
    arrays['indep_C'], arrays['indep_D'] = c2
    # Data-driven head start: symmetric init, agreement probability p, constant or switched to 0.5 at t = 40.
    y0 = np.array([np.sqrt(2) * 0.01] + [0.01] * 4)
    rec['p_arms'] = {}
    for p in P5:
        w = (4 * p, 4 * (1 - p))
        sol = m.solve_factors(y0, T5, w=w)
        a, b, sw = switched_solve(y0, w, (2.0, 2.0), T_SWITCH, T5)
        rec['p_arms'][str(p)] = dict(weights=list(w), init_factors=y0.tolist(), constant=[m.first_up(sol, 0), m.first_up(sol, 1)],
                                     switched=sw, switch_time=T_SWITCH)
        arrays[f'p{p}_const_C'], arrays[f'p{p}_const_D'] = m.curves(sol, grid)
        csw = np.concatenate([m.curves(a, grid[grid <= T_SWITCH]), m.curves(b, grid[grid > T_SWITCH])], 1)
        arrays[f'p{p}_switch_C'], arrays[f'p{p}_switch_D'] = csw
    rec['brief_table'] = {'0.2': [62.86765, 53.05489, 61.52234, 60.24140], '0.5': [69.86033] * 4,
                          '0.8': [53.05489, 62.86765, 60.24140, 61.52234]}
    save(FORECASTS / 'e5', rec, t=grid, **arrays)
    print(rec['independent'], rec['p_arms'])


# ================================================================== raw-prompt gradient descent
def gd(params, eta, t_end, loss_fn, readout_fn, blocked=False, keep_at=(), sched=None):
    """Plain GD on the raw-prompt loss; readout_fn(params) -> (C, D) after every step.
    blocked: add e_C grad_u C to u.grad before each step (removes the copy residual's update of the shared u).
    keep_at: GD times at which to save the dense parameters. sched(t) -> loss_fn for time-varying data."""
    n = int(round(t_end / eta))
    keep = {int(round(t / eta)): t for t in keep_at}
    rec, saved = np.zeros((n + 1, 2)), {}
    with torch.no_grad():
        rec[0] = readout_fn(params)
    for i in range(n):
        if i in keep:
            saved[keep[i]] = m.to_theta(params)
        lf = sched(i * eta) if sched else loss_fn
        grads = torch.autograd.grad(lf(params), params)
        if blocked:
            C, _ = m.projections(params)
            gCu = torch.autograd.grad(C, params[0])[0]
            grads = (grads[0] + (s[0] - C.detach()) * gCu,) + grads[1:]
        with torch.no_grad():
            for p, g in zip(params, grads):
                p -= eta * g
            rec[i + 1] = readout_fn(params)
    if n in keep:
        saved[keep[n]] = m.to_theta(params)
    return eta * np.arange(n + 1), rec.T, saved


def crossings(t, x, thr):
    i = np.argmax(x >= thr)
    if x[i] < thr:
        return dict(first_sampled=float('nan'), interp=float('nan'))
    return dict(first_sampled=float(t[i]), interp=float(half_time(t, x, 2 * thr)))


def readout_CD(params):
    r = m.readout(params)
    return r['C'], r['D']


def e2():
    rec, arrays = dict(task='single source, 8 uniform prompts, raw-prompt GD (torch float64 autograd)',
                       conventions=CONVENTIONS, horizon=T2, runs={}), {}
    ckpts = {}
    for arm in ARMS2:
        y0, kind = arm_state(arm)
        shared = kind != 'unshared'
        for eta in ETAS2:
            P = m.to_torch(m.theta_of(y0, shared), shared)
            keep = CKPT_TIMES if (arm == 'shared' and eta == 0.005) else ()
            t, (C, D), saved = gd(P, eta, T2, m.half_mse, readout_CD, blocked=arm == 'blocked', keep_at=keep)
            dm = 2 * (C - D)
            ipk = int(np.argmax(dm))
            rec['runs'][f'{arm}_eta{eta}'] = dict(arm=arm, eta=eta, steps=len(t) - 1, copy=crossings(t, C, 0.25),
                                                  induction=crossings(t, D, 0.25), peak_Dminus=float(dm[ipk]),
                                                  peak_Dminus_time=float(t[ipk]), sampling_resolution=eta,
                                                  final_C=float(C[-1]), final_D=float(D[-1]))
            stride = int(round(0.05 / eta))
            arrays[f'{arm}_eta{eta}_C'], arrays[f'{arm}_eta{eta}_D'] = C[::stride], D[::stride]
            if saved:
                ckpts = {str(k): v.tolist() for k, v in saved.items()}
            print(arm, eta, rec['runs'][f'{arm}_eta{eta}']['copy'], rec['runs'][f'{arm}_eta{eta}']['induction'], flush=True)
    rec['checkpoints_shared_eta0.005'] = ckpts
    save(RESULTS / 'e2', rec, t=np.arange(0, T2 + 1e-9, 0.05), **arrays)


def f4():
    """Predicted block responses J_b from the checkpoint weights alone (aligned formula 4 r_C b_C r_D b_D for the
    shared blocks that contain u, 0 for R, B only and for every block of the unshared clone), and the signed dense
    prediction 4 M00 M11 for random shared weights."""
    ck = io.load_json(RESULTS / 'e2.json')['checkpoints_shared_eta0.005']
    rec = dict(task='single source, 8 uniform prompts; symmetric pulse along grad_b C', conventions=CONVENTIONS,
               source='results/e2.json checkpoints of the ordinary shared run at eta = 0.005', checkpoints={}, dense={})
    for t, th in ck.items():
        a, rC, rD, bC, bD = m.factors_of(np.array(th))
        J = 4 * rC * bC * rD * bD
        rec['checkpoints'][t] = dict(factors=[a, rC, rD, bC, bD], predicted=dict(all=J, u=J, RB=0.0, unshared_all=0.0,
                                                                                 unshared_U=0.0, unshared_RB=0.0))
    from studies.shared_feature.model import SHARED
    for seed in range(5):
        th = SHARED.random(0.7, np.random.default_rng(100 + seed))
        _, R, B = SHARED.unpack(th)
        M = R @ B
        rec['dense'][str(seed)] = dict(theta=th.tolist(), predicted=dict(all=4 * M[0, 0] * M[1, 1], u=4 * M[0, 0] * M[1, 1], RB=0.0))
    save(FORECASTS / 'e4', rec)
    print(rec['checkpoints'])


def e3():
    fc = io.load_json(FORECASTS / 'e3.json')
    rec, arrays = dict(task='single source; resume plain GD from each clone (no optimizer state)',
                       conventions=CONVENTIONS, horizon=T3, runs=[]), {}
    for c in fc['clones']:
        th0 = m.theta_of(np.array(c['init_factors']))
        with torch.no_grad():
            f_base = m.cell(m.to_torch(m.theta_of(m.checkpoint_init(c['d']))), m.PROMPTS).numpy()
            f_clone = m.cell(m.to_torch(th0), m.PROMPTS).numpy()
        for eta in ETAS3:
            t, (C, D), _ = gd(m.to_torch(th0), eta, T3, m.half_mse, readout_CD)
            I = 4 * D
            slopes = {}
            for tau in [2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]:
                n = int(round(tau / eta))
                if n >= 1:
                    slopes[str(tau)] = float(np.log(I[n] / I[0]) / t[n])
            r = dict(d=c['d'], gamma=c['gamma'], eta=eta, max_abs_output_diff_vs_gamma1=float(np.abs(f_clone - f_base).max()),
                     I0=float(I[0]), C0=float(C[0]), slopes=slopes, time_to_I1=crossings(t, I, 1.0)) # I threshold 1
            rec['runs'].append(r)
            stride = int(round(0.01 / eta))
            arrays[f"d{c['d']:g}_g{c['gamma']:g}_eta{eta}_I"] = I[::stride]
            arrays[f"d{c['d']:g}_g{c['gamma']:g}_eta{eta}_C"] = C[::stride]
            print(c['d'], c['gamma'], eta, r['time_to_I1'], slopes.get('0.01', slopes.get('0.05')), flush=True)
    save(RESULTS / 'e3', rec, t=np.arange(0, T3 + 1e-9, 0.01), **arrays)


def pulse_responses(theta, shared, blocks):
    """For each block: 4 <grad_b D, grad_b C> by autograd, and J_b(h) = [I(th + h gC_b) - I(th - h gC_b)]/(2h) on the
    eight prompts and on the separate sixteen-tuple two-source bank (I = 4 D there too)."""
    P = m.to_torch(theta, shared)
    C, D = m.projections(P)
    gC = torch.autograd.grad(C, P, retain_graph=True)
    gD = torch.autograd.grad(D, P)
    out = {}
    for name, idx in blocks.items():
        dirs = [gC[i] if i in idx else torch.zeros_like(gC[i]) for i in range(3)]
        rec = dict(dot=4 * sum((gD[i] * gC[i]).sum().item() for i in idx),
                   step_norm=float(np.sqrt(sum((d ** 2).sum().item() for d in dirs))), J={}, J_bank2={})
        for h in STEPS_H:
            with torch.no_grad():
                Pp = tuple(p + h * d for p, d in zip(P, dirs))
                Pm = tuple(p - h * d for p, d in zip(P, dirs))
                rec['J'][str(h)] = (m.readout(Pp)['I'] - m.readout(Pm)['I']) / (2 * h)
                rec['J_bank2'][str(h)] = 4 * (m.projections2(Pp)[1].item() - m.projections2(Pm)[1].item()) / (2 * h)
        out[name] = rec
    return out


def e4():
    fc = io.load_json(FORECASTS / 'e4.json')
    ck = io.load_json(RESULTS / 'e2.json')['checkpoints_shared_eta0.005']
    blocks_sh = dict(all=[0, 1, 2], u=[0], RB=[1, 2])
    rec = dict(task=fc['task'], conventions=CONVENTIONS, h=STEPS_H, checkpoints={}, dense={})
    for t, th in ck.items():
        th = np.array(th)
        r = m.readout(m.to_torch(th))
        rec['checkpoints'][t] = dict(C=r['C'], D=r['D'], I=r['I'], shared=pulse_responses(th, True, blocks_sh),
                                     unshared=pulse_responses(m.unshare(th), False, blocks_sh))
        print(t, r['I'], {k: v['J']['0.001'] for k, v in rec['checkpoints'][t]['shared'].items()},
              {k: v['J']['0.001'] for k, v in rec['checkpoints'][t]['unshared'].items()}, flush=True)
    for seed, d in fc['dense'].items():
        rec['dense'][seed] = dict(shared=pulse_responses(np.array(d['theta']), True, blocks_sh))
    save(RESULTS / 'e4', rec)


def e5():
    eta = 0.005
    rec, arrays = dict(task='two sources, tied cell, summed votes, 16 tuples weighted by p; probe p = 0.5',
                       conventions=CONVENTIONS, eta=eta, horizon=T5, runs={}), {}

    def readout2(P):
        c, d = m.projections2(P)
        return c.item(), d.item()

    def margin_track(theta_list):
        return {k: np.array([m.margins2(m.to_torch(th))[k] for th in theta_list]) for k in
                ['agree_margin', 'conflict_margin', 'conflict_acc']}

    specs = [('independent', m.exp2_init(), 0.5, None)]
    y_sym = np.array([np.sqrt(2) * 0.01] + [0.01] * 4)
    for p in P5:
        specs += [(f'p{p}_const', y_sym, p, None), (f'p{p}_switch', y_sym, p, T_SWITCH)]
    for name, y0, p, t_sw in specs:
        horizon = 100.0 if name == 'independent' else T5
        loss_p = lambda Q, w=m.weights2(p): m.half_mse2(Q, w)
        loss_half = lambda Q, w=m.weights2(0.5): m.half_mse2(Q, w)
        sched = (lambda t: loss_p if t < t_sw - 1e-12 else loss_half) if t_sw else None
        keep = list(np.arange(0, horizon + 1e-9, 1.0))
        t, (C, D), saved = gd(m.to_torch(m.theta_of(y0)), eta, horizon, loss_p, readout2, keep_at=keep, sched=sched)
        mt = margin_track([saved[k] for k in sorted(saved)])
        rec['runs'][name] = dict(p=p, switch=t_sw, copy=crossings(t, C, 0.25), induction=crossings(t, D, 0.25),
                                 final=dict(C=float(C[-1]), D=float(D[-1]), **{k: float(v[-1]) for k, v in mt.items()}))
        stride = int(round(0.05 / eta))
        arrays[f'{name}_C'], arrays[f'{name}_D'] = C[::stride], D[::stride]
        arrays[f'{name}_t'] = t[::stride]  # each run's own axis: the independent arm stops at 100, the file's t at 150
        for k, v in mt.items():
            arrays[f'{name}_{k}'] = v
        print(name, rec['runs'][name]['copy'], rec['runs'][name]['induction'], flush=True)
    save(RESULTS / 'e5', rec, t=np.arange(0, T5 + 1e-9, 0.05), t_margin=np.arange(0, T5 + 1e-9, 1.0), **arrays)


ALL = ['f2', 'f3', 'f5', 'e2', 'f4', 'e3', 'e4', 'e5']

if __name__ == '__main__':
    import argparse
    import os
    import subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(RESULTS))
    ap.add_argument('names', nargs='*')
    a = ap.parse_args()
    assert set(a.names) <= set(ALL), f'unknown names {set(a.names) - set(ALL)}; choose from {ALL}'
    RESULTS, FORECASTS = Path(a.out).resolve(), Path(a.out).resolve() / 'forecasts'
    assert RESULTS != (HERE / 'results').resolve(), 'the first round\'s results/ are not rewritten'
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    io.snapshot(RESULTS, HERE)
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=HERE).stdout.strip()
    io.save_json(RESULTS / 'provenance.json', dict(commit=commit, names=a.names or ALL, out=str(RESULTS)))
    for name in a.names or ALL:
        globals()[name]()
        print('done', name, flush=True)
