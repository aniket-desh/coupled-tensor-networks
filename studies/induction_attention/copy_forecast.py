"""Stage 2b of copy_transfer/BRIEF.md part 2: the reduced dynamics, their calibration on the development seeds, the
per-seed forecasts for the fresh seeds and the scoring. Usage (repository root):

    python -m studies.induction_attention.copy_forecast calibrate   # dev -> copy_transfer/fresh/calibration.json (+ LOO)
    python -m studies.induction_attention.copy_forecast forecast    # fresh trunks -> copy_transfer/fresh/forecast.json
    python -m studies.induction_attention.copy_forecast score       # fresh arms -> copy_transfer/fresh_result.json

The reduced dynamics (TTN-derived; written out in copy_transfer/fresh/PREDICTION.md):

1. Gain deficit at the window's end. In the TTN the copy gradient into the shared value encoder raises the gain a on
   which the private induction factors grow. Here the gain is the matching head's g = sigma_1(dD/dM)/sqrt(d_h). At the
   branch checkpoint the copy flow through final V/O raises log g at the rate T_b = (1/g) <grad_b g, u_{C,b}>
   (copy_transfer.transfer, per unit time). The copy flow decays as e_C does, at the rate k = (total copy rate)/e_C,
   so removing it for the whole copy-learning period removes P = T_b e_C / (total copy rate) from log g to first order.
   The forecast deficit is delta = 1 - exp(-c P), with c calibrated on the development seeds (it absorbs the
   nonlinearity of the copy flow over the window and the other groups' compensating copy learning).
2. The shared gain afterwards. Assumption (the TTN's, where nothing restores a once e_C = 0 until induction itself is
   large): the relative deficit delta persists unchanged until onset.
3. Onset. The log-growth rate of D is proportional to g^p (the TTN has p = 1; p is calibrated). If that rate is a
   function of D times g^p, a persistent relative deficit multiplies the remaining time to D* by
   R = (1 - delta)^(-p) = exp(p c P).
4. Absolute onset of the ordinary arm. The growth law makes the time to onset inversely proportional to the gain:
   T_ord - t0 = K / g0, with g0 the gain at the checkpoint and K calibrated.
Forecasts per seed: T_ord = t0 + K/g0, T_sub = t0 + R (T_ord - t0), T_sham = T_ord (the sham is orthogonal to grad C
and grad D, so it changes g only at second order); paired delays (R - 1)(T_ord - t0) and 0.
Per-seed coefficients from the checkpoint: T_b, e_C, the total copy rate, g0. Calibrated on development seeds: c, p, K.

Baselines with the same information (logs up to the branch point and the checkpoint):
  zero      paired delay 0 for both arms.
  slope     pilot 2's recent log-slope extrapolation (last 10 logs up to the branch point, D on the scoring bank):
            T = t0 + log(D*/D0)/r0 for every arm (no forecast if r0 <= 0 or D0 <= 0), paired delay 0.
  overlap   the gradient-overlap forecast with the checkpoint geometry held fixed: the sub arm removes the immediate
            response J1 = <grad_b D, u_{C,b}> for the window W while D grows at the checkpoint's gradient-flow rate
            dD/dt = -<grad D, grad L>, so its paired delay is W J1 / (dD/dt); 0 for the sham.
  constant  the development seeds' median effect without per-seed information: T_ord - t0 = median over dev, R = median
            over dev; paired delay (R - 1)(T_ord - t0) for every seed.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

from .copy_transfer import CT, D_STAR, FRESH_SEEDS, RUNS

W = 20.0
FRESH = CT / 'fresh'
K_SLOPE = 10


def checkpoint_inputs(rec):
    """Per-seed coefficients from one seed's measure() record at the branch checkpoint (offset 0)."""
    x = rec['at']['0']
    tm, tr = x['terms'], x['transfer']
    tot = sum(v['copy_rate'] for v in tm['groups'].values())
    Tb = tr['final_vo']['g'] / tr['base']['g']
    return dict(t0=x['t'], eC=tm['eC'], copy_total=tot, copy_b=tm['groups']['final_vo']['copy_rate'], T_b=Tb,
                g0=tr['base']['g'], P=Tb * tm['eC'] / tot, J1=tm['groups']['final_vo']['J1'],
                dDdt=tr['base']['dDdt'])


def slope_baseline(rows, dkey='sel_D'):
    t = np.array([r['t'] for r in rows])
    D = np.array([r[dkey] for r in rows])
    t0, D0 = float(t[-1]), float(D[-1])
    k = min(K_SLOPE, len(t))
    r0 = float(np.polyfit(t[-k:], np.log(np.clip(D[-k:], 1e-12, None)), 1)[0])
    T = t0 + math.log(D_STAR / D0) / r0 if (r0 > 0 and D0 > 0) else math.inf
    return dict(D0=D0, r0=r0, T=T)


def fit(dev):
    """dev: list of dicts with inputs and observed delta_end, R, T_ord, t0. Returns c, p, K (medians of per-seed
    ratios, so one seed cannot dominate) and the constant baseline's two medians."""
    c = float(np.median([-math.log(1 - d['delta_end']) / d['P'] for d in dev]))
    p = float(np.median([math.log(d['R']) / -math.log(1 - d['delta_end']) for d in dev if math.isfinite(d['R'])]))
    K = float(np.median([(d['T_ord'] - d['t0']) * d['g0'] for d in dev]))
    Rbar = float(np.median([d['R'] for d in dev]))
    Tbar = float(np.median([d['T_ord'] - d['t0'] for d in dev]))
    dbar = float(np.median([d['delta_end'] for d in dev]))
    return dict(c=c, p=p, K=K, R_const=Rbar, Trem_const=Tbar, delta_const=dbar)


def predict(inp, cal):
    t0 = inp['t0']
    delta = 1 - math.exp(-cal['c'] * inp['P'])
    R = math.exp(cal['p'] * cal['c'] * inp['P'])
    Tord = t0 + cal['K'] / inp['g0']
    Tsub = t0 + R * (Tord - t0)
    return dict(delta_end=delta, R_sub=R, T_ordinary=Tord, T_sub=Tsub, T_sham=Tord, delay_sub=Tsub - Tord,
                delay_sham=0.0, overlap_delay_sub=W * inp['J1'] / inp['dDdt'],
                constant_delay_sub=(cal['R_const'] - 1) * cal['Trem_const'],
                constant_T_ordinary=t0 + cal['Trem_const'],
                constant_T_sub=t0 + cal['R_const'] * cal['Trem_const'])


def dev_table():
    M = json.load(open(CT / 'measure_dev.json'))['per_seed']
    D = json.load(open(CT / 'dev_result.json'))['rows']
    out = []
    for r in D:
        inp = checkpoint_inputs(M[str(r['seed'])])
        out.append(dict(seed=r['seed'], **inp, delta_end=-r['gain_rel_sub'][1], T_ord=r['T_ordinary'],
                        T_sub=r['T_sub'], delay_sub=r['delay_sub'], delay_sham=r['delay_sham'],
                        R=(r['T_sub'] - r['t0']) / (r['T_ordinary'] - r['t0'])))
    return out


def calibrate():
    dev = dev_table()
    cal = fit(dev)
    loo = []
    for i, d in enumerate(dev):
        ci = fit(dev[:i] + dev[i + 1:])
        pr = predict(d, ci)
        loo.append(dict(seed=d['seed'], obs_delay=d['delay_sub'], pred_delay=pr['delay_sub'],
                        obs_R=d['R'], pred_R=pr['R_sub'], obs_delta=d['delta_end'], pred_delta=pr['delta_end'],
                        obs_T_ord=d['T_ord'], pred_T_ord=pr['T_ordinary'], obs_T_sub=d['T_sub'], pred_T_sub=pr['T_sub'],
                        overlap_delay=pr['overlap_delay_sub'], constant_delay=pr['constant_delay_sub'],
                        constant_T_ord=pr['constant_T_ordinary']))
    err = lambda k1, k2: [abs(x[k1] - x[k2]) for x in loo]
    rel = lambda k1, k2: [abs(x[k1] - x[k2]) / x[k2] for x in loo]
    summ = dict(
        delay_abs_err=dict(model=err('pred_delay', 'obs_delay'), zero=[abs(x['obs_delay']) for x in loo],
                           overlap=err('overlap_delay', 'obs_delay'), constant=err('constant_delay', 'obs_delay')),
        delay_rel_err_model=rel('pred_delay', 'obs_delay'),
        R_abs_err=err('pred_R', 'obs_R'), delta_abs_err=err('pred_delta', 'obs_delta'),
        T_ord_abs_err=dict(model=err('pred_T_ord', 'obs_T_ord'), constant=err('constant_T_ord', 'obs_T_ord')),
        T_sub_abs_err=err('pred_T_sub', 'obs_T_sub'))
    med = {k: (float(np.median(v)) if isinstance(v, list) else {q: float(np.median(w)) for q, w in v.items()})
           for k, v in summ.items()}
    FRESH.mkdir(parents=True, exist_ok=True)
    json.dump(dict(calibration=cal, dev=dev, loo=loo, loo_errors=summ, loo_median_errors=med),
              open(FRESH / 'calibration.json', 'w'), indent=1)
    print(json.dumps(cal, indent=1))
    print(json.dumps(med, indent=1))
    for x in loo:
        print({k: round(v, 3) for k, v in x.items()})


def forecast():
    """Fresh seeds: trunks stopped at the branch point (copy_transfer trunk --seeds 200-219 --interv interv_fresh
    --score eval_fresh) and measure() at the checkpoint with bank 5151 (copy_transfer measure_fresh ->
    fresh/measure_fresh_*.json). Writes the per-seed
    forecasts, the baselines and the arms' spec."""
    from .copy_transfer import write_spec
    cal = json.load(open(FRESH / 'calibration.json'))['calibration']
    M = {}
    for f in sorted(FRESH.glob('measure_fresh_*.json')):
        M.update(json.load(open(f)))
    rows = []
    for s in FRESH_SEEDS:
        d = RUNS / 'fresh_trunks' / f's{s}'
        if not (d / 'trigger').exists():
            rows.append(dict(seed=s, triggered=False))
            continue
        L = [json.loads(l) for l in open(d / 'log.jsonl')]
        inp = checkpoint_inputs(M[str(s)])
        sb = slope_baseline(L)
        rows.append(dict(seed=s, triggered=True, step=L[-1]['step'], **inp, forecast=predict(inp, cal),
                         slope=sb))
    spec = write_spec([r['seed'] for r in rows if r['triggered']], FRESH / 'spec.json', 'final_vo', W, 6000.0,
                      'interv_fresh', ['eval_fresh'], root=RUNS / 'fresh_trunks')
    spec['untriggered'] = [r['seed'] for r in rows if not r['triggered']]
    json.dump(spec, open(FRESH / 'spec.json', 'w'), indent=1)
    json.dump(dict(calibration=cal, rows=rows), open(FRESH / 'forecast.json', 'w'), indent=1)
    for r in rows:
        if r['triggered']:
            f = r['forecast']
            print(r['seed'], f"t0={r['t0']} P={r['P']:.3f} g0={r['g0']:.2e} delta={f['delta_end']:.3f} R={f['R_sub']:.3f} "
                  f"T_ord={f['T_ordinary']:.0f} T_sub={f['T_sub']:.0f} delay={f['delay_sub']:.0f} "
                  f"overlap={f['overlap_delay_sub']:.1f} slopeT={r['slope']['T']:.0f}")
        else:
            print(r['seed'], 'untriggered')


def bootstrap_diff(a, b, n=10000, seed=0):
    """Median of a minus median of b over seeds, with a paired bootstrap 95% interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = np.median(a[idx], 1) - np.median(b[idx], 1)
    return dict(diff=float(np.median(a) - np.median(b)), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


def arm_onsets(root, spec, key='eval_fresh_D'):
    """Per seed and arm: onset T, and how it was obtained. An arm that crossed D* has its interpolated onset. One that
    finished (a 'done' file) without crossing ran to the horizon and is censored there. One without 'done' (stopped
    by the worker's cap) that has not crossed is censored at its last log. A missing or failed arm is missing."""
    from .copy_transfer_analysis import load, onset
    out = {}
    for b in spec['branches']:
        rec = {}
        for arm in ('ordinary', 'sub', 'sham'):
            A = load(Path(root) / f"s{b['seed']}_{arm}")
            if A is None or A['failed'] or not A['rows']:
                rec[arm] = None
                continue
            T = onset(A['rows'], key)
            if math.isfinite(T):
                rec[arm] = dict(T=T, censored=False, rows=A['rows'])
            else:
                rec[arm] = dict(T=A['rows'][-1]['t'], censored=True, rows=A['rows'])
        out[b['seed']] = rec
    return out


def gain_end(rows, t_end):
    r = next((x for x in rows if 'int_g' in x and abs(x['t'] - t_end) < 1e-6), None)
    return r['int_g'] if r else None


def score():
    """Scoring rule of fresh/PREDICTION.md (D on bank 5252). Every fresh seed is counted: an untriggered trunk, a missing
    arm, or an ordinary arm censored before the horizon is a miss for the forecast and every baseline (error INF,
    outside every tolerance). A censored sub or sham arm is scored at its censoring time, a lower bound, and flagged.
    Arms are read from fresh/results/arms, or from runs/.../fresh_arms if the export did not run."""
    F = json.load(open(FRESH / 'forecast.json'))
    spec = json.load(open(FRESH / 'spec.json'))
    P = json.load(open(FRESH / 'prereg.json'))
    cal = F['calibration']
    root = FRESH / 'results' / 'arms'
    if not root.exists():
        root = RUNS / 'fresh_arms'
    ons = arm_onsets(root, spec)
    INF = 1e18
    out = []
    for f in F['rows']:
        s = f['seed']
        r = dict(seed=s, triggered=f['triggered'])
        a = ons.get(s)
        if (not f['triggered'] or a is None or any(a[k] is None for k in ('ordinary', 'sub', 'sham'))
                or (a['ordinary']['censored'] and a['ordinary']['T'] < spec['horizon'] - 1e-6)):
            r['missing'] = True
            out.append(r)
            continue
        fc = f['forecast']
        T = {k: a[k]['T'] for k in a}
        t0 = f['t0']
        dsub, dsham = T['sub'] - T['ordinary'], T['sham'] - T['ordinary']
        R = (T['sub'] - t0) / (T['ordinary'] - t0)
        ge = {k: gain_end(a[k]['rows'], t0 + W) for k in a}
        delta = 1 - ge['sub'] / ge['ordinary'] if ge['sub'] and ge['ordinary'] else None
        delta_sham = 1 - ge['sham'] / ge['ordinary'] if ge['sham'] and ge['ordinary'] else None
        slT = f['slope']['T'] if math.isfinite(f['slope']['T']) else INF
        r.update(missing=False, censored=[k for k in a if a[k]['censored']], t0=t0, T_obs=T, delay_sub=dsub,
                 delay_sham=dsham, R_obs=R, delta_obs=delta, delta_sham_obs=delta_sham, forecast=fc, slope_T=slT,
                 err_delay=dict(model=abs(fc['delay_sub'] - dsub), zero=abs(dsub),
                                overlap=abs(fc['overlap_delay_sub'] - dsub),
                                constant=abs(fc['constant_delay_sub'] - dsub)),
                 err_R=dict(model=abs(fc['R_sub'] - R), constant=abs(cal['R_const'] - R)),
                 err_delta=(dict(model=abs(fc['delta_end'] - delta), constant=abs(cal['delta_const'] - delta))
                            if delta is not None else dict(model=INF, constant=INF)),
                 err_T_ord=dict(model=abs(fc['T_ordinary'] - T['ordinary']),
                                constant=abs(fc['constant_T_ordinary'] - T['ordinary']), slope=abs(slT - T['ordinary'])),
                 err_T_sub=dict(model=abs(fc['T_sub'] - T['sub']), constant=abs(fc['constant_T_sub'] - T['sub']),
                                slope=abs(slT - T['sub'])))
        out.append(r)
    ok = [r for r in out if not r['missing']]

    def errs(key, sub):
        return [min(r[key][sub], INF) if not r['missing'] else INF for r in out]

    def count(key, sub, tol):
        return int(sum(not r['missing'] and r[key][sub] <= tol for r in out))

    res = dict(n_seeds=len(out), n_scored=len(ok), n_missing=len(out) - len(ok),
               n_untriggered=sum(not r['triggered'] for r in out),
               n_censored={k: sum(k in r['censored'] for r in ok) for k in ('ordinary', 'sub', 'sham')})
    B = ('zero', 'overlap', 'constant')
    res['delay_median_abs_err'] = {b: float(np.median(errs('err_delay', b))) for b in ('model',) + B}
    res['delay_model_minus_baseline'] = {b: bootstrap_diff(errs('err_delay', 'model'), errs('err_delay', b)) for b in B}
    res['delay_n_model_closer'] = {b: int(sum(r['err_delay']['model'] < r['err_delay'][b] for r in ok)) for b in B}
    tol = P['tolerance_delay_rel']
    res['delay_n_within_tol'] = {
        'model': int(sum(r['err_delay']['model'] <= tol * r['forecast']['delay_sub'] for r in ok)),
        'constant': int(sum(r['err_delay']['constant'] <= tol * r['forecast']['constant_delay_sub'] for r in ok))}
    res['R_n_within_tol'] = {b: count('err_R', b, P['tolerance_R']) for b in ('model', 'constant')}
    res['delta_n_within_tol'] = {b: count('err_delta', b, P['tolerance_delta']) for b in ('model', 'constant')}
    res['R_obs_median'] = float(np.median([r['R_obs'] for r in ok])) if ok else None
    res['delay_sub_obs_median'] = float(np.median([r['delay_sub'] for r in ok])) if ok else None
    sham = [abs(r['delay_sham']) for r in ok]
    min_fc = min((r['forecast']['delay_sub'] for r in ok), default=float('nan'))
    res['sham'] = dict(abs_delay_median=float(np.median(sham)) if sham else None,
                       abs_delay_max=float(max(sham)) if sham else None, smallest_forecast_sub_delay=min_fc,
                       n_exceeding_smallest_forecast=int(sum(x > min_fc for x in sham)))
    for key in ('err_T_ord', 'err_T_sub'):
        res[f'{key[4:]}_median_abs_err'] = {b: float(np.median(errs(key, b))) for b in ('model', 'constant', 'slope')}
        res[f'{key[4:]}_model_minus_baseline'] = {b: bootstrap_diff(errs(key, 'model'), errs(key, b))
                                                 for b in ('constant', 'slope')}
    d = res['delay_model_minus_baseline']
    m = P['min_seeds']
    res['verdict'] = dict(
        delay_supported=bool(res['delay_n_within_tol']['model'] >= m and all(d[b]['hi'] < 0 for b in B)),
        delay_beats_zero_and_overlap=bool(d['zero']['hi'] < 0 and d['overlap']['hi'] < 0),
        delay_beats_constant=bool(d['constant']['hi'] < 0),
        R_supported=bool(res['R_n_within_tol']['model'] >= m and res['R_n_within_tol']['model'] > res['R_n_within_tol']['constant']),
        delta_supported=bool(res['delta_n_within_tol']['model'] >= m
                             and res['delta_n_within_tol']['model'] > res['delta_n_within_tol']['constant']),
        T_ord_beats_constant=bool(res['T_ord_model_minus_baseline']['constant']['hi'] < 0),
        T_ord_beats_slope=bool(res['T_ord_model_minus_baseline']['slope']['hi'] < 0),
        T_sub_beats_constant=bool(res['T_sub_model_minus_baseline']['constant']['hi'] < 0),
        T_sub_beats_slope=bool(res['T_sub_model_minus_baseline']['slope']['hi'] < 0))
    json.dump(dict(summary=res, rows=out), open(CT / 'fresh_result.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]]()
