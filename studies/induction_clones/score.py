"""Scoring of the held-out seeds as PREREG.md fixes it (written and committed with PREREG.md, before any held-out
trunk exists).

    python -m studies.induction_clones.score --r 32 --res studies/induction_clones/held32/results
    python -m studies.induction_clones.score --r 64 --res studies/induction_clones/held64/results \
        --w32 studies/induction_clones/held32/results/score_r32.json

Observed crossing T_gamma: analyze.crossing(run, W) on the scoring bank, in updates after the fork; None = censored.
Predictors of T_gamma (updates; t / ETA for gradient-flow forecasts):
  reduced   the nine-coordinate flow (forecast.json 'flows'), discovery-bank D, first crossing of D*
  linear    the same flow with logits linearized at the checkpoint ('linear')
  slope     the initial-slope extrapolation (D* - D_0) / dD_gamma/dt(0) ('slope_extrap')
  shared    the same time SHARED_T for every clone (so every paired delay is 0)
  w32       (width 64 only) every paired delay equal to the median observed width-32 delay
Primary endpoint: Delta = T_1/2 - T_2. Secondary: T_gamma, T_gamma - T_1."""
import argparse
import json
from pathlib import Path

import numpy as np

from studies.induction_clones import analyze as A
from studies.induction_clones import clones as K
from studies.induction_clones import prereg as P

G = ('0.5', '1.0', '2.0')
ARM = {'0.5': 'g0.5', '1.0': 'g1', '2.0': 'g2'}
TIMING = ('reduced', 'linear', 'slope', 'shared')


def t_upd(t):
    return None if t is None else t / P.ETA


def capped(t):
    """A slope extrapolation beyond the horizon is no prediction, as for the flows (integrated to t = ETA x HORIZON)."""
    return None if t is None or t > P.ETA * P.HORIZON else t


def predictions(fc, w32=None):
    out = {'reduced': {g: t_upd(fc['flows'][g]['t_cross']) for g in G},
           'linear': {g: t_upd(fc['linear'][g]['t_cross']) for g in G},
           'slope': {g: t_upd(capped(fc['slope_extrap'][g])) for g in G},
           'shared': {g: P.SHARED_T for g in G}}
    if w32 is not None:  # delays only: T_gamma - T_1 and Delta from the width-32 medians
        out['w32'] = {'0.5': w32['0.5'], '1.0': 0.0, '2.0': w32['2.0'], 'delta': w32['delta'], 'delays_only': True}
    return out


def delays(T):
    """Delta = T_1/2 - T_2 and T_gamma - T_1 from a dict of times (None if a needed time is missing)."""
    if T.get('delays_only'):
        return dict(delta=T['delta'], d05=T['0.5'], d2=T['2.0'])
    d = lambda a, b: None if T[a] is None or T[b] is None else T[a] - T[b]
    return dict(delta=d('0.5', '2.0'), d05=d('0.5', '1.0'), d2=d('2.0', '1.0'))


def sign(x):
    return 0 if x == 0 else (1 if x > 0 else -1)


def seed_record(r, seed, res, w32):
    tj = res / 'trunks' / f'r{r}_s{seed}.json'
    trunk = json.load(open(tj)) if tj.exists() else None
    rec = dict(seed=seed, trunk_status=trunk['status'] if trunk else 'missing', fork=trunk['fork'] if trunk else None)
    if not trunk or trunk['fork'] is None:
        return rec
    fp = res / 'forecasts' / f'r{r}_s{seed}.json'
    if not fp.exists():
        rec['trunk_status'] = 'not forecast'
        return rec
    fc = json.load(open(fp))
    runs = {a: json.load(open(p)) for a in ('g0.5', 'g1', 'g2', 'rot')
            if (p := res / 'arms' / f'r{r}_s{seed}_{a}.json').exists()}
    T = {g: (A.crossing(runs[ARM[g]], P.W) if ARM[g] in runs else None) for g in G}
    obs = dict(T=T, **delays(T), missing_arms=[a for a in ('g0.5', 'g1', 'g2', 'rot') if a not in runs],
               stable={a: A.stable(x) for a, x in runs.items()},
               rot_minus_g1=None if 'rot' not in runs or T['1.0'] is None or A.crossing(runs['rot'], P.W) is None
               else A.crossing(runs['rot'], P.W) - T['1.0'])
    rot = obs['rot_minus_g1']
    if rot is not None and abs(rot) > P.ROT_TOL:
        rec['trunk_status'] = f'void: rotation control off by {rot:.1f} updates'
        rec['obs_void'] = obs
        return rec
    obs['sd_pair'] = P.SD_PAIR
    # exploratory (not preregistered): held-out cross-entropy at each clone's crossing, interpolated between the
    # cross-entropy logs; equal values mean the clones reach D* at the same loss, i.e. they move at different speeds
    # along one D-versus-loss curve
    obs['ce_at_cross'] = {g: (float(np.interp(T[g], runs[ARM[g]]['log']['ce_step'], runs[ARM[g]]['log']['ce']))
                              if T[g] is not None else None) for g in G}
    # curve ordering at t* = ETA x SHARED_T: sign of D_1/2 - D_2, forecast (discovery bank) and observed (scoring
    # bank, the preregistered moving average, interpolated to update SHARED_T)
    ts = P.ETA * P.SHARED_T
    def fcd(kind, g):
        return float(np.interp(ts, fc[kind][g]['t'], fc[kind][g]['D']))
    def obsd(g):
        run = runs.get(ARM[g])
        if run is None:
            return None
        idx, sm = A.smooth(run['log']['D'], P.W)
        st = np.asarray(run['log']['step'], float)[idx]
        return float(np.interp(P.SHARED_T, st, sm)) if len(st) and st[-1] >= P.SHARED_T else None
    o5, o2 = obsd('0.5'), obsd('2.0')
    obs['curve_diff'] = None if o5 is None or o2 is None else o5 - o2
    rec['curve_diff_pred'] = {k: fcd(k, '0.5') - fcd(k, '2.0') for k in ('flows', 'linear')}
    rec['D0_score_minus_disc'] = fc.get('D0_score', np.nan) - fc['D0'] if 'D0_score' in fc else None
    rl = fc.get('slopes_large') or fc['slopes']
    rec['rate_sign_delta'] = sign(rl['rate_D']['2.0'] - rl['rate_D']['0.5'])  # faster start -> earlier: Delta sign
    pred = predictions(fc, w32)
    rec.update(obs=obs, pred={}, err={}, rates_D=fc['slopes']['rate_D'], rates_C=fc['slopes']['rate_C'],
               D0_disc=fc['D0'], reduced_Dmax={g: fc['flows'][g]['D_max'] for g in G},
               rates_D_large=(fc.get('slopes_large') or {}).get('rate_D'),
               S_D_large=(fc.get('slopes_large') or {}).get('S_D'),
               linear_Dmax={g: fc['linear'][g]['D_max'] for g in G})
    for name, Tp in pred.items():
        dp = delays(Tp)
        rec['pred'][name] = dict(T=None if Tp.get('delays_only') else {g: Tp[g] for g in G}, **dp)
        e = {}
        for k in ('delta', 'd05', 'd2'):
            e[k] = None if obs[k] is None else (float('inf') if dp[k] is None else abs(dp[k] - obs[k]))
        if not Tp.get('delays_only'):
            for g in G:
                e[f'T{g}'] = None if T[g] is None else (float('inf') if Tp[g] is None else abs(Tp[g] - T[g]))
        rec['err'][name] = e
    return rec


def summarize(r, recs):
    trig = [x for x in recs if x.get('obs')]
    scored = [x for x in trig if x['obs']['delta'] is not None]
    names = list(trig[0]['pred']) if trig else []
    S = dict(n_seeds=len(recs), n_triggered=len(trig),
             n_untriggered=sum(x['fork'] is None for x in recs),
             untriggered={x['seed']: x['trunk_status'] for x in recs if x['fork'] is None},
             n_void=sum(str(x['trunk_status']).startswith('void') for x in recs),
             n_not_forecast=sum(x['trunk_status'] == 'not forecast' for x in recs),
             n_delta_defined=len(scored),
             uncrossed={x['seed']: [g for g in G if x['obs']['T'][g] is None] for x in trig
                        if any(x['obs']['T'][g] is None for g in G)},
             unstable_arms={x['seed']: [a for a, s in x['obs']['stable'].items() if not s['stable']] for x in trig
                            if any(not s['stable'] for s in x['obs']['stable'].values())},
             rot_minus_g1={x['seed']: x['obs']['rot_minus_g1'] for x in trig},
             observed_delta={x['seed']: x['obs']['delta'] for x in trig},
             median_observed=dict(delta=med([x['obs']['delta'] for x in trig]),
                                  d05=med([x['obs']['d05'] for x in trig]), d2=med([x['obs']['d2'] for x in trig])),
             predictors={})
    for n in names:
        errs = [x['err'][n]['delta'] for x in scored]
        S['predictors'][n] = dict(
            n_predicted=sum(x['pred'][n]['delta'] is not None for x in scored),
            median_abs_err=med(errs), errs={x['seed']: x['err'][n]['delta'] for x in scored},
            median_abs_err_T={g: med([x['err'][n].get(f'T{g}') for x in trig]) for g in G},
            median_abs_err_d05=med([x['err'][n]['d05'] for x in trig]),
            median_abs_err_d2=med([x['err'][n]['d2'] for x in trig]))
    base = [n for n in names if n != 'reduced']

    def claim(pr, against):
        """PREREG section 7, claim 2 criteria for predictor `pr` against the predictors `against`."""
        need = int(np.ceil(0.75 * len(scored)))
        if len(scored) < 6:
            return dict(status='not testable', n_scored=len(scored), need=need)
        p = S['predictors'][pr]
        out = dict(n_scored=len(scored), need=need, n_predicted=p['n_predicted'], vs={})
        ok = p['n_predicted'] >= need
        for b in against:
            w = sum(x['err'][pr]['delta'] < x['err'][b]['delta'] for x in scored)
            gap = S['predictors'][b]['median_abs_err'] - p['median_abs_err'] \
                if p['median_abs_err'] is not None and np.isfinite(p['median_abs_err']) else -np.inf
            gap = float(gap) if np.isfinite(gap) or gap == np.inf else gap
            good = w >= need and gap >= P.DELTA_MIN
            out['vs'][b] = dict(wins=int(w), median_gap=gap, ok=bool(good))
            ok = ok and good
        out['status'] = 'holds' if ok else 'fails'
        return out
    wins = {b: sum(x['err']['reduced']['delta'] < x['err'][b]['delta'] for x in scored) for b in base}
    need = int(np.ceil(0.75 * len(scored)))
    timing = claim('reduced', base)
    timing_ok = timing['status'] == 'holds'
    slope_claim = claim('slope', [b for b in base if b in ('shared', 'w32')])
    # ordering claim: sign of the predicted Delta matches the observed one where |observed| >= DELTA_MIN
    big = [x for x in scored if abs(x['obs']['delta']) >= P.DELTA_MIN]
    order = {}
    for n in names:
        hits = [x['pred'][n]['delta'] is not None and sign(x['pred'][n]['delta']) == sign(x['obs']['delta'])
                for x in big]
        order[n] = dict(n_eligible=len(big), n_correct=int(sum(hits)),
                        earned=bool(len(big) >= 5 and sum(hits) >= len(big) - 1))
    order['initial_rate_sign'] = dict(n_eligible=len(big), n_correct=int(sum(x['rate_sign_delta'] ==
                                                                             sign(x['obs']['delta']) for x in big)))
    order['constant_negative'] = dict(n_eligible=len(big), n_correct=int(sum(x['obs']['delta'] < 0 for x in big)))
    elig = [x for x in trig if x['obs']['curve_diff'] is not None]
    const = int(sum(x['obs']['curve_diff'] < 0 for x in elig))  # the constant rule: D_1/2 - D_2 < 0? (T_1/2 later)
    curve = {k: dict(n=len(elig), dropped=[x['seed'] for x in trig if x['obs']['curve_diff'] is None],
                     n_correct=int(sum(sign(x['curve_diff_pred'][k]) == sign(x['obs']['curve_diff']) for x in elig)),
                     constant_rule_correct=max(const, len(elig) - const))
             for k in ('flows', 'linear')}
    for k, c in curve.items():  # PREREG section 6: all but one right, at least 5 seeds, and better than a constant sign
        c['holds'] = bool(c['n'] >= 5 and c['n_correct'] >= c['n'] - 1 and c['n_correct'] > c['constant_rule_correct'])
    # paired comparison: per-seed difference in absolute error, baseline minus reduced (positive favours reduced)
    paired = {}
    for b in base:
        d = [x['err'][b]['delta'] - x['err']['reduced']['delta'] for x in scored
             if np.isfinite(x['err'][b]['delta']) and np.isfinite(x['err']['reduced']['delta'])]
        paired[b] = dict(n=len(d), mean=float(np.mean(d)) if d else None, ci90=tint(d))
    paired_slope = {}
    for b in [b for b in base if b in ('shared', 'w32')]:
        d = [x['err'][b]['delta'] - x['err']['slope']['delta'] for x in scored
             if np.isfinite(x['err'][b]['delta']) and np.isfinite(x['err']['slope']['delta'])]
        paired_slope[b] = dict(n=len(d), mean=float(np.mean(d)) if d else None, ci90=tint(d))
    S.update(wins_reduced=wins, need=need, timing_claim=timing_ok, timing=timing, slope_claim=slope_claim,
             ordering=order, curve_ordering=curve, paired=paired, paired_slope=paired_slope,
             void={x['seed']: x['trunk_status'] for x in recs if str(x['trunk_status']).startswith('void')},
             not_forecast=[x['seed'] for x in recs if x['trunk_status'] == 'not forecast'])
    return S


def claim1(path, tol=1e-6):
    """PREREG claim 1 from checks.py output: slope identity (step 1e-4, error relative to the summed magnitudes of
    the three terms) <= tol at every fork, plus the logit-identity and SGD-equivalence maxima, reported."""
    if not Path(path).exists():
        return dict(status='missing')
    ck = json.load(open(path))['ckpts']
    per = {}
    for k, v in ck.items():
        e = max(max(x['fd']['0.0001']['relerr_C'], x['fd']['0.0001']['relerr_D'])
                for x in v['slopes_f64']['per_gamma'].values())
        rec = dict(max_relerr=e)
        if 'logits_f64' in v:
            rec['logits_rel_f64'] = max(d[a]['rel'] for d in v['logits_f64'].values() for a in ('gamma_0.5', 'gamma_2',
                                                                                              'rotation'))
            rec['logits_rel_f32'] = max(d[a]['rel'] for d in v['logits_f32'].values() for a in ('gamma_0.5', 'gamma_2',
                                                                                              'rotation'))
            rec['sgd_param_f64'] = max(d['max_abs_param_diff'] for d in v['sgd_f64'].values())
            rec['sgd_param_f32'] = max(d['max_abs_param_diff'] for d in v['sgd_f32'].values())
        per[k] = rec
    return dict(status='holds' if all(r['max_relerr'] <= tol for r in per.values()) else 'fails', tol=tol, per=per)


def med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def lt(a, b):
    return a is not None and (b is None or a < b)


def tint(d, level=0.90):
    if len(d) < 2:
        return None
    from scipy import stats
    m, s = float(np.mean(d)), float(np.std(d, ddof=1))
    h = stats.t.ppf(0.5 + level / 2, len(d) - 1) * s / np.sqrt(len(d))
    return [m - h, m + h]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--r', type=int, required=True)
    p.add_argument('--res', required=True)
    p.add_argument('--w32', help='width-32 score file (width 64 only): its median observed delays')
    a = p.parse_args()
    res = Path(a.res)
    w32 = None
    if a.r == 64:
        m = json.load(open(a.w32))['summary']['median_observed']
        w32 = {'delta': m['delta'], '0.5': m['d05'], '2.0': m['d2']}
    recs = [seed_record(a.r, s, res, w32) for s in P.HELDOUT[a.r]]
    checks = claim1(res / f'slopes_r{a.r}.json')
    out = dict(r=a.r, prereg=dict(eta=P.ETA, horizon=P.HORIZON, w=P.W, delta_min=P.DELTA_MIN, shared_T=P.SHARED_T),
               d_star=K.D_STAR, seeds=recs, summary=summarize(a.r, recs), claim1=checks)
    from studies.rhm import train as T
    T.dump(res / f'score_r{a.r}.json', out)
    s = out['summary']
    print(json.dumps({k: s[k] for k in ('n_triggered', 'n_delta_defined', 'observed_delta', 'timing',
                                        'slope_claim', 'ordering', 'curve_ordering', 'paired')}, indent=1, default=str))
    print('claim 1', checks.get('status'))
    for n, v in s['predictors'].items():
        print(n, 'median |err| delta', v['median_abs_err'], 'n_pred', v['n_predicted'])


if __name__ == '__main__':
    main()
