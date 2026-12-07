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


def predictions(fc, w32=None):
    out = {'reduced': {g: t_upd(fc['flows'][g]['t_cross']) for g in G},
           'linear': {g: t_upd(fc['linear'][g]['t_cross']) for g in G},
           'slope': {g: t_upd(fc['slope_extrap'][g]) for g in G},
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
    fc = json.load(open(res / 'forecasts' / f'r{r}_s{seed}.json'))
    runs = {a: json.load(open(p)) for a in ('g0.5', 'g1', 'g2', 'rot')
            if (p := res / 'arms' / f'r{r}_s{seed}_{a}.json').exists()}
    T = {g: (A.crossing(runs[ARM[g]], P.W) if ARM[g] in runs else None) for g in G}
    obs = dict(T=T, **delays(T), missing_arms=[a for a in ('g0.5', 'g1', 'g2', 'rot') if a not in runs],
               stable={a: A.stable(x) for a, x in runs.items()},
               rot_minus_g1=None if 'rot' not in runs or T['1.0'] is None or A.crossing(runs['rot'], P.W) is None
               else A.crossing(runs['rot'], P.W) - T['1.0'])
    pred = predictions(fc, w32)
    rec.update(obs=obs, pred={}, err={}, rates_D=fc['slopes']['rate_D'], rates_C=fc['slopes']['rate_C'],
               D0_disc=fc['D0'], reduced_Dmax={g: fc['flows'][g]['D_max'] for g in G},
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
    S = dict(n_seeds=len(recs), n_triggered=len(trig), n_untriggered=len(recs) - len(trig),
             untriggered={x['seed']: x['trunk_status'] for x in recs if not x.get('obs')},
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
    # quantitative timing claim (PREREG section 7): reduced beats every timing baseline
    base = [n for n in names if n != 'reduced']
    wins = {b: sum(x['err']['reduced']['delta'] < x['err'][b]['delta'] for x in scored) for b in base}
    pr = S['predictors'].get('reduced', {})
    need = int(np.ceil(0.75 * len(scored)))
    timing_ok = bool(len(scored) >= 6 and pr.get('n_predicted', 0) >= need and
                     all(wins[b] >= need and lt(pr['median_abs_err'], S['predictors'][b]['median_abs_err'])
                         for b in base))
    # ordering claim: sign of the predicted Delta matches the observed one where |observed| >= DELTA_MIN
    big = [x for x in scored if abs(x['obs']['delta']) >= P.DELTA_MIN]
    order = {}
    for n in names:
        hits = [x['pred'][n]['delta'] is not None and sign(x['pred'][n]['delta']) == sign(x['obs']['delta'])
                for x in big]
        order[n] = dict(n_eligible=len(big), n_correct=int(sum(hits)),
                        earned=bool(len(big) >= 5 and sum(hits) >= len(big) - 1))
    # paired comparison: per-seed difference in absolute error, baseline minus reduced (positive favours reduced)
    paired = {}
    for b in base:
        d = [x['err'][b]['delta'] - x['err']['reduced']['delta'] for x in scored
             if np.isfinite(x['err'][b]['delta']) and np.isfinite(x['err']['reduced']['delta'])]
        paired[b] = dict(n=len(d), mean=float(np.mean(d)) if d else None, ci90=tint(d))
    S.update(wins_reduced=wins, need=need, timing_claim=timing_ok, ordering=order, paired=paired)
    return S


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
    out = dict(r=a.r, prereg=dict(eta=P.ETA, horizon=P.HORIZON, w=P.W, delta_min=P.DELTA_MIN, shared_T=P.SHARED_T),
               d_star=K.D_STAR, seeds=recs, summary=summarize(a.r, recs))
    from studies.rhm import train as T
    T.dump(res / f'score_r{a.r}.json', out)
    s = out['summary']
    print(json.dumps({k: s[k] for k in ('n_triggered', 'n_delta_defined', 'observed_delta', 'wins_reduced',
                                        'timing_claim', 'ordering', 'paired')}, indent=1, default=str))
    for n, v in s['predictors'].items():
        print(n, 'median |err| delta', v['median_abs_err'], 'n_pred', v['n_predicted'])


if __name__ == '__main__':
    main()
