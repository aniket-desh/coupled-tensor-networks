"""Secondary and exploratory readouts quoted in README.md, from saved held-out results only.

Preregistered secondary (PREREG section 6): observed D_gamma - D_1 at t = 1, 2, 5 (updates 20, 40, 100) beside the
initial-rate extrapolation t (dD_gamma/dt(0) - dD_1/dt(0)) on the 262,144-draw rate bank, and T_gamma / T_1 beside
dD_1/dt(0) / dD_gamma/dt(0). Exploratory: the largest lead of gamma = 2 over the ordinary arm for t in [5, 20], the sign
at t = 30, the cross-entropy spread at the three clones' own crossings, Delta / T_1, and per-run medians (from update 200
on) of the subspace diagnostic. All D in units of D*.

    python -m studies.induction_clones.readouts            # writes held/results/readouts_r{32,64}.json
"""
import json
import os

import numpy as np

from .prereg import HELDOUT

RES = os.path.join(os.path.dirname(__file__), 'held', 'results')
G = ('0.5', '1.0', '2.0')
ARM = {'0.5': 'g0.5', '1.0': 'g1', '2.0': 'g2'}


def seed_readouts(r, rec, d_star):
    s = rec['seed']
    runs = {g: json.load(open(f'{RES}/arms/r{r}_s{s}_{ARM[g]}.json')) for g in G}
    n = min(len(runs[g]['log']['D']) for g in G)         # arms stop early at different updates
    step = np.array(runs['1.0']['log']['step'][:n])
    D = {g: np.array(runs[g]['log']['D'][:n]) / d_star for g in G}
    rate = {g: rec['rates_D_large'][g] / d_star for g in G}   # dD/dt(0) per unit t = eta x updates
    at = lambda u: int(np.flatnonzero(step == u)[0])
    out = {'seed': s, 'early': {}}
    for g in ('0.5', '2.0'):
        out['early'][g] = {f't{t}': {'obs': float(D[g][at(20 * t)] - D['1.0'][at(20 * t)]), 'rate_pred': t * (rate[g] - rate['1.0'])}
                           for t in (1, 2, 5)}
    T = rec['obs']['T']
    out['time_ratio'] = {g: {'obs': T[g] / T['1.0'], 'rate_pred': rate['1.0'] / rate[g] if rate[g] > 0 else None}
                         for g in ('0.5', '2.0')}
    w = (step >= 100) & (step <= 400)
    out['g2_max_lead_t5_20'] = float((D['2.0'] - D['1.0'])[w].max())
    out['g2_behind_at_t30'] = bool(D['2.0'][at(600)] < D['1.0'][at(600)]) if 600 in step else None
    ce = rec['obs']['ce_at_cross']
    out['ce_spread_at_cross'] = max(ce.values()) - min(ce.values())
    out['delta_over_T1'] = rec['obs']['delta'] / T['1.0']
    out['subspace_median_from_200'] = {}
    for g in G:
        sb = runs[g]['subspace']
        k = np.array(sb['step']) >= 200
        out['subspace_median_from_200'][g] = {q: float(np.median(np.array(sb[q])[k])) for q in ('v_frac', 'disp_frac', 'dD_frac')}
    return out


def summarize(seeds):
    rng = lambda xs: [float(min(xs)), float(max(xs))]
    sub = lambda q: rng([x['subspace_median_from_200'][g][q] for x in seeds for g in G])
    e1 = [x['early']['2.0']['t1'] for x in seeds]
    return {
        'g2_minus_g1_t1_obs': rng([e['obs'] for e in e1]),
        'g2_minus_g1_t1_rate_pred': rng([e['rate_pred'] for e in e1]),
        'g2_behind_at_t1': int(sum(e['obs'] < 0 for e in e1)),
        'g2_max_lead_t5_20': rng([x['g2_max_lead_t5_20'] for x in seeds]),
        'g2_behind_at_t30': sum(bool(x['g2_behind_at_t30']) for x in seeds),
        'ce_spread_at_cross': rng([x['ce_spread_at_cross'] for x in seeds]),
        'delta_over_T1': rng([x['delta_over_T1'] for x in seeds]),
        'delta_over_T1_median': float(np.median([x['delta_over_T1'] for x in seeds])),
        'subspace': {q: sub(q) for q in ('v_frac', 'disp_frac', 'dD_frac')},
        'n': len(seeds),
    }


def main():
    for r in (32, 64):
        sc = json.load(open(f'{RES}/score_r{r}.json'))
        recs = [x for x in sc['seeds'] if x['seed'] in HELDOUT[r] and x.get('obs', {}).get('delta') is not None]
        seeds = [seed_readouts(r, x, sc['d_star']) for x in recs]
        out = {'r': r, 'summary': summarize(seeds), 'seeds': seeds}
        json.dump(out, open(f'{RES}/readouts_r{r}.json', 'w'), indent=1)
        print(r, json.dumps(out['summary']))


if __name__ == '__main__':
    main()
