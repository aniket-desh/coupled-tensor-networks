"""Pilot 2, steps 1-3: analysis of the retrain logs (exploratory, development seeds). Usage (repository root):

    python -m studies.induction_attention.pilot2_analysis [--logs DIR]   -> pilot2/results/analysis.json

Per run:
- step 1: first crossing of D* = 0.05 and of 0.25 (D on the exchangeable selection bank; nan = censored); the local
  rate, i.e. the forward log-slope of D over the next 5 logs divided by lambda = 2g, at logs with floor < D < D*
  before onset, and the retrospective forecast log(D*/D)/lambda over the actual time to D* (as pilot_posthoc.py),
  for floors 0.001, 0.002 and 0.005. Old-sampler runs also get the same numbers computed with D on pilot 1's bank
  (D_old), which is how pilot 1 measured them.
- step 2: rho_tm, attention from the value position to its predecessor and the patching effect dD_patch_m (also as a
  fraction of D) at the first log where D crosses 0.002, 0.005, 0.01, 0.05, 0.25, and pilot 1's rho at the same logs.
- step 3: at pre-onset logs with 0.001 < D < D*, the coarse-group terms of dD/dt as multiples of the fixed-gain rate
  2gD (D on the discovery bank, where the decomposition is computed), the share of each group in dD/dt, the
  self/cross/resid split, the validation (full-gradient step against the predicted sum), and the predicted dD/dt
  against the measured growth of D on the discovery bank along the SGD trajectory (slope over 5 logs vs mean
  predicted rate over the same logs).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from ctn import io
from .pilot_analysis import first_cross, slope_fwd

HERE = Path(__file__).parent
D_STAR = 0.05
FLOORS = (0.001, 0.002, 0.005)
GROUPS = ('layer1', 'final_qk', 'final_vo', 'emb_readout')
FINE = ('L1_qk', 'L1_vo', 'final_qk', 'final_vo', 'tok_emb', 'pos_emb', 'prev_emb', 'readout')


def load(d):
    R = [json.loads(l) for l in open(d / 'log.jsonl')]
    keys = {k for r in R for k in r if k != 'val'}
    a = {k: np.array([r.get(k, np.nan) for r in R], float) for k in keys}
    return json.load(open(d / 'meta.json')), R, a


def med_range(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return dict(n=len(x), median=float(np.median(x)), min=float(x.min()), max=float(x.max())) if len(x) else dict(n=0)


def local_rate(t, D, lam, T, floor):
    if math.isnan(T):
        return dict(n=0)
    ratio, fc = [], []
    for i in range(len(D)):
        if floor < D[i] < D_STAR and t[i] < T:
            s = slope_fwd(t, D, i)
            if not math.isnan(s):
                ratio.append(s / lam[i])
            fc.append(np.log(D_STAR / D[i]) / lam[i] / (T - t[i]))
    return dict(n=len(fc), slope_over_2g=med_range(ratio), forecast_over_actual=med_range(fc))


def at_cross(t, D, a, thr, keys):
    i = int(np.argmax(D >= thr))
    if D[i] < thr:
        return None
    r = dict(t=float(t[i]), D=float(D[i]))
    for k in keys:
        if k in a:
            r[k] = float(a[k][i])
    if 'dD_patch_m' in a:
        r['dD_patch_m_frac'] = float(a['dD_patch_m'][i] / D[i])
    return r


def analyse(d):
    meta, R, a = load(d)
    t, D = a['t'], a['sel_D']
    out = dict(model=meta['model'], seed=meta['seed'], lr=meta['lr'], init=meta['init'], exch=meta['exch'],
               t_end=float(t[-1]), diverged=(d / 'diverged').exists(), T_Dstar=first_cross(t, D, D_STAR),
               T_D025=first_cross(t, D, 0.25))
    # plateau noise: D and its SE on the exchangeable bank vs D_old on pilot 1's bank, at logs before D first
    # exceeds 0.01 (after the first 20 logs, when copying has formed)
    pre = (np.arange(len(D)) >= 20) & (np.cumsum(D >= 0.01) == 0)
    out['plateau'] = dict(n=int(pre.sum()), D_median=float(np.median(D[pre])) if pre.any() else None,
                          D_se_median=float(np.median(a['sel_D_se'][pre])) if pre.any() else None,
                          D_old_median=float(np.median(a['D_old'][pre])) if pre.any() else None,
                          D_old_minus_D_rms=float(np.sqrt(np.mean((a['D_old'][pre] - D[pre]) ** 2))) if pre.any() else None)
    out['step1'] = {f'floor_{f:g}': local_rate(t, D, a['lam'], out['T_Dstar'], f) for f in FLOORS}
    if not meta['exch']:
        T_old = first_cross(t, a['D_old'], D_STAR)
        out['T_Dstar_oldbank'] = T_old
        out['step1_oldbank'] = {f'floor_{f:g}': local_rate(t, a['D_old'], a['lam'], T_old, f) for f in FLOORS}
    keys = ('rho_tm', 'attn_j_prev', 'attn_j_cmp', 'attn_val_pred', 'dD_patch_m', 'dD_patch_o', 'rho', 'attn_prev')
    out['step2'] = {f'D_{thr:g}': at_cross(t, D, a, thr, keys) for thr in (0.002, 0.005, 0.01, 0.05, 0.25)}
    # step 3, on the discovery bank (gD = D there); pre-onset logs with 0.001 < D < D*
    gD, dDdt, lam = a['gD'], a['dDdt'], a['lam']
    T = out['T_Dstar'] if not math.isnan(out['T_Dstar']) else np.inf
    sel = (gD > 0.001) & (gD < D_STAR) & (t < T)
    fixed = lam * gD  # 2 g D
    s3 = dict(n=int(sel.sum()), total_over_2gD=med_range((dDdt / fixed)[sel]))
    for g in GROUPS:
        s3[f'{g}_over_2gD'] = med_range((a[f'gc_{g}_total'] / fixed)[sel])
        s3[f'{g}_share'] = med_range((a[f'gc_{g}_total'] / dDdt)[sel])
        for q in ('self', 'cross', 'resid'):
            s3[f'{g}_{q}_over_2gD'] = med_range((a[f'gc_{g}_{q}'] / fixed)[sel])
    for g in FINE:
        if f'gf_{g}' in a:
            s3[f'fine_{g}_over_2gD'] = med_range((a[f'gf_{g}'] / fixed)[sel])
    # validation: full-gradient step (every fifth log) and the SGD trajectory
    vals = [(r['t'], v['eta'], v['measured'], v['predicted']) for r in R for v in r.get('val', [])]
    for eta in (0.1, 0.01):
        e = [abs(m - p) / abs(p) for (tt, et, m, p) in vals if et == eta and p != 0 and tt < T and tt >= 100 * meta['lr']]
        s3[f'val_relerr_eta{eta:g}'] = med_range(e)
        s3[f'val_relerr_eta{eta:g}_max'] = float(max(e)) if e else None
    traj = []
    for i in np.flatnonzero(sel):
        if i + 5 <= len(t):
            meas = np.polyfit(t[i:i + 5], gD[i:i + 5], 1)[0]
            traj.append(meas / np.mean(dDdt[i:i + 5]))
    s3['sgd_measured_over_predicted'] = med_range(traj)
    out['step3'] = s3
    return out, a


def summarize(runs):
    groups = {}
    for tag, r in runs.items():
        key = f"{r['model']}_lr{r['lr']:g}_init{r['init']:g}_{'exch' if r['exch'] else 'old'}"
        groups.setdefault(key, []).append(r)
    S = {}
    for key, rs in groups.items():
        s = dict(n=len(rs), seeds=[r['seed'] for r in rs], T_Dstar=[r['T_Dstar'] for r in rs],
                 T_D025=[r['T_D025'] for r in rs], censored=sum(math.isnan(r['T_Dstar']) for r in rs))
        for f in FLOORS:
            k = f'floor_{f:g}'
            s[f'slope_over_2g_{k}'] = [r['step1'][k].get('slope_over_2g', {}).get('median') for r in rs]
            s[f'forecast_over_actual_{k}'] = [r['step1'][k].get('forecast_over_actual', {}).get('median') for r in rs]
            if not rs[0]['exch']:
                s[f'oldbank_slope_over_2g_{k}'] = [r['step1_oldbank'][k].get('slope_over_2g', {}).get('median') for r in rs]
                s[f'oldbank_forecast_over_actual_{k}'] = [r['step1_oldbank'][k].get('forecast_over_actual', {}).get('median') for r in rs]
        for g in ('total',) + GROUPS:
            s[f'step3_{g}_over_2gD'] = [r['step3'][f'{g}_over_2gD'].get('median') for r in rs]
        for g in GROUPS:
            s[f'step3_{g}_share'] = [r['step3'][f'{g}_share'].get('median') for r in rs]
        s['step3_sgd_measured_over_predicted'] = [r['step3']['sgd_measured_over_predicted'].get('median') for r in rs]
        s['step3_val_relerr_eta0.01'] = [r['step3']['val_relerr_eta0.01'].get('median') for r in rs]
        S[key] = s
    return S


def main(logs):
    runs = {}
    for d in sorted(Path(logs).glob('*/log.jsonl')):
        r, _ = analyse(d.parent)
        runs[d.parent.name] = r
    S = summarize(runs)
    io.save_json(HERE / 'pilot2' / 'results' / 'analysis.json', dict(note='exploratory, development seeds', summary=S,
                                                                      runs=runs))
    for k, s in S.items():
        print(k, json.dumps({q: v for q, v in s.items()}, default=float))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--logs', default=str(HERE / 'pilot2' / 'retrain' / 'results' / 'pilot2'))
    main(ap.parse_args().logs)
