"""Pilot 2, step 4: the layer-1 freeze branch, its prediction, and (if the prediction holds on the development seeds)
the fresh-seed forecast. Usage (repository root):

    python -m studies.induction_attention.pilot2_step4 prereg     # s, R_pred, branch points -> pilot2/step4/*.json
    python -m studies.induction_attention.pilot2_step4 dev        # score the development branches
    python -m studies.induction_attention.pilot2_step4 forecast   # fresh trunks -> numerical forecasts
    python -m studies.induction_attention.pilot2_step4 fresh      # score the fresh seeds against the baseline

The rule (written in pilot2/step4/PREDICTION.md, committed before any branch runs). Step 3 attributes the growth of D
along the SGD path to parameter groups, and the share s of layer 1 (W_Q, W_K, W_V, W_O of the first layer) is stable
through the approach to onset. If the log-growth rate of D is a sum of group contributions and freezing layer 1
removes its contribution without changing the others at the same D, then from a branch point (t0, D0) the frozen arm
needs 1/(1 - s) times as long as the control arm to reach D* = 0.05:
    R = (T_frozen - t0) / (T_ctrl - t0) = 1 / (1 - s),
and its mean log-growth rate between D0 and D* is (1 - s) times the control's.
Crossing time: the first log with D >= D*, interpolated linearly in log D from the previous log.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

from ctn import io

HERE = Path(__file__).parent
P2 = HERE / 'pilot2'
S4 = P2 / 'step4'
LOGS = P2 / 'retrain' / 'results' / 'pilot2'
D_STAR, TRIGGER = 0.05, 0.002
L1 = ['WQ.0', 'WK.0', 'WV.0', 'WO.0']
DEV = [f'attn2_s{s}_lr0.1_init1_exch' for s in range(10)]
FRESH = list(range(100, 120))
TOL_MEDIAN, TOL_SEED, MIN_SEEDS = 0.10, 0.15, 7
HORIZON_AFTER = 1500.0


def crossing(t, D, thr=D_STAR):
    t, D = np.asarray(t, float), np.asarray(D, float)
    i = int(np.argmax(D >= thr))
    if D[i] < thr:
        return float('nan')
    if i == 0 or D[i - 1] <= 0:
        return float(t[i])
    a, b = math.log(D[i - 1]), math.log(D[i])
    return float(t[i - 1] + (t[i] - t[i - 1]) * (math.log(thr) - a) / (b - a))


def layer1_share():
    """Median over the development seeds of layer 1's share of the growth of D along the replayed path, from the
    first log with D >= 0.002 (the branch trigger) to the end of the replay (D >= 0.05)."""
    Pj = io.load_json(P2 / 'results' / 'path.json')
    sh = []
    for tag in DEV:
        rows = Pj['runs'][tag]['rows']
        D = np.array([x['D_replay'] for x in rows])
        a, b = int(np.argmax(D >= TRIGGER)), len(rows) - 1
        tot = sum(rows[b]['cum'][g] - rows[a]['cum'][g] for g in rows[b]['cum'])
        sh.append(sum(rows[b]['cum'][g] - rows[a]['cum'][g] for g in ('L1_qk', 'L1_vo')) / tot)
    return float(np.median(sh)), sh


def prereg():
    s, per = layer1_share()
    R = 1 / (1 - s)
    branches = []
    for tag in DEV:
        Rr = [json.loads(l) for l in open(LOGS / tag / 'log.jsonl')]
        r = next(r for r in Rr if r['sel_D'] >= TRIGGER)
        T = crossing([x['t'] for x in Rr], [x['sel_D'] for x in Rr])
        branches.append(dict(tag=tag, step=r['step'], t0=r['t'], D0=r['sel_D'], horizon=r['t'] + HORIZON_AFTER,
                             trunk_T_Dstar=T))
    pred = dict(s_layer1=s, s_per_seed=per, R_pred=R, rate_ratio_pred=1 - s, tol_median=TOL_MEDIAN,
                tol_seed=TOL_SEED, min_seeds=MIN_SEEDS, D_star=D_STAR, trigger=TRIGGER,
                delay_pred_per_seed={b['tag']: (R - 1) * (b['trunk_T_Dstar'] - b['t0']) for b in branches},
                note='delay_pred_per_seed uses the trunk crossing as the control (the control arm replays the trunk)')
    S4.mkdir(parents=True, exist_ok=True)
    io.save_json(S4 / 'prediction_dev.json', pred)
    io.save_json(S4 / 'spec_dev.json', dict(branches=branches, freeze=L1, horizon=None))
    print(json.dumps({k: v for k, v in pred.items() if k not in ('delay_pred_per_seed',)}, indent=1))
    for b in branches:
        print(b)


def arms(root, tag_step):
    out = {}
    for arm in ('ctrl', 'frozen'):
        f = Path(root) / f'{tag_step}_{arm}' / 'log.jsonl'
        if f.exists():
            out[arm] = [json.loads(l) for l in open(f)]
    return out


def score_pairs(root, branches, Dkey, R_pred):
    rows = []
    for b in branches:
        A = arms(root, f"{b['tag']}@{b['step']}")
        if len(A) < 2:
            rows.append(dict(tag=b['tag'], missing=True))
            continue
        t0 = A['ctrl'][0]['t']
        D0 = A['ctrl'][0][Dkey]
        Tc = crossing([x['t'] for x in A['ctrl']], [x[Dkey] for x in A['ctrl']])
        Tf = crossing([x['t'] for x in A['frozen']], [x[Dkey] for x in A['frozen']])
        R = (Tf - t0) / (Tc - t0) if not (math.isnan(Tf) or math.isnan(Tc)) else float('nan')
        # early log-slope ratio over the first 50 time units after the branch
        def slope(L):
            t = np.array([x['t'] for x in L]); D = np.array([x[Dkey] for x in L])
            m = (t <= t0 + 50) & (D > 0)
            return float(np.polyfit(t[m], np.log(D[m]), 1)[0])
        rows.append(dict(tag=b['tag'], t0=t0, D0=D0, T_ctrl=Tc, T_frozen=Tf, R_obs=R,
                         rate_ratio_obs=(1 / R) if R == R else float('nan'),
                         early_slope_ratio=slope(A['frozen']) / slope(A['ctrl']),
                         in_tol=bool(R == R and abs(R - R_pred) <= TOL_SEED),
                         frozen_t_end=A['frozen'][-1]['t'], frozen_D_end=A['frozen'][-1][Dkey]))
    return rows


def dev(root=None):
    pred = io.load_json(S4 / 'prediction_dev.json')
    spec = io.load_json(S4 / 'spec_dev.json')
    root = root or (S4 / 'dev' / 'results' / 'branches')
    rows = score_pairs(root, spec['branches'], 'sel_D', pred['R_pred'])
    Rs = np.array([r.get('R_obs', float('nan')) for r in rows])
    med = float(np.median(np.where(np.isnan(Rs), np.inf, Rs)))  # a never-crossed frozen arm counts as R = inf
    n_in = sum(r.get('in_tol', False) for r in rows)
    ok = abs(med - pred['R_pred']) <= TOL_MEDIAN and n_in >= MIN_SEEDS
    # the control arm replays the trunk: crossing agreement
    trunk = {b['tag']: b['trunk_T_Dstar'] for b in spec['branches']}
    ctrl_vs_trunk = [r['T_ctrl'] - trunk[r['tag']] for r in rows if 'T_ctrl' in r]
    out = dict(R_pred=pred['R_pred'], R_obs_median=med, n_in_tol=n_in, n=len(rows), passes=bool(ok),
               ctrl_minus_trunk_T=ctrl_vs_trunk, rows=rows)
    io.save_json(S4 / 'dev_result.json', out)
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
    for r in rows:
        print(r)


def forecast():
    """From the fresh trunks (logs up to the trigger only): baseline and forecast onset times for both arms."""
    pred = io.load_json(S4 / 'prediction_dev.json')
    R = pred['R_pred']
    root = S4 / 'fresh' / 'results' / 'trunks'
    rows, branches = [], []
    for s in FRESH:
        d = root / f'attn2_s{s}_lr0.1_init1_exch'
        if not (d / 'trigger').exists():
            rows.append(dict(seed=s, triggered=False))
            continue
        L = [json.loads(l) for l in open(d / 'log.jsonl')]
        t = np.array([x['t'] for x in L]); D = np.array([x['sel_D'] for x in L])
        t0, D0 = float(t[-1]), float(D[-1])
        k = 10  # the last 10 logs (50 time units at a log every 50 steps)
        r0 = float(np.polyfit(t[-k:], np.log(np.clip(D[-k:], 1e-12, None)), 1)[0])
        T_base = t0 + math.log(D_STAR / D0) / r0 if r0 > 0 else float('inf')
        rows.append(dict(seed=s, triggered=True, step=L[-1]['step'], t0=t0, D0=D0, r0=r0,
                         baseline_T_ctrl=T_base, baseline_T_frozen=T_base,
                         forecast_T_ctrl=T_base, forecast_T_frozen=t0 + R * (T_base - t0),
                         forecast_R=R, baseline_R=1.0))
        branches.append(dict(tag=f'attn2_s{s}_lr0.1_init1_exch', step=L[-1]['step'], horizon=t0 + HORIZON_AFTER))
    io.save_json(S4 / 'forecast_fresh.json', dict(rule='PREDICTION.md', R_pred=R, rows=rows))
    io.save_json(S4 / 'spec_fresh.json', dict(branches=branches, freeze=L1, horizon=None, fresh_eval=True))
    for r in rows:
        print(r)


def fresh():
    F = io.load_json(S4 / 'forecast_fresh.json')
    spec = io.load_json(S4 / 'spec_fresh.json')
    R = F['R_pred']
    rows = score_pairs(S4 / 'fresh' / 'results' / 'branches', spec['branches'], 'eval_D', R)
    fc = {f"attn2_s{r['seed']}_lr0.1_init1_exch": r for r in F['rows'] if r.get('triggered')}
    for r in rows:
        f = fc[r['tag']]
        if 'T_frozen' not in r:
            continue
        for arm in ('ctrl', 'frozen'):
            obs = r[f'T_{arm}']
            r[f'err_forecast_{arm}'] = f[f'forecast_T_{arm}'] - obs if obs == obs else float('nan')
            r[f'err_baseline_{arm}'] = f[f'baseline_T_{arm}'] - obs if obs == obs else float('nan')
        r['forecast_closer_frozen'] = bool(r['T_frozen'] == r['T_frozen'] and
                                           abs(r['err_forecast_frozen']) < abs(r['err_baseline_frozen']))
        r['forecast_closer_R'] = bool(r['R_obs'] == r['R_obs'] and abs(r['R_obs'] - R) < abs(r['R_obs'] - 1.0))
    n_trig = sum(r.get('triggered', False) for r in F['rows'])
    Rs = np.array([r.get('R_obs', float('nan')) for r in rows])
    out = dict(R_pred=R, n_seeds=len(FRESH), n_triggered=n_trig, n_pairs=len(rows),
               n_frozen_never_crossed=int(sum(1 for r in rows if r.get('T_frozen', 0) != r.get('T_frozen', 0))),
               n_ctrl_never_crossed=int(sum(1 for r in rows if r.get('T_ctrl', 0) != r.get('T_ctrl', 0))),
               R_obs_median=float(np.median(np.where(np.isnan(Rs), np.inf, Rs))) if len(Rs) else None,
               n_R_in_tol=int(sum(r.get('in_tol', False) for r in rows)),
               n_forecast_closer_frozen_onset=int(sum(r.get('forecast_closer_frozen', False) for r in rows)),
               n_forecast_closer_R=int(sum(r.get('forecast_closer_R', False) for r in rows)),
               median_abs_err_frozen=dict(
                   forecast=float(np.nanmedian([abs(r.get('err_forecast_frozen', np.nan)) for r in rows])),
                   baseline=float(np.nanmedian([abs(r.get('err_baseline_frozen', np.nan)) for r in rows]))),
               median_abs_err_ctrl_baseline=float(np.nanmedian([abs(r.get('err_baseline_ctrl', np.nan)) for r in rows])),
               rows=rows)
    io.save_json(S4 / 'fresh_result.json', out)
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))


def devscore():
    """Post hoc, development seeds only (the fresh-seed phase did not run because the development prediction missed).
    Per seed: the observed ratio R and paired delay T_frozen - T_ctrl next to the prediction's; the absolute onset
    errors of the preregistered forecast rule and of the recent-slope baseline, computed from each trunk's logs up
    to its branch point exactly as the fresh-seed rule would (the trunk logs every 100 steps, so the last 5 logs
    cover the same 50 time units as the rule's 10 logs at 50 steps); and the frozen-arm forecast conditional on the
    observed control onset, t0 + R_pred (T_ctrl - t0). Writes step4/dev_scores.json."""
    pred = io.load_json(S4 / 'prediction_dev.json')
    res = io.load_json(S4 / 'dev_result.json')
    R = pred['R_pred']
    rows = []
    for r in res['rows']:
        L = [json.loads(l) for l in open(LOGS / r['tag'] / 'log.jsonl')]
        L = [x for x in L if x['t'] <= r['t0']]
        t = np.array([x['t'] for x in L[-5:]]); D = np.array([x['sel_D'] for x in L[-5:]])
        r0 = float(np.polyfit(t, np.log(D), 1)[0])
        T_base = r['t0'] + math.log(D_STAR / r['D0']) / r0
        T_fc_frozen = r['t0'] + R * (T_base - r['t0'])
        T_cond = r['t0'] + R * (r['T_ctrl'] - r['t0'])
        rows.append(dict(tag=r['tag'], seed=int(r['tag'].split('_s')[1].split('_')[0]), t0=r['t0'], D0=r['D0'],
                         T_ctrl=r['T_ctrl'], T_frozen=r['T_frozen'], R_obs=r['R_obs'], R_pred=R,
                         delay_obs=r['T_frozen'] - r['T_ctrl'], delay_pred=(R - 1) * (r['T_ctrl'] - r['t0']),
                         r0=r0, T_base=T_base, T_forecast_frozen=T_fc_frozen, T_forecast_frozen_given_ctrl=T_cond,
                         err_baseline_ctrl=T_base - r['T_ctrl'], err_baseline_frozen=T_base - r['T_frozen'],
                         err_forecast_frozen=T_fc_frozen - r['T_frozen'],
                         err_forecast_frozen_given_ctrl=T_cond - r['T_frozen'],
                         forecast_closer_than_baseline_frozen=bool(abs(T_fc_frozen - r['T_frozen']) < abs(T_base - r['T_frozen'])),
                         R_closer_to_pred_than_to_1=bool(abs(r['R_obs'] - R) < abs(r['R_obs'] - 1)),
                         in_tol=r['in_tol'], censored=False, missing=False))
    med = lambda k: float(np.median([abs(x[k]) for x in rows]))
    out = dict(note='post hoc on development seeds 0-9; the preregistered verdict is dev_result.json (missed)',
               n_seeds=10, n_missing=0, n_censored=0, R_pred=R, R_obs_median=float(np.median([x['R_obs'] for x in rows])),
               R_obs_range=[min(x['R_obs'] for x in rows), max(x['R_obs'] for x in rows)],
               delay_obs_median=float(np.median([x['delay_obs'] for x in rows])),
               delay_pred_median=float(np.median([x['delay_pred'] for x in rows])),
               median_abs_err=dict(baseline_ctrl=med('err_baseline_ctrl'), baseline_frozen=med('err_baseline_frozen'),
                                   forecast_frozen=med('err_forecast_frozen'),
                                   forecast_frozen_given_ctrl=med('err_forecast_frozen_given_ctrl')),
               n_forecast_closer_than_baseline_frozen=sum(x['forecast_closer_than_baseline_frozen'] for x in rows),
               n_R_closer_to_pred_than_to_1=sum(x['R_closer_to_pred_than_to_1'] for x in rows),
               n_in_tol=sum(x['in_tol'] for x in rows), rows=rows)
    io.save_json(S4 / 'dev_scores.json', out)
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
    for x in rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in x.items()
               if k in ('seed', 't0', 'T_ctrl', 'T_frozen', 'R_obs', 'delay_obs', 'delay_pred', 'T_base',
                        'err_baseline_ctrl', 'err_baseline_frozen', 'err_forecast_frozen', 'err_forecast_frozen_given_ctrl')})


if __name__ == '__main__':
    globals()[sys.argv[1]]()
