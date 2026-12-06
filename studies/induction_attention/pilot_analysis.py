"""Stage 4a analysis of the pilot logs and checkpoints (criteria fixed in pilot/EXPERIMENT.md before the run).
Usage: python -m studies.induction_attention.pilot_analysis [--logs DIR] [--ckpts DIR]

Writes results/pilot_analysis.json: per run the crossing times, the per-criterion counts of eligible logs, the
eligible windows, the intervention test at checkpoints, retrospective forecasts, and the per-setting verdict."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ctn import io
from . import tf
from .pilot import RUNS, bank, measure

HERE = Path(__file__).parent
D_STAR, D_MAX = 0.05, 0.01


def load(run_dir):
    recs = [json.loads(l) for l in open(run_dir / 'log.jsonl')]
    meta = json.load(open(run_dir / 'meta.json'))
    return meta, recs


def first_cross(t, x, thr):
    i = np.argmax(x >= thr)
    return float(t[i]) if x[i] >= thr else float('nan')


def slope_back(t, D, i, k=5):
    """Least-squares slope of log D over logs i-k+1..i (nan if any D <= 0)."""
    if i < k - 1 or (D[i - k + 1:i + 1] <= 0).any():
        return float('nan')
    return float(np.polyfit(t[i - k + 1:i + 1], np.log(D[i - k + 1:i + 1]), 1)[0])


def slope_fwd(t, D, i, k=5):
    if i + k > len(D) or (D[i:i + k] <= 0).any():
        return float('nan')
    return float(np.polyfit(t[i:i + k], np.log(D[i:i + k]), 1)[0])


def intervene(ckpt, model_name, banks, gen):
    """Weakened matching (top-mode coordinates of W_Q, W_K times 1/sqrt(10)) at a checkpoint: before/after C, D, rho."""
    m = tf.build(model_name, 0)
    m.load_state_dict(torch.load(ckpt)['model'])
    before = measure(m, banks, gen)
    gn = tf.gain(m, banks['discovery'])
    norm = tf.scale_matching(m, gn['p'], gn['q'], 10 ** -0.5)
    after = measure(m, banks, gen)
    keys = ['sel_C', 'sel_D', 'D_disc', 'rho', 'g']
    return dict(before={k: before.get(k) for k in keys}, after={k: after.get(k) for k in keys}, update_norm=norm)


def analyse_run(run_dir, ckpt_dir, banks, do_intervene=True):
    meta, recs = load(run_dir)
    t = np.array([r['t'] for r in recs])
    C, D, se = (np.array([r[k] for r in recs]) for k in ('sel_C', 'sel_D', 'sel_D_se'))
    u, w, Dtop, Dd = (np.array([r[k] for r in recs]) for k in ('u', 'w', 'D_top', 'D_disc'))
    lam = np.array([r['lam'] for r in recs])
    rho = np.array([r.get('rho', np.nan) for r in recs])
    out = dict(meta=meta, n_logs=len(recs), t_end=float(t[-1]), diverged=(run_dir / 'diverged').exists(),
               T_Dstar=first_cross(t, D, D_STAR), T_D025=first_cross(t, D, 0.25), max_abs_D=float(np.abs(D).max()),
               T_rho08=first_cross(t, rho, 0.8) if meta['model'] == 'attn2' else None)
    i25 = int(np.argmax(D >= 0.25)) if (D >= 0.25).any() else len(D) - 1
    crit = dict(
        copy=np.abs(C - 0.5) <= 0.05,
        routing=(rho >= 0.8) if meta['model'] == 'attn2' else np.ones(len(D), bool),
        small_growing=(D > 3 * se) & (D <= D_MAX) & (np.array([slope_back(t, D, i) for i in range(len(D))]) > 0),
        factors=(u <= 0.5 * u[i25]) & (w <= 0.5 * w[i25]) & (u / w >= 0.5) & (u / w <= 2),
        background=np.abs(Dd - Dtop) <= 0.25 * np.abs(Dd))
    ok = np.logical_and.reduce(list(crit.values()))
    out['criterion_counts'] = {k: int(v.sum()) for k, v in crit.items()}
    out['all_but_intervention_count'] = int(ok.sum())
    # retrospective forecasts from every log with 0 < D < D*: log(D*/D)/lambda against the actual crossing
    fc = []
    for i in range(len(D)):
        if 0 < D[i] < D_STAR and lam[i] > 0 and not math.isnan(out['T_Dstar']):
            fc.append(dict(t=float(t[i]), D=float(D[i]), lam=float(lam[i]), slope_fwd=slope_fwd(t, D, i),
                           pred=float(np.log(D_STAR / D[i]) / lam[i]), actual=out['T_Dstar'] - float(t[i]),
                           eligible_pre_intervention=bool(ok[i]), rho=float(rho[i])))
    out['retro_forecasts'] = fc
    # intervention at saved checkpoints for the logs that pass criteria 1-4 (and, for context, a few others)
    steps = [recs[i]['step'] for i in np.flatnonzero(ok)]
    ck_every = meta['ckpt_every']
    cands = sorted({s - s % ck_every for s in steps})
    iv = {}
    if do_intervene:
        gen = torch.Generator().manual_seed(7)
        for s in cands:
            f = Path(ckpt_dir) / f'ckpt_{s}.pt'
            if f.exists():
                iv[s] = intervene(f, meta['model'], banks, gen)
    out['intervention'] = iv

    def iv_ok(r):
        b, a = r['before'], r['after']
        rho_ok = b['rho'] is None or abs(a['rho'] - b['rho']) <= 0.02
        return b['D_disc'] > 0 and a['D_disc'] <= b['D_disc'] / 5 and abs(a['sel_C'] - b['sel_C']) <= 0.02 and rho_ok
    iv_pass = {s: iv_ok(r) for s, r in iv.items()}
    out['intervention_pass'] = iv_pass
    # eligible logs: criteria 1-4, and the nearest earlier checkpoint passed the intervention test
    elig = np.array([ok[i] and iv_pass.get(recs[i]['step'] - recs[i]['step'] % ck_every, False) for i in range(len(D))])
    runs, cur = [], 0
    for e in elig:
        cur = cur + 1 if e else 0
        runs.append(cur)
    out['eligible_count'] = int(elig.sum())
    out['longest_eligible_run'] = int(max(runs) if runs else 0)
    out['eligible_steps'] = [recs[i]['step'] for i in np.flatnonzero(elig)]
    return out


def main(logs, ckpts):
    banks = {k: bank(k) for k in ('discovery', 'selection')}
    res = dict(criteria='pilot/EXPERIMENT.md', runs={}, settings={})
    for d in sorted(Path(logs).glob('*/log.jsonl')):
        tag = d.parent.name
        r = analyse_run(d.parent, Path(ckpts) / tag, banks, do_intervene=tag.startswith('attn2'))
        res['runs'][tag] = r
        print(tag, {k: r[k] for k in ('T_Dstar', 'T_D025', 'T_rho08', 'max_abs_D', 'criterion_counts',
                                       'all_but_intervention_count', 'eligible_count', 'longest_eligible_run')}, flush=True)
    for tag, r in res['runs'].items():
        if not tag.startswith('attn2'):
            continue
        key = tag.split('_', 2)[2]  # lr..._init...
        res['settings'].setdefault(key, []).append(r['longest_eligible_run'] >= 3)
    res['settings'] = {k: dict(seeds_with_window=v, eligible=len(v) >= 2 and all(v)) for k, v in res['settings'].items()}
    res['passes'] = any(v['eligible'] for v in res['settings'].values())
    res['attn2_reaching_onset'] = sum(not math.isnan(r['T_Dstar']) for k, r in res['runs'].items() if k.startswith('attn2'))
    io.save_json(HERE / 'results' / 'pilot_analysis.json', res)
    print('settings', res['settings'], 'passes', res['passes'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--logs', default=str(HERE / 'pilot' / 'results' / 'pilot'))
    ap.add_argument('--ckpts', default=str(RUNS))
    a = ap.parse_args()
    main(a.logs, a.ckpts)
