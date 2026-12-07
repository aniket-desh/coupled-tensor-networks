"""Scoring of the copy-specific transfer arms (copy_transfer.py). Usage (repository root):

    python -m studies.induction_attention.copy_transfer_analysis dev     # -> copy_transfer/dev_result.json

Onset T: the first log with D >= D* = 0.05 on the scoring bank, interpolated linearly in log D from the previous log
(pilot2_step4.crossing). Paired delays Delta_arm = T_arm - T_ordinary per seed. An arm that never crosses by its last
log is censored (T = inf); a seed missing an arm is reported as missing.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

from .copy_transfer import CT, D_STAR
from .pilot2_step4 import crossing

ARMS = ('ordinary', 'sub', 'sham')


def load(d):
    d = Path(d)
    if not (d / 'log.jsonl').exists():
        return None
    rows = [json.loads(l) for l in open(d / 'log.jsonl')]
    mod = [json.loads(l) for l in open(d / 'mod.jsonl')] if (d / 'mod.jsonl').exists() else []
    meta = json.load(open(d / 'meta.json'))
    return dict(rows=rows, mod=mod, meta=meta, done=(d / 'done').exists(), failed=(d / 'failed').exists())


def onset(rows, key):
    T = crossing([r['t'] for r in rows], [r[key] for r in rows], D_STAR)
    return math.inf if math.isnan(T) else T


def gain_series(rows):
    return {round(r['t'], 6): r['int_g'] for r in rows if 'int_g' in r}


def score(root, spec, key):
    out = []
    for b in spec['branches']:
        s = b['seed']
        A = {a: load(Path(root) / f's{s}_{a}') for a in ARMS}
        rec = dict(seed=s, t0=b['t0'], missing=[a for a in ARMS if A[a] is None or A[a]['failed']])
        if rec['missing']:
            out.append(rec)
            continue
        T = {a: onset(A[a]['rows'], key) for a in ARMS}
        rec.update({f'T_{a}': T[a] for a in ARMS})
        rec['censored'] = [a for a in ARMS if math.isinf(T[a])]
        rec['delay_sub'] = T['sub'] - T['ordinary']
        rec['delay_sham'] = T['sham'] - T['ordinary']
        # the gain: deficit relative to the ordinary arm at common logged times
        G = {a: gain_series(A[a]['rows']) for a in ARMS}
        common = sorted(set(G['ordinary']) & set(G['sub']) & set(G['sham']))
        rec['gain_t'] = common
        rec['gain_rel_sub'] = [G['sub'][t] / G['ordinary'][t] - 1 for t in common]
        rec['gain_rel_sham'] = [G['sham'][t] / G['ordinary'][t] - 1 for t in common]
        rec['g_ordinary'] = [G['ordinary'][t] for t in common]
        tw = b['t0'] + spec['window_length']
        Cw = {a: next(r[key.replace('_D', '_C')] for r in A[a]['rows'] if r['t'] >= tw - 1e-9) for a in ARMS}
        rec['C_window_end'] = Cw
        for a in ('sub', 'sham'):
            M = A[a]['mod']
            rec[f'mod_{a}'] = dict(n=len(M), max_abs_cos_gC=max(abs(m['v_dot_gC']) for m in M) if a == 'sham' else None,
                                   max_abs_cos_gD=max(abs(m['v_dot_gD']) for m in M) if a == 'sham' else None,
                                   max_norm_ratio_err=max(abs(m['v_norm'] / m['u_norm'] - 1) for m in M),
                                   J1_first=M[0]['J1'], u_first=M[0]['u_norm'], u_last=M[-1]['u_norm'])
        out.append(rec)
    return out


def summarize(rows):
    ok = [r for r in rows if not r['missing']]
    ds = np.array([r['delay_sub'] for r in ok])
    dh = np.array([r['delay_sham'] for r in ok])
    med_sub = float(np.median(ds)) if len(ds) else float('nan')
    med_abs_sham = float(np.median(np.abs(dh))) if len(dh) else float('nan')
    same_sign = int(np.sum(np.sign(ds) == np.sign(med_sub))) if len(ds) else 0
    lasting = bool(abs(med_sub) > 2 * med_abs_sham and same_sign >= 8)
    return dict(n=len(rows), n_scored=len(ok), n_missing=len(rows) - len(ok),
                n_censored={a: sum(a in r.get('censored', []) for r in ok) for a in ARMS},
                delay_sub_median=med_sub, delay_sub_range=[float(ds.min()), float(ds.max())] if len(ds) else None,
                delay_sham_median=float(np.median(dh)) if len(dh) else None,
                delay_sham_range=[float(dh.min()), float(dh.max())] if len(dh) else None,
                median_abs_sham=med_abs_sham, n_same_sign_as_median=same_sign, lasting_shift=lasting,
                T_ordinary=[r.get('T_ordinary') for r in ok])


def dev():
    spec = json.load(open(CT / 'dev' / 'spec.json'))
    rows = score(CT / 'dev' / 'results' / 'arms', spec, 'selection_D')
    res = dict(summary=summarize(rows), rows=rows)
    json.dump(res, open(CT / 'dev_result.json', 'w'), indent=1)
    print(json.dumps(res['summary'], indent=1))
    for r in rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
               if k in ('seed', 't0', 'T_ordinary', 'T_sub', 'T_sham', 'delay_sub', 'delay_sham', 'missing', 'censored')})


if __name__ == '__main__':
    globals()[sys.argv[1]]()
