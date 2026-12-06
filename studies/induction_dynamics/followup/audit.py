"""Stage 0 of the follow-up: old against corrected values for BRIEF.md section 1, from saved results only.

    python -m studies.induction_dynamics.followup.audit       -> followup/results/stage0/audit.json

Reads the first round's published records (results/, results/forecasts/, seq/results/) and, for the toy rerun, the
versioned working output followup/results/toy/ (python -m studies.induction_dynamics.experiments). Writes nothing
outside followup/results/stage0/.

  1. reproduction gate: t90 per seed with the matching seed's Bayes reference, and the gate verdict
  3. step-3 alpha stability: measurements without a stable alpha (all were stable)
  4. accuracy bounds: largest crossing error per experiment and step size, absolute and relative, for both
     crossing conventions; nominee counts with their candidate denominators
  5. asserted comparisons in the published checks.json against diagnostics
  toy: the rerun's forecasts and training records against the published ones (largest absolute difference)
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RES, FC, SEQ = STUDY / 'results', STUDY / 'results' / 'forecasts', STUDY / 'seq' / 'results'
OUT = HERE / 'results' / 'stage0'
TOY = HERE / 'results' / 'toy'


def load(p):
    return json.load(open(p))


def gate():
    from studies.induction_dynamics.seq import train as Tr
    out = {}
    for s in range(3):
        rg = load(SEQ / f'regen_s{s}.json')
        cmp = Tr.compare(rg['log'], s)
        out[s] = dict(t90_published=rg['compare']['t90_regen'], t90_corrected=cmp['t90_regen'],
                      bayes_acc_published=Tr.bayes_diag(0)['acc'], bayes_acc_corrected=cmp['bayes_ref']['acc'],
                      gate_published=rg['gate']['passed'], gate_corrected=Tr.gate(cmp)['passed'],
                      t90_window=Tr.gate(cmp)['t90_window'], loss_outside=Tr.gate(cmp)['loss_outside'])
    return out


def crossing_errors():
    """Every forecast-versus-GD crossing pair in E2, E3, E5, grouped by experiment and eta."""
    rows = []
    f2, g2 = load(FC / 'e2.json'), load(RES / 'e2.json')
    for k, r in g2['runs'].items():
        a = f2['arms'][r['arm']]
        for nm, key in (('copy', 'copy_half_time'), ('induction', 'induction_half_time')):
            rows.append(dict(exp='E2', eta=r['eta'], what=f"{r['arm']} {nm}", ode=a[key], gd=r[nm]))
    f3, g3 = load(FC / 'e3.json'), load(RES / 'e3.json')
    for r in g3['runs']:
        c = next(c for c in f3['clones'] if c['d'] == r['d'] and c['gamma'] == r['gamma'])
        rows.append(dict(exp='E3', eta=r['eta'], what=f"d={r['d']:g} gamma={r['gamma']:g} I=1", ode=c['ode_time_to_I1'],
                         gd=r['time_to_I1']))
    f5, g5 = load(FC / 'e5.json'), load(RES / 'e5.json')
    eta5 = g5['eta']
    for name, r in g5['runs'].items():
        if name == 'independent':
            ode = [f5['independent']['copy_half_time'], f5['independent']['induction_half_time']]
        else:
            p, mode = name[1:].split('_')
            ode = f5['p_arms'][p]['constant' if mode == 'const' else 'switched']
        for i, nm in enumerate(('copy', 'induction')):
            rows.append(dict(exp='E5', eta=eta5, what=f'{name} {nm}', ode=ode[i], gd=r[nm]))
    for r in rows:
        for conv in ('first_sampled', 'interp'):
            r[f'abs_{conv}'] = abs(r['gd'][conv] - r['ode'])
            r[f'rel_{conv}'] = r[f'abs_{conv}'] / r['ode']
    return rows


def bounds(rows):
    out = {}
    for conv in ('first_sampled', 'interp'):
        tab = {}
        for r in rows:
            k = f"{r['exp']} eta={r['eta']:g}"
            t = tab.setdefault(k, dict(max_abs=0.0, max_rel=0.0, n=0))
            t['n'] += 1
            if r[f'abs_{conv}'] > t['max_abs']:
                t['max_abs'], t['argmax_abs'] = r[f'abs_{conv}'], r['what']
            if r[f'rel_{conv}'] > t['max_rel']:
                t['max_rel'], t['argmax_rel'] = r[f'rel_{conv}'], r['what']
        at005 = [r for r in rows if r['eta'] == 0.005]
        tab['E2+E3+E5 eta=0.005'] = dict(max_abs=max(r[f'abs_{conv}'] for r in at005),
                                         max_rel=max(r[f'rel_{conv}'] for r in at005), n=len(at005))
        out[conv] = tab
    return out


def nominee_counts():
    """At each (seed, checkpoint), the held-out equal-norm response (smallest stable alpha) against three rules:
    the historical nominee (largest P_b among 11 candidates), always the root, and the all-block rule (largest
    discovery s_b = P_b / ||grad_b C|| over all 31 blocks). Each is scored against the held-out equal-norm winner
    over its own candidate pool and over all 31 blocks."""
    from studies.induction_dynamics.seq import summarize as S
    cases = []
    for s in range(3):
        nom, pul = load(SEQ / f'nomination_s{s}.json'), load(SEQ / f'pulse_s{s}.json')
        s3 = S.step3(nom, pul)
        for ck, r in s3.items():
            EN, prod = r['equal_norm'], nom['per_ckpt'][ck]['products']
            win11, win31 = max(S.CAND, key=EN.get), max(S.ALL, key=EN.get)
            hist = nom['per_ckpt'][ck]['nomination']['nominated']
            allb = max(S.ALL, key=lambda b: prod[b]['s'])
            cases.append(dict(seed=s, step=int(ck), valid=r['valid'], historical=hist, all_block=allb,
                              heldout_winner_11=win11, heldout_winner_31=win31,
                              historical_wins_11=hist == win11, historical_wins_31=hist == win31,
                              root_wins_11=win11 == 'C', root_wins_31=win31 == 'C', all_block_wins_31=allb == win31,
                              EN_top3_31=sorted(S.ALL, key=lambda b: -EN[b])[:3]))
    n = len(cases)
    tally = {k: f"{sum(c[k] for c in cases)}/{n}" for k in ('historical_wins_11', 'historical_wins_31', 'root_wins_11',
                                                             'root_wins_31', 'all_block_wins_31')}
    return dict(cases=cases, tally=tally, n_invalid=sum(not c['valid'] for c in cases))


def check_count():
    old = load(RES / 'checks.json')
    diag = [k for k in ('e1_asym_C', 'e1_asym_D') if k in old['checks']]
    new = load(TOY / 'checks.json') if (TOY / 'checks.json').exists() else None
    same = None
    if new:
        same = max(abs(new['checks'][k] - v) for k, v in old['checks'].items()
                   if k not in diag + ['n_checks', 'n_failed'])
    return dict(published_n_checks=old['checks']['n_checks'], published_diagnostics_counted=diag,
                published_asserted=old['checks']['n_checks'] - len(diag),
                corrected_asserted=new['n_checks'] if new else None, corrected_failed=new['n_failed'] if new else None,
                new_checks=sorted(set(new['checks']) - set(old['checks'])) if new else None,
                max_abs_diff_shared_checks=same)


def toy_rerun():
    """Largest absolute difference between the rerun (followup/results/toy) and the published records, over every
    numeric leaf of the JSON records and every array of the npz archives they share."""
    if not (TOY / 'e5.json').exists():
        return None

    def leaves(x, pre=''):
        if isinstance(x, dict):
            for k, v in x.items():
                yield from leaves(v, f'{pre}/{k}')
        elif isinstance(x, list):
            for i, v in enumerate(x):
                yield from leaves(v, f'{pre}[{i}]')
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            yield pre, float(x)

    out = {}
    for sub, d_old, d_new in (('forecasts', FC, TOY / 'forecasts'), ('results', RES, TOY)):
        for name in ('e2', 'e3', 'e4', 'e5'):
            if not (d_old / f'{name}.json').exists():
                continue
            a, b = dict(leaves(load(d_old / f'{name}.json'))), dict(leaves(load(d_new / f'{name}.json')))
            common = [k for k in a if k in b]
            diffs = [abs(a[k] - b[k]) for k in common if not (np.isnan(a[k]) and np.isnan(b[k]))]
            rec = dict(n_numbers=len(common), only_published=len(set(a) - set(b)), only_rerun=len(set(b) - set(a)),
                       max_abs_diff=max(diffs) if diffs else 0.0)
            if (d_old / f'{name}.npz').exists():
                za, zb = np.load(d_old / f'{name}.npz'), np.load(d_new / f'{name}.npz')
                ks = [k for k in za.files if k in zb.files]
                rec['npz_arrays'], rec['npz_new_arrays'] = len(ks), sorted(set(zb.files) - set(za.files))
                rec['npz_max_abs_diff'] = max(float(np.nanmax(np.abs(za[k] - zb[k]))) if za[k].shape == zb[k].shape
                                              else float('inf') for k in ks)
            out[f'{sub}/{name}'] = rec
    return out


def main():
    rows = crossing_errors()
    out = dict(gate=gate(), step3_alpha=nominee_counts()['n_invalid'], crossing_rows=rows, bounds=bounds(rows),
               nominees=nominee_counts(), checks=check_count(), toy_rerun=toy_rerun())
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'audit.json', 'w') as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps({k: out[k] for k in ('gate', 'checks', 'toy_rerun')}, indent=1, default=float))
    print(json.dumps(out['nominees']['tally']))
    for conv, tab in out['bounds'].items():
        print(conv)
        for k, v in tab.items():
            print(f"  {k:22s} max abs {v['max_abs']:.5f} ({v.get('argmax_abs', '')})  max rel {100 * v['max_rel']:.3f}% "
                  f"({v.get('argmax_rel', '')})  n={v['n']}")


if __name__ == '__main__':
    main()
