"""Post hoc descriptions of the pilot, written after pilot_analysis.py returned "does not pass". Nothing here changes
the gate; it explains it. Usage: python -m studies.induction_attention.pilot_posthoc -> results/pilot_posthoc.json

1. Routing at the time selective copying is small and growing (attn2): rho at the logs passing criterion 3, and the
   gap between the D* = 0.05 crossing and the rho = 0.8 crossing.
2. Sensitivity of the background criterion: the preregistered version asks the top singular mode of G to carry 75%
   of D; the alternative asks the whole QK bilinear form D_lin = <G, M> to carry it (|D - D_lin| <= 0.25 |D|), which is
   what "other channels supply little background D" plausibly meant. Counts of logs passing criteria 1-4 either way.
3. The local rate: measured forward log-slope of D over the next 5 logs against lambda = 2g, at logs with
   0.001 < D < 0.05, and the retrospective onset forecast log(D*/D)/lambda against the actual time to D*.
"""
import json
import math
from pathlib import Path

import numpy as np

from ctn import io
from .pilot_analysis import slope_back, slope_fwd

HERE = Path(__file__).parent
LOGS = HERE / 'pilot' / 'results' / 'pilot'


def main():
    pa = io.load_json(HERE / 'results' / 'pilot_analysis.json')
    out = dict(note='post hoc; the gate is pilot_analysis.json', runs={})
    for f in sorted(LOGS.glob('*/log.jsonl')):
        tag = f.parent.name
        if tag.startswith('attn1'):
            continue
        R = [json.loads(l) for l in open(f)]
        a = {k: np.array([r.get(k, np.nan) for r in R], float) for k in R[0]}
        t, D, se, C = a['t'], a['sel_D'], a['sel_D_se'], a['sel_C']
        i25 = int(np.argmax(D >= 0.25)) if (D >= 0.25).any() else len(D) - 1
        sg = (D > 3 * se) & (D <= 0.01) & (np.array([slope_back(t, D, i) for i in range(len(D))]) > 0)
        copy = np.abs(C - 0.5) <= 0.05
        fac = (a['u'] <= 0.5 * a['u'][i25]) & (a['w'] <= 0.5 * a['w'][i25]) & (a['u'] / a['w'] >= 0.5) & (a['u'] / a['w'] <= 2)
        bg_top = np.abs(a['D_disc'] - a['D_top']) <= 0.25 * np.abs(a['D_disc'])
        bg_lin = np.abs(a['D_disc'] - a['D_lin']) <= 0.25 * np.abs(a['D_disc'])
        rout = a['rho'] >= 0.8 if tag.startswith('attn2') else np.ones(len(D), bool)
        r = dict(T_Dstar=pa['runs'][tag]['T_Dstar'], T_rho08=pa['runs'][tag]['T_rho08'],
                 n_small_growing=int(sg.sum()),
                 pass_1to4_prereg=int((copy & rout & sg & fac & bg_top).sum()),
                 pass_1to4_bg_lin=int((copy & rout & sg & fac & bg_lin).sum()),
                 pass_1_3_4a_bg_lin_no_routing=int((copy & sg & fac & bg_lin).sum()),
                 frac_logs_bg_lin_given_small_growing=float(bg_lin[sg].mean()) if sg.any() else None,
                 frac_logs_bg_top_given_small_growing=float(bg_top[sg].mean()) if sg.any() else None)
        if tag.startswith('attn2'):
            r['rho_at_small_growing'] = dict(max=float(np.nanmax(a['rho'][sg])) if sg.any() else None,
                                             median=float(np.nanmedian(a['rho'][sg])) if sg.any() else None)
            if not math.isnan(r['T_Dstar']):
                i = int(np.argmax(D >= 0.05))
                r['rho_at_Dstar'] = float(a['rho'][i])
                r['D_at_rho08'] = float(D[int(np.argmax(a['rho'] >= 0.8))])
        # local rate and retrospective forecasts (only runs that cross D*)
        if not math.isnan(r['T_Dstar']):
            rows = []
            for i in range(len(D)):
                if 0.001 < D[i] < 0.05 and t[i] < r['T_Dstar']:
                    sf = slope_fwd(t, D, i)
                    rows.append(dict(t=float(t[i]), D=float(D[i]), lam=float(a['lam'][i]), slope=sf,
                                     pred=float(np.log(0.05 / D[i]) / a['lam'][i]), actual=r['T_Dstar'] - float(t[i]),
                                     rho=float(a['rho'][i]) if tag.startswith('attn2') else None))
            ratio = np.array([x['slope'] / x['lam'] for x in rows if not math.isnan(x['slope'])])
            err = np.array([x['pred'] / x['actual'] for x in rows])
            r['local_rate'] = dict(n=len(rows), slope_over_lambda_median=float(np.median(ratio)) if len(ratio) else None,
                                   slope_over_lambda_range=[float(ratio.min()), float(ratio.max())] if len(ratio) else None,
                                   pred_over_actual_median=float(np.median(err)) if len(err) else None,
                                   pred_over_actual_range=[float(err.min()), float(err.max())] if len(err) else None)
            r['rows'] = rows
        out['runs'][tag] = r
        print(tag, {k: v for k, v in r.items() if k != 'rows'})
    io.save_json(HERE / 'results' / 'pilot_posthoc.json', out)


if __name__ == '__main__':
    main()
