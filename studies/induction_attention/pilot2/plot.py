"""Pilot 2 figures, from saved results only. Usage (repository root):
    PYTHONPATH=. python studies/induction_attention/pilot2/plot.py [fig3 fig4 fig5 ...]
fig3: steps 1-2 (retrain logs, analysis.json); fig4: step 3 (path.json, sgd2.json); fig5: step 4 branches."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ctn import io

HERE = Path(__file__).parent
RES, FIG = HERE / 'results', HERE / 'figures'
LOGS = HERE / 'retrain' / 'results' / 'pilot2'
INK, MUTED = '#0b0b0b', '#52514e'
C_EX, C_OLD, C_SH = '#2a78d6', '#eb6834', '#7a7a7a'
GCOL = dict(layer1='#2a78d6', final_qk='#0b0b0b', final_vo='#1baf7a', emb_readout='#eb6834')
GLAB = dict(layer1='layer 1', final_qk='final Q/K', final_vo='final V/O', emb_readout='embeddings + readout')
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'legend.frameon': False, 'lines.linewidth': 1.3})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(FIG / f'{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def logs(pattern):
    out = {}
    for d in sorted(LOGS.glob(pattern)):
        R = [json.loads(l) for l in open(d / 'log.jsonl')]
        out[d.name] = {k: np.array([r.get(k, np.nan) for r in R], float) for k in R[0] if k != 'val'}
    return out


def fig3():
    A = io.load_json(RES / 'analysis.json')
    ex, old, sh = logs('attn2_s*_lr0.1_init1_exch'), logs('attn2_s*_lr0.1_init1_old'), logs('shift1_s*_exch')
    fig, ax = plt.subplots(1, 4, figsize=(11.5, 2.7))
    for L, c, ls in ((ex, C_EX, '-'), (old, C_OLD, '--'), (sh, C_SH, '-')):
        for a in L.values():
            ax[0].plot(a['t'], np.clip(a['sel_D'], 1e-5, None), color=c, ls=ls, lw=0.8, alpha=0.8)
    ax[0].set_yscale('log'); ax[0].set_ylim(1e-4, 0.6); ax[0].set_xlim(0, 2200)
    ax[0].axhline(0.05, color=MUTED, lw=0.6, ls=':')
    ax[0].set_xlabel('t (gradient-flow units)'); ax[0].set_ylabel('D (exchangeable bank)')
    ax[0].plot([], [], color=C_EX, label='attn2, new sampler'); ax[0].plot([], [], color=C_OLD, ls='--', label='attn2, old sampler')
    ax[0].plot([], [], color=C_SH, label='shift1, init 0.3'); ax[0].legend(loc='lower right', fontsize=7)
    S = A['summary']
    groups = [('attn2_lr0.1_init1_exch', 'attn2\nnew', C_EX), ('attn2_lr0.1_init1_old', 'attn2\nold', C_OLD),
              ('attn2_lr0.25_init1_exch', 'attn2 lr .25\nnew', C_EX), ('shift1_lr0.1_init0.3_exch', 'shift1\nnew', C_SH),
              ('shift1_lr0.1_init0.3_old', 'shift1\nold', C_SH)]
    for i, (k, lab, c) in enumerate(groups):
        y = [v for v in S[k]['slope_over_2g_floor_0.001'] if v is not None]
        ax[1].plot(np.full(len(y), i) + np.linspace(-0.15, 0.15, len(y)), y, 'o', ms=3.5, mfc='none', color=c)
        y2 = [v for v in S[k]['forecast_over_actual_floor_0.001'] if v is not None]
        ax[2].plot(np.full(len(y2), i) + np.linspace(-0.15, 0.15, len(y2)), y2, 'o', ms=3.5, mfc='none', color=c)
    for a, yl in ((ax[1], 'median measured slope / 2g'), (ax[2], 'median forecast / actual time to D*')):
        a.set_xticks(range(len(groups))); a.set_xticklabels([g[1] for g in groups], fontsize=6.5)
        a.axhline(1, color=MUTED, lw=0.6, ls=':'); a.set_ylabel(yl); a.set_ylim(0, None)
    # step 2: against D, for the new-sampler attn2 runs
    for a in ex.values():
        m = a['sel_D'] > 3e-4
        D = a['sel_D'][m]
        ax[3].plot(D, a['rho_tm'][m], color=C_EX, lw=0.8)
        ax[3].plot(D, a['rho'][m], color=C_OLD, lw=0.8)
        ax[3].plot(D, np.clip(a['dD_patch_m'][m] / D, 0, 2) / 2, color='#1baf7a', lw=0.8)
    ax[3].set_xscale('log'); ax[3].axvline(0.05, color=MUTED, lw=0.6, ls=':'); ax[3].set_ylim(0.4, 1.0)
    ax[3].set_xlabel('D'); ax[3].set_ylabel('index')
    ax[3].plot([], [], color=C_EX, label=r'$\rho_{tm}$ (key vs key, all members)')
    ax[3].plot([], [], color=C_OLD, label=r"pilot 1's $\rho$ (key vs filler)")
    ax[3].plot([], [], color='#1baf7a', label=r'patching $\Delta D/D$ (/2)')
    ax[3].legend(loc='upper left', fontsize=6.5)
    for a, l in zip(ax, 'abcd'):
        a.set_title(l, loc='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'fig3_steps12')


def fig4():
    P = io.load_json(RES / 'path.json')
    sets = [('attn2_s{}_lr0.1_init1_exch', range(10), 'attn2, new sampler'), ('attn2_s{}_lr0.1_init1_old', range(6), 'attn2, old'),
            ('shift1_s{}_lr0.1_init0.3_exch', range(4), 'shift1')]
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.9), gridspec_kw=dict(width_ratios=[2.2, 1]))
    x, ticks, labs = 0, [], []
    for pat, seeds, name in sets:
        for s in seeds:
            r = P['runs'].get(pat.format(s))
            if r is None:
                continue
            sm = r['summary']
            bot_p = bot_n = 0.0
            for g in ('final_qk', 'layer1', 'final_vo', 'emb_readout'):
                v = sm['coarse_over_int_2gD'][g]
                ax[0].bar(x, v, bottom=bot_p if v >= 0 else bot_n, color=GCOL[g], width=0.8,
                          label=GLAB[g] if x == 0 else None)
                if v >= 0:
                    bot_p += v
                else:
                    bot_n += v
            ax[0].plot(x, sm['dD_over_int_2gD'], 'k_', ms=9, mew=1.6)
            x += 1
        ticks.append(x - len(seeds) / 2 - 0.5); labs.append(name)
        x += 1
    ax[0].axhline(1, color=MUTED, lw=0.6, ls=':'); ax[0].axhline(0, color=MUTED, lw=0.6)
    ax[0].set_xticks(ticks); ax[0].set_xticklabels(labs)
    ax[0].set_ylabel(r'attributed growth / $\int 2gD\,dt$')
    ax[0].legend(fontsize=7, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.02))
    try:
        S2 = io.load_json(RES / 'sgd2.json')
        vals = {g: [] for g in list(GCOL) + ['all']}
        for k, r in S2['runs'].items():
            for g in vals:
                if g in r['s2']:
                    vals[g].append(r['s2'][g]['mean'] / r['fixed'])
        for i, g in enumerate(vals):
            ax[1].plot(np.full(len(vals[g]), i) + np.linspace(-0.2, 0.2, len(vals[g])), vals[g], 'o', ms=3,
                       mfc='none', color=GCOL.get(g, INK))
        ax[1].set_xticks(range(len(vals))); ax[1].set_xticklabels([GLAB.get(g, 'full step') for g in vals], rotation=30, fontsize=6.5)
        ax[1].axhline(0, color=MUTED, lw=0.6); ax[1].set_ylabel(r'second-order SGD term / $2gD$')
    except FileNotFoundError:
        pass
    for a, l in zip(ax, 'ab'):
        a.set_title(l, loc='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'fig4_step3')


def fig5():
    S = io.load_json(HERE / 'step4' / 'dev_scores.json')
    rows = S['rows']
    R = S['R_pred']
    br = HERE / 'step4' / 'dev' / 'results' / 'branches'
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.8))
    r = rows[0]
    for arm, c in (('ctrl', INK), ('frozen', C_EX)):
        L = [json.loads(l) for l in open(br / f"{r['tag']}@{int(round(r['t0'] / 0.1))}_{arm}" / 'log.jsonl')]
        ax[0].plot([x['t'] for x in L], [x['sel_D'] for x in L], color=c, label='control' if arm == 'ctrl' else 'layer 1 frozen')
    tr = [json.loads(l) for l in open(LOGS / r['tag'] / 'log.jsonl')]
    tr = [x for x in tr if x['t'] <= r['t0']]
    ax[0].plot([x['t'] for x in tr], [x['sel_D'] for x in tr], color=MUTED, lw=0.9, label='trunk')
    ax[0].axvline(r['T_forecast_frozen_given_ctrl'], color=C_EX, ls='--', lw=0.8, label='predicted frozen onset')
    ax[0].axvline(r['T_base'], color=C_OLD, ls=':', lw=0.9, label='recent-slope baseline')
    ax[0].axhline(0.05, color=MUTED, lw=0.6, ls=':')
    ax[0].set_yscale('log'); ax[0].set_ylim(5e-4, 0.6); ax[0].set_xlim(r['t0'] - 250, r['T_base'] + 50)
    ax[0].set_xlabel('t'); ax[0].set_ylabel('D'); ax[0].legend(fontsize=6.5, loc='lower right')
    ax[0].set_title(f"seed {r['seed']}, branch at t0 = {r['t0']:.0f}", fontsize=8)
    seeds = [x['seed'] for x in rows]
    ax[1].axhspan(R - 0.10, R + 0.10, color=C_EX, alpha=0.12, lw=0)
    ax[1].axhline(R, color=C_EX, lw=1, label=f'prediction {R:.2f} (band: tolerance of the median)')
    ax[1].axhline(1, color=C_OLD, lw=0.8, ls=':', label='no effect (baseline)')
    ax[1].plot(seeds, [x['R_obs'] for x in rows], 'o', color=INK, ms=4)
    ax[1].set_xlabel('development seed'); ax[1].set_ylabel(r'$R=(T_{frozen}-t_0)/(T_{ctrl}-t_0)$')
    ax[1].set_ylim(0.8, 1.75); ax[1].legend(fontsize=6.5, loc='lower right', bbox_to_anchor=(1.0, 0.18))
    dp, do = [x['delay_pred'] for x in rows], [x['delay_obs'] for x in rows]
    m = max(do) * 1.1
    ax[2].plot([0, m], [0, m], color=MUTED, lw=0.7, ls=':')
    ax[2].plot(dp, do, 'o', color=INK, ms=4)
    ax[2].set_xlim(0, m); ax[2].set_ylim(0, m)
    ax[2].set_xlabel('predicted delay (time units)'); ax[2].set_ylabel(r'observed delay $T_{frozen}-T_{ctrl}$')
    for a, l in zip(ax, 'abc'):
        a.set_title(l, loc='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'fig5_step4')


if __name__ == '__main__':
    for name in sys.argv[1:] or ['fig3']:
        globals()[name]()
