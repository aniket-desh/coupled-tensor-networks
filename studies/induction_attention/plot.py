"""Figures from saved results only. Usage: python -m studies.induction_attention.plot [bridge ...]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ctn import io

HERE = Path(__file__).parent
RES, FIG = HERE / 'results', HERE / 'figures'
COL = dict(ttn='#2a78d6', head_qk='#eb6834', head_beta='#1baf7a')
LAB = dict(ttn='three-core TTN', head_qk=r'head, $\beta=w_Qw_K$', head_beta=r'head, trained $\beta$')
INK, MUTED = '#0b0b0b', '#52514e'
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'legend.frameon': False, 'lines.linewidth': 1.6})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(FIG / f'{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def bridge():
    s = io.load_json(RES / 'bridge' / 'summary.json')
    d0 = np.array(s['D0'])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for name, r in s['models'].items():
        c = COL[name]
        ax[0].plot(d0, r['ode_T_Dstar'], color=c, label=LAB[name])
        ax[0].plot(d0, r['gd_T_Dstar']['0.005'], 'o', ms=4, mfc='none', mew=0.9, color=c)
        ax[1].plot(d0[:-1], r['ode_decade_diff'], color=c, label=LAB[name])
        ax[1].plot(d0[:-1], r['gd_decade_diff']['0.01'], 's', ms=3.5, mfc='none', mew=0.8, color=c)
        ax[1].plot(d0[:-1], r['gd_decade_diff']['0.005'], 'o', ms=4, mfc='none', mew=0.9, color=c)
        ax[1].axhline(r['limit_brief'], color=c, lw=0.8, ls=':')
    ax[0].set(xscale='log', xlabel=r'seed $D_0$', ylabel=r'time to $D_*=0.05$')
    ax[0].legend(loc='upper right', fontsize=7.5)
    ax[1].set(xscale='log', xlabel=r'$D_0$', ylabel=r'$T(D_0/10)-T(D_0)$')
    ax[1].text(0.02, 0.97, 'lines: ODE forecast; dotted: small-seed limit\n'
               r'squares: GD $\eta=0.01$; circles: GD $\eta=0.005$', transform=ax[1].transAxes,
               va='top', fontsize=7, color=MUTED)
    ax[1].set_ylim(-0.1, 2.9)
    save(fig, 'fig1_bridge')


def _logs(model):
    import json
    out = {}
    for f in sorted((HERE / 'pilot' / 'results' / 'pilot').glob(f'{model}_*/log.jsonl')):
        recs = [json.loads(l) for l in open(f)]
        out[f.parent.name] = {k: np.array([r.get(k, np.nan) for r in recs], float) for k in recs[0]}
    return out


SETCOL = {'lr0.1_init1': '#2a78d6', 'lr0.25_init1': '#eb6834', 'lr0.1_init0.3': '#1baf7a', 'lr0.25_init0.3': '#6250d6'}


def pilot():
    """Pilot trajectories (top) and the two post hoc diagnostics (bottom): routing against selective copying in the
    two-layer model, and the measured growth rate of D against the law's lambda = 2g."""
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 5.8))
    for col, model in enumerate(['attn2', 'shift1', 'attn1']):
        for tag, r in _logs(model).items():
            setting = tag.split('_', 2)[2]
            ls = '-' if '_s0_' in tag else '--'
            ax[0, col].plot(r['t'], r['sel_D'], color=SETCOL[setting], ls=ls, lw=1.1,
                            label=f'{setting.replace("_", ", ")}, seed {tag.split("_")[1][1:]}')
            if model == 'attn2' and 'init1' in tag:
                ax[1, 0].plot(np.clip(r['sel_D'], 1e-4, None), r['rho'], color=SETCOL[setting], ls=ls, lw=1.1)
        ax[0, col].set_yscale('symlog', linthresh=1e-3)
        ax[0, col].set(title={'attn2': 'two-layer (attn2)', 'shift1': 'shifted-key control (shift1)',
                              'attn1': 'one-layer comparator (attn1)'}[model], xlabel='t = lr x step',
                       ylabel='selective copying D')
        ax[0, col].axhline(0.05, color=MUTED, lw=0.8, ls=':')
    ax[0, 0].set_xlim(0, 3000)
    h, l = ax[0, 0].get_legend_handles_labels()
    ax[0, 2].legend(h, l, fontsize=6, loc='center right')
    ax[1, 0].set(xscale='log', xlabel='D (attn2, init 1)', ylabel=r'routing index $\rho$')
    ax[1, 0].axhline(0.8, color=MUTED, lw=0.8, ls=':')
    ax[1, 0].axvspan(1e-4, 0.01, color='#e8e7e2', zorder=0)
    ax[1, 0].text(0.0012, 0.9, 'D <= 0.01', fontsize=7, color=MUTED)
    ph = io.load_json(RES / 'pilot_posthoc.json')['runs']
    lim = [1e-4, 0.2]
    for tag, r in ph.items():
        if 'rows' not in r:
            continue
        rows = [x for x in r['rows'] if x['slope'] == x['slope'] and x['slope'] > 0]
        mk = 'o' if tag.startswith('shift1') else '^'
        c = SETCOL[tag.split('_', 2)[2]]
        ax[1, 1].plot([x['lam'] for x in rows], [x['slope'] for x in rows], mk, ms=3, mfc='none', mew=0.6, color=c)
        ax[1, 2].plot([x['actual'] for x in rows], [x['pred'] for x in rows], mk, ms=3, mfc='none', mew=0.6, color=c)
    ax[1, 1].plot(lim, lim, color=INK, lw=0.8)
    ax[1, 1].set(xscale='log', yscale='log', xlim=lim, ylim=lim, xlabel=r'law: $\lambda = 2g$',
                 ylabel='measured d log D / dt (next 5 logs)')
    ax[1, 1].text(0.03, 0.97, 'circles: shift1   triangles: attn2', transform=ax[1, 1].transAxes, va='top',
                  fontsize=7, color=MUTED)
    ax[1, 2].plot([1, 5000], [1, 5000], color=INK, lw=0.8)
    ax[1, 2].set(xscale='log', yscale='log', xlabel='actual time to D* = 0.05', ylabel=r'forecast $\log(D_*/D)/\lambda$')
    fig.tight_layout()
    save(fig, 'fig2_pilot')


if __name__ == '__main__':
    for name in sys.argv[1:] or ['bridge']:
        globals()[name]()
