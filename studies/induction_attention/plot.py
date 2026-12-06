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
    """Pilot trajectories: selective copying D, routing rho (attn2), and the growth-law rate 2g against the measured
    log-slope of D, for every run; plus shift1 and attn1 for comparison."""
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.4))
    for col, model in enumerate(['attn2', 'shift1', 'attn1']):
        for tag, r in _logs(model).items():
            setting = tag.split('_', 2)[2]
            ls = '-' if '_s0_' in tag else '--'
            c = SETCOL[setting]
            ax[0, col].plot(r['t'], r['sel_D'], color=c, ls=ls, lw=1.1, label=f'{setting}, seed {tag.split("_")[1][1:]}')
            if model == 'attn2':
                ax[1, col].plot(r['t'], r['rho'], color=c, ls=ls, lw=1.1)
            else:
                ax[1, col].plot(r['t'], r['g'], color=c, ls=ls, lw=1.1)
        ax[0, col].set(title=model, xlabel='t = lr x step', ylabel='D (selection bank)', yscale='symlog')
        ax[0, col].set_yscale('symlog', linthresh=1e-3)
        ax[0, col].axhline(0.05, color=MUTED, lw=0.8, ls=':')
        ax[1, col].set(xlabel='t', ylabel='routing index rho' if model == 'attn2' else 'gain g')
    ax[1, 0].axhline(0.8, color=MUTED, lw=0.8, ls=':')
    ax[0, 0].legend(fontsize=6.5, loc='upper left')
    fig.tight_layout()
    save(fig, 'fig2_pilot')


if __name__ == '__main__':
    for name in sys.argv[1:] or ['bridge']:
        globals()[name]()
