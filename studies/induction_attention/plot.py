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


if __name__ == '__main__':
    for name in sys.argv[1:] or ['bridge']:
        globals()[name]()
