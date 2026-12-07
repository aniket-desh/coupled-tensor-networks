"""copy_transfer figures, from saved results only. Usage (repository root):
    PYTHONPATH=. python studies/induction_attention/copy_transfer/plot.py [dev fresh]
dev:   development arms (seeds 0-9): D(t) of the three arms per seed, and the gain deficit 1 - g_arm/g_ord over time.
fresh: the preregistered test (seeds 200-219): forecast against observed paired delay, ratio and gain deficit.
Colours and typography are pilot2/plot.py's."""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
FIG = HERE / 'figures'
INK, MUTED = '#0b0b0b', '#52514e'
C_ORD, C_SUB, C_SHAM = '#0b0b0b', '#2a78d6', '#eb6834'
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'legend.frameon': False, 'lines.linewidth': 1.3})
ARMS = (('ordinary', C_ORD, 'ordinary'), ('sub', C_SUB, 'copy term removed'), ('sham', C_SHAM, 'sham'))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(FIG / f'{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def logs(d):
    return [json.loads(l) for l in open(d / 'log.jsonl')]


def dev():
    R = json.load(open(HERE / 'dev_result.json'))['rows']
    root = HERE / 'dev' / 'results' / 'arms'
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.0), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    for r in R:
        for arm, col, lab in ARMS:
            L = logs(root / f"s{r['seed']}_{arm}")
            t = np.array([x['t'] for x in L]); D = np.array([x['selection_D'] for x in L])
            ax[0].plot(t, np.clip(D, 1e-5, None), color=col, lw=0.7, alpha=0.8, label=lab if r['seed'] == 0 else None)
        t = np.array(r['gain_t'])
        m = t <= 0.7 * r['T_ordinary']  # before the ordinary arm's own onset makes its gain take off
        ax[1].plot(t[m] - r['t0'], np.array(r['gain_rel_sub'])[m], '.-', ms=2.5, color=C_SUB, lw=0.8)
        ax[1].plot(t[m] - r['t0'], np.array(r['gain_rel_sham'])[m], '.-', ms=2.5, color=C_SHAM, lw=0.8)
    ax[0].set(yscale='log', ylim=(1e-4, 0.5), xlim=(0, 3000), xlabel='t (gradient-flow units)',
              ylabel='D (selection bank)')
    ax[0].axhline(0.05, color=MUTED, lw=0.6, ls=':')
    ax[0].legend(loc='lower right', fontsize=7)
    ax[1].axhline(0, color=MUTED, lw=0.6)
    ax[1].set(xscale='symlog', xlabel=r'$t - t_0$ (to 0.7 $T_{ord}$)', ylabel=r'$g_{arm}/g_{ord} - 1$ (matching-head gain)',
              ylim=(-0.65, 0.1))
    ax[1].axvspan(0, 20, color=MUTED, alpha=0.12, lw=0)
    ax[1].text(10, 0.05, 'window', ha='center', fontsize=7, color=MUTED)
    x = np.arange(len(R))
    ax[2].bar(x - 0.2, [r['delay_sub'] for r in R], 0.4, color=C_SUB, label='copy term removed')
    ax[2].bar(x + 0.2, [r['delay_sham'] for r in R], 0.4, color=C_SHAM, label='sham')
    ax[2].axhline(0, color=MUTED, lw=0.6)
    ax[2].set(xticks=x, xticklabels=[str(r['seed']) for r in R], xlabel='development seed',
              ylabel=r'paired onset delay at $D_*=0.05$')
    ax[2].legend(loc='upper left', fontsize=7)
    for a, l in zip(ax, 'abc'):
        a.set_title(l, loc='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'fig1_dev_arms')


def fresh():
    res = json.load(open(HERE / 'fresh_result.json'))
    rows = [r for r in res['rows'] if not r['missing']]
    cal = json.load(open(HERE / 'fresh' / 'calibration.json'))['calibration']
    ph = json.load(open(HERE / 'fresh_posthoc.json'))
    consts = dict(delay_sub=(cal['R_const'] - 1) * cal['Trem_const'], R_sub=cal['R_const'], delta_end=cal['delta_const'])
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.1))
    panels = (('delay_sub', 'delay_sub', 'paired delay (time units)'), ('R_sub', 'R_obs', 'R'),
              ('delta_end', 'delta_obs', 'gain deficit at window end'))
    for a, (fk, ok, lab) in zip(ax, panels):
        x = [r['forecast'][fk] for r in rows]
        y = [r[ok] for r in rows]
        a.plot(x, y, 'o', ms=4, mfc='none', color=C_SUB)
        lo, hi = min(x + y), max(x + y)
        pad = 0.08 * (hi - lo)
        a.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, lw=0.7, ls='--')
        a.axvline(consts[fk], color=MUTED, lw=0.6, ls=':')
        a.text(consts[fk], hi + pad, ' constant', fontsize=6.5, color=MUTED, va='top')
        a.set(xlabel=f'forecast {lab} (from the checkpoint)', ylabel=f'observed {lab}')
    a = ax[3]
    x, y = ph['R_from_obs_delta'], ph['R_obs']
    a.plot(x, y, 'o', ms=4, mfc='none', color=C_SUB)
    lo, hi = min(x + y), max(x + y)
    pad = 0.08 * (hi - lo)
    a.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, lw=0.7, ls='--')
    a.set(xlabel=r'$(1-\delta_{measured})^{-p}$, $p$ from development', ylabel='observed R')
    a.text(0.03, 0.97, 'post hoc', transform=a.transAxes, fontsize=7, color=MUTED, va='top')
    for a, l in zip(ax, 'abcd'):
        a.set_title(l, loc='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'fig2_fresh')


if __name__ == '__main__':
    for n in sys.argv[1:] or ['dev']:
        globals()[n]()
