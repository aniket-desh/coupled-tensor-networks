"""Follow-up figures, from saved results only (followup/results/stage*/ and the protocol run files).

    python -m studies.induction_dynamics.followup.plot [fig7 fig8 fig9]   -> followup/figures/*.pdf and *.png

fig7  stage 2a: exact paired crossing shifts per pair and per seed, per-update against the first round's 50-update
      grid, with the preregistered +-10-update band
fig8  stage 2a: raw trajectories of one preregistered pair set (seed 0, early-rise checkpoint, stream 0) and the
      growth of every nominated pair's advantage relative to its jump
fig9  stage 3: paired shifts by explanation (optimizer, source position, supervision, dose), seed means
Colours: nominee blue, control orange, ordinary and sham grey (no orange-green pairing); every series is labelled.
"""
import json
import sys
from pathlib import Path

import numpy as np

from ctn.style import C1, C2, INK, MUTED, plt
from studies.induction_dynamics.followup import analyze as A

HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
S2 = HERE / 'results' / 'stage2a'
S3 = HERE / 'results' / 'stage3'
COL = dict(nominated=C1, control=C2, ordinary=MUTED, sham=MUTED, secondary='#8e5bd0')
DMIN = A.DELTA_MIN


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(FIG / f'{name}.png', bbox_inches='tight')
    plt.close(fig)


def fig7():
    """Paired shifts t*_ordinary - t*_arm (positive = the pulsed arm crosses earlier)."""
    r = json.load(open(S2 / 'rerun.json'))
    ps = r['pairs']
    groups = [('seeds 0-2 (rerun)', (0, 1, 2)), ('seeds 3-7 (new)', (3, 4, 5, 6, 7))]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, gridspec_kw=dict(width_ratios=[3, 5]))
    for ax, (title, seeds) in zip(axs, groups):
        ax.axhspan(-DMIN, DMIN, color=MUTED, alpha=0.12, lw=0)
        ax.axhline(0, color=INK, lw=0.6)
        for k, seed in enumerate(seeds):
            for a, arm in enumerate(('nominated', 'control')):
                xs = [p for p in ps if p['seed'] == seed and p['arm'] == arm and not p['censored']]
                if not xs:
                    continue
                x0 = k + (a - 0.5) * 0.36
                jit = np.linspace(-0.1, 0.1, len(xs))
                ax.plot(x0 + jit, [p['shift_interp'] for p in xs], 'o', ms=4, color=COL[arm],
                        label=f'{arm}, per update' if k == 0 else None)
                ax.plot(x0 + jit, [p['grid_shift_interp'] for p in xs], 'o', ms=4, mfc='none', mew=0.7,
                        color=COL[arm], alpha=0.6, label=f'{arm}, 50-update grid' if k == 0 else None)
                ax.plot([x0 - 0.15, x0 + 0.15], [np.mean([p['shift_interp'] for p in xs])] * 2, color=INK, lw=1.5)
        ax.set_xticks(range(len(seeds)), [f'seed {s}' for s in seeds])
        ax.set_title(title)
    axs[0].set_ylabel('crossing shift (updates)\npositive = pulsed arm earlier')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.06))
    axs[0].text(-0.45, DMIN, '±10 updates (δ_min)', color=MUTED, fontsize=7, va='bottom')
    fig.suptitle('Stage 2a: paired shifts of the D* crossing, each dot a (checkpoint, stream) pair; bar = seed mean',
                 fontsize=9)
    save(fig, 'fig7_2a_shifts')


def fig8(seed=0, stream=0):
    """Raw trajectories (preregistered choice: seed 0, its early-rise checkpoint, stream 0) and growth ratios."""
    runs = A.proto_runs('rerun_2a')
    r = json.load(open(S2 / 'rerun.json'))
    early = sorted({p['step0'] for p in r['pairs'] if p['seed'] == seed})[1]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for arm in ('ordinary', 'nominated', 'control'):
        k = f's{seed}_{early}_{arm}_adam_stream{stream}'
        if k not in runs:
            continue
        lg = runs[k]['log']
        st, D = np.array(lg['step']), np.array(lg['D'])
        axs[0].plot(st, D, color=COL[arm], lw=1.4, label=arm)
        m = (st >= 1100) & (st <= 1260)
        axs[1].plot(st[m], D[m], '-', color=COL[arm], lw=1.2, label=arm)
        ref = np.array(lg.get('refined_steps', []), int)
        if len(ref):
            sel = np.isin(st, ref)
            axs[1].plot(st[sel], D[sel], 'o', ms=3, color=COL[arm])
    for ax in axs[:2]:
        ax.axhline(A.D_STAR, color=INK, lw=0.6, ls='--')
        ax.set_xlabel('update')
    axs[0].set(ylabel='held-out D', title=f'seed {seed}, branch at {early}, stream {stream}')
    axs[0].text(axs[0].get_xlim()[0], A.D_STAR, ' D* = 1.2576', fontsize=7, va='bottom')
    axs[0].legend(frameon=False, fontsize=8)
    axs[1].set(title='near the crossing (dots: refined to every update)')
    ax = axs[2]
    for p in r['pairs']:
        if p['arm'] != 'nominated' or not p['growth']:
            continue
        g = {int(t): v for t, v in p['growth'].items()}
        ts = sorted(g)
        ax.plot(ts, [g[t] for t in ts], color=C1, lw=0.6, alpha=0.35)
    ax.axhline(1, color=INK, lw=0.6, ls=':')
    ax.axhline(0, color=INK, lw=0.6)
    ax.set(xscale='log', xlabel='updates after the pulse τ', ylabel='ΔD(τ) / ΔD(0)',
           title='nominated pulses, every pair (all seeds)')
    save(fig, 'fig8_2a_trajectories')


def fig9():
    s = json.load(open(S3 / 'mech.json'))
    rows = s['figure_rows']  # [{label, optimizer, checkpoint, group, seed_means, mean, lo, hi}]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.2))
    ax.axvspan(-DMIN, DMIN, color=MUTED, alpha=0.12, lw=0)
    ax.axvline(0, color=INK, lw=0.6)
    for i, rw in enumerate(rows):
        c = C1 if rw['optimizer'] == 'adam' else C2
        ax.plot(rw['seed_means'], [i] * len(rw['seed_means']), 'o', ms=3, color=c, alpha=0.6)
        if rw['lo'] is not None:
            ax.plot([rw['lo'], rw['hi']], [i, i], color=c, lw=1.5)
        ax.plot([rw['mean']], [i], '|', ms=10, color=INK)
    ax.set_yticks(range(len(rows)), [rw['label'] for rw in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel('crossing shift (updates; positive = pulsed arm earlier); dots = seed means, line = 90% t-interval')
    ax.set_title('Stage 3: pulsed against ordinary within each optimizer (blue Adam, orange SGD)', fontsize=9)
    save(fig, 'fig9_stage3')


if __name__ == '__main__':
    for name in sys.argv[1:] or ['fig7', 'fig8']:
        globals()[name]()
        print('saved', name)
