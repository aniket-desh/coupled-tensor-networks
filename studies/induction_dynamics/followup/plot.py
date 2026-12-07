"""Follow-up figures, from saved results only (followup/results/stage*/ and the protocol run files).

    python -m studies.induction_dynamics.followup.plot [fig7 fig8 fig9 fig10]   -> followup/figures/*.pdf and *.png

fig7  stage 2a: exact paired crossing shifts per pair and per seed, per-update against the first round's 50-update
      grid, with the preregistered +-10-update band
fig8  stage 2a: raw trajectories of one preregistered pair set (seed 0, early-rise checkpoint, stream 0) and the
      growth of every nominated pair's advantage relative to its jump
fig9  stage 3: paired shifts in the primary cells (all 8 seeds), seed means, 90% intervals, per-cell delta_min
fig10 stage 3: growth of the advantage relative to the jump, nominated (Adam, SGD) and dose4 (Adam)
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
    """Primary cells (all 8 model seeds pooled, n = 8 seed means): seed means (filled: seeds 0-2, open: seeds 3-7),
    90% t-interval, and the cell's own +-delta_min band (10 updates under Adam; scaled to SGD's slower time to D*)."""
    s = json.load(open(S3 / 'mech.json'))
    cell = {(r['optimizer'], r['checkpoint'], r['arm'], r['bank']): r for r in s['table'] if r['group'] == 'all seeds'}
    order = [('adam', 'plateau', a, 'held') for a in ('sham', 'control', 'nominated', 'dose4', 'sustained')] + \
            [('adam', 'plateau', 'nominated', b) for b in ('fresh', 'pos1_held')] + \
            [('adam', 'rise', a, 'held') for a in ('sham', 'control', 'nominated', 'gain', 'all_blocks', 'dose4',
                                                  'sustained')] + \
            [('adam', 'rise', 'nominated', b) for b in ('fresh', 'pos1_held')] + \
            [('sgd', 'plateau', a, 'held') for a in ('sham', 'control', 'nominated')] + \
            [('sgd', 'rise', a, 'held') for a in ('sham', 'control', 'nominated', 'gain', 'all_blocks')]
    order = [k for k in order if k in cell]
    new = {'dose4': ' (new condition)', 'sustained': ' (new condition)'}
    bank = {'held': '', 'fresh': ' [fresh fillers]', 'pos1_held': ' [position-1 bank]'}
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(order) + 1.4))
    for i, k in enumerate(order):
        r = cell[k]
        d, dm = r['decision'], r['delta_min']
        c = C1 if k[0] == 'adam' else C2
        ax.fill_between([-dm, dm], i - 0.42, i + 0.42, color=MUTED, alpha=0.13, lw=0)
        seeds = sorted(r['per_seed'], key=int)
        for sd in seeds:
            v = r['per_seed'][sd]['mean']
            if v is None:
                continue
            old = int(sd) <= 2
            ax.plot(v, i, 'o', ms=3.5, color=c, mfc=c if old else 'none', mew=0.8, alpha=0.8)
        if d['lo'] is not None:
            ax.plot([d['lo'], d['hi']], [i, i], color=INK, lw=1.3)
        ax.plot([d['mean']], [i], '|', ms=9, mew=1.5, color=INK)
        ax.text(1.01, i, d['verdict'], transform=ax.get_yaxis_transform(), fontsize=6.5, va='center', color=INK)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(range(len(order)), [f'{o.upper()} {kd}: {a}{new.get(a, "")}{bank[b]}' for o, kd, a, b in order],
                  fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel('paired crossing shift, updates (positive = pulsed arm crosses D* earlier)')
    ax.set_title('Stage 3, all 8 seeds: dots = seed means (filled 0-2, open 3-7), bar = 90% t-interval,\n'
                 f'grey = the cell\'s ±δ_min (Adam 10; SGD {s["delta_min"]["sgd plateau"]:.1f} plateau, '
                 f'{s["delta_min"]["sgd rise"]:.1f} rise); blue Adam, orange SGD', fontsize=8)
    save(fig, 'fig9_stage3')


def fig10():
    """Growth of the pulse's advantage relative to its jump, Delta D(tau)/Delta D(0), held-out bank, every pair (thin)
    and the median over pairs (thick), nominated pulse under Adam and SGD and the dose4 pulse under Adam."""
    s = json.load(open(S3 / 'mech.json'))
    series = [('adam', 'nominated', C1, '-', 'Adam, nominated (ε)'), ('sgd', 'nominated', C2, '-', 'SGD, nominated (ε)'),
              ('adam', 'dose4', C1, '--', 'Adam, dose4 (4ε, new condition)')]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
    for ax, kind in zip(axs, ('plateau', 'rise')):
        for opt, arm, c, ls, lab in series:
            ps = [p for p in s['pairs'] if (p['optimizer'], p['arm'], p['bank'], p['kind']) == (opt, arm, 'held', kind)]
            if not ps:
                continue
            ts = sorted({int(t) for p in ps for t in p['growth']})
            for p in ps:
                g = {int(t): v for t, v in p['growth'].items()}
                ax.plot([t for t in ts if t in g], [g[t] for t in ts if t in g], ls, color=c, lw=0.4, alpha=0.25)
            med = [np.median([p['growth'][str(t)] for p in ps if str(t) in p['growth']]) for t in ts]
            ax.plot(ts, med, ls, color=c, lw=2, label=f'{lab}, median of {len(ps)} pairs')
        ax.axhline(1, color=INK, lw=0.6, ls=':')
        ax.axhline(0, color=INK, lw=0.6)
        ax.set(xscale='log', xlabel='updates after the pulse τ', title=f'{kind} checkpoint')
    axs[0].set_ylabel('ΔD(τ) / ΔD(0)\n(1 = head start kept, 0 = erased)')
    axs[0].set_ylim(-11, 10)
    axs[1].set_ylim(-1.5, 1.5)
    axs[1].legend(frameon=False, fontsize=7, loc='lower left')
    fig.suptitle('Stage 3: the pulse\'s advantage in held-out D, relative to its immediate jump', fontsize=9)
    save(fig, 'fig10_stage3_growth')


if __name__ == '__main__':
    for name in sys.argv[1:] or ['fig7', 'fig8']:
        globals()[name]()
        print('saved', name)
