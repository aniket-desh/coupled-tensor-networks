"""Figures of the clone experiment, from saved results only.

    PYTHONPATH=. python -m studies.induction_clones.plot [--res studies/induction_clones/held/results]

fig1_clones   width 32 (left) and width 64 (right). Top: the preregistered figure seed, D on its fork's banks against
              updates after the fork: the forecast D(t) of the reduced model (lines, discovery bank, t / eta), the
              actual SGD runs (scoring bank; thin = logged, thick = the preregistered 21-log moving average), D* and
              the crossings. Bottom: predicted against observed paired delay T_1/2 - T_2 for every held-out seed, with
              the identity line, the strongest timing baseline, and the seeds where a predictor gave no crossing.
fig2_matched  D against held-out cross-entropy along the actual runs (every triggered seed; figure seed bold).
fig3_subspace the share of the actual full-batch velocity (and of the displacement) inside the checkpoint's
              nine-direction subspace, along the arms (diagnostic; never used by a forecast).
Colours and typography follow studies/induction_post/plot.py (gamma = 1/2 orange, 1 black, 2 blue)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from studies.induction_clones import analyze as A
from studies.induction_clones import clones as K
from studies.induction_clones import prereg as P

HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
INK, MUTED = '#0b0b0b', '#52514e'
C_EX, C_OLD, C_SH, C_GR = '#2a78d6', '#eb6834', '#7a7a7a', '#1baf7a'
COL = {'0.5': C_OLD, '1.0': INK, '2.0': C_EX}
LAB = {'0.5': r'$\gamma=\frac{1}{2}$', '1.0': r'$\gamma=1$', '2.0': r'$\gamma=2$'}
ARM = {'0.5': 'g0.5', '1.0': 'g1', '2.0': 'g2'}
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'legend.frameon': False, 'lines.linewidth': 1.3})
NICE = {'reduced': 'nine-coordinate model', 'linear': 'linearized model', 'slope': 'initial-slope extrapolation',
        'shared': 'shared onset (0)', 'w32': 'width-32 median'}


def load(p):
    return json.load(open(p))


def fig_seed(r, score):
    trig = [x['seed'] for x in score['seeds'] if x.get('obs')]
    return next((s for s in P.FIG_SEEDS[r] if s in trig), None)


def panel_traj(ax, r, res, score):
    s = fig_seed(r, score)
    if s is None:
        ax.text(0.5, 0.5, 'no triggered seed', transform=ax.transAxes, ha='center')
        return
    fc = load(res / 'forecasts' / f'r{r}_s{s}.json')
    ds = K.D_STAR
    xmax = 0
    for g in ('0.5', '1.0', '2.0'):
        run = load(res / 'arms' / f'r{r}_s{s}_{ARM[g]}.json')
        st, D = np.array(run['log']['step']), np.array(run['log']['D']) / ds
        idx, sm = A.smooth(D, P.W)
        ax.plot(st, D, color=COL[g], lw=0.5, alpha=0.35)
        ax.plot(st[idx], sm, color=COL[g], lw=1.5)
        T = A.crossing(run, P.W)
        if T is not None:
            ax.plot([T], [1.0], 'o', ms=4.5, color=COL[g], zorder=5)
            xmax = max(xmax, T)
        f = fc['flows'][g]
        ax.plot(np.array(f['t']) / P.ETA, np.array(f['D']) / ds, color=COL[g], lw=1.2, ls='--')
    xmax = 1.25 * xmax if xmax else P.HORIZON
    ax.axhline(1.0, color=MUTED, lw=0.6, ls=':')
    ax.text(xmax * 0.99, 1.03, r'$D_*$', color=MUTED, ha='right', va='bottom', fontsize=7.5)
    ax.plot([0], [fc['D0'] / ds], 'D', ms=4.5, color=INK, zorder=6, clip_on=False)
    ax.set(xlim=(0, xmax), ylim=(0, 1.35), xlabel='SGD updates after the fork',
           ylabel=r'selective copying $D/D_*$')
    # direct labels at the end of the smoothed curves
    obs = next(x for x in score['seeds'] if x['seed'] == s)['obs']
    ys = {'0.5': 1.24, '1.0': 1.14, '2.0': 1.04}
    for g in ('0.5', '1.0', '2.0'):
        T = obs['T'][g]
        txt = f"{LAB[g]}: {T:.0f}" if T is not None else f"{LAB[g]}: censored"
        ax.text(0.02 * xmax, ys[g], txt, color=COL[g], fontsize=7.2, va='center')
    fmax = max(fc['flows'][g]['D_max'] for g in fc['flows']) / ds
    ax.annotate(f'forecast levels off at {fmax:.2f} $D_*$,\nno crossing by $t=250$', (0.55 * xmax, fmax),
                (0.45 * xmax, 0.13), fontsize=6.8, color=MUTED, arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6))
    ax.set_title(f'width {r}, seed {s}: dashed forecast, solid SGD', fontsize=8.5, loc='left', color=INK)


def panel_delay(ax, r, score):
    S = score['summary']
    seeds = [x for x in score['seeds'] if x.get('obs')]
    scored = [x for x in seeds if x['obs']['delta'] is not None]
    if not scored:
        ax.text(0.5, 0.5, 'no seed with both crossings', transform=ax.transAxes, ha='center')
        return
    base = [n for n in S['predictors'] if n != 'reduced']
    best = min(base, key=lambda n: S['predictors'][n]['median_abs_err'] if S['predictors'][n]['median_abs_err']
               is not None else np.inf)
    shown = ['reduced', best] + (['slope'] if best != 'slope' else [])
    obs = np.array([x['obs']['delta'] for x in scored])
    vals = [abs(v) for v in obs] + [abs(x['pred'][n]['delta']) for x in scored for n in shown
                                    if x['pred'][n]['delta'] is not None]
    L = float(np.clip(max(vals) * 1.15 + 50, 300, 1500))
    ax.fill_between([-L, 0], 0, L, color='#eeeeee', lw=0)
    ax.fill_between([0, L], -L, 0, color='#eeeeee', lw=0)
    ax.text(-0.97 * L, 0.05 * L, 'wrong sign', fontsize=6.6, color=MUTED, va='bottom')
    ax.plot([-L, L], [-L, L], color=MUTED, lw=0.6, ls=':')
    ax.axhline(0, color=MUTED, lw=0.4)
    ax.axvline(0, color=MUTED, lw=0.4)
    rail = 0.93 * L
    ax.axhline(rail, color=MUTED, lw=0.4, ls='--')
    ax.text(0.97 * L, rail + 0.03 * L, 'no crossing forecast', fontsize=6.6, color=MUTED, ha='right', va='bottom')
    style = {'reduced': ('o', INK, INK), best: ('s', C_GR, 'none'), 'slope': ('^', C_SH, 'none')}
    for n in shown:
        mk, col, mfc = style[n]
        pred = [x['pred'][n]['delta'] for x in scored]
        pts = [(o, p) for o, p in zip(obs, pred) if p is not None]
        none = [o for o, p in zip(obs, pred) if p is None]
        lab = f"{NICE[n]}: {len(pts)}/{len(scored)} predicted"
        if S['predictors'][n]['median_abs_err'] is not None and np.isfinite(S['predictors'][n]['median_abs_err']):
            lab += f", median |err| {S['predictors'][n]['median_abs_err']:.0f}"
        ax.plot([], [], mk, ms=4.5, mfc=mfc, mew=1.0, color=col, label=lab)
        for o, p in pts:
            q = float(np.clip(p, -0.85 * L, 0.85 * L))
            ax.plot([o], [q], mk, ms=4.5, mfc=mfc, mew=1.0, color=col, clip_on=False)
            if q != p:
                ax.annotate('', (o, q + np.sign(p) * 0.06 * L), (o, q),
                            arrowprops=dict(arrowstyle='->', color=col, lw=0.7))
        for o in none:
            ax.plot([o], [rail], mk, ms=4.5, mfc=mfc, mew=1.0, color=col)
    ax.set(xlim=(-L, L), ylim=(-L, L), xlabel=r'observed $T_{1/2}-T_2$ (updates)',
           ylabel=r'predicted $T_{1/2}-T_2$ (updates)')
    n_un, n_unc = S['n_untriggered'], len(seeds) - len(scored)
    ax.text(0.97, 0.03, f'{len(scored)} of {S["n_seeds"]} seeds scored; {n_un} untriggered, {n_unc} censored',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6.4, color=MUTED)
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.07), fontsize=6.3, handletextpad=0.3)


def fig1(res, scores):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.2))
    for j, r in enumerate((32, 64)):
        if r not in scores:
            for i in range(2):
                axs[i, j].text(0.5, 0.5, f'width {r}: not run', transform=axs[i, j].transAxes, ha='center')
            continue
        panel_traj(axs[0, j], r, res, scores[r])
        panel_delay(axs[1, j], r, scores[r])
    fig.tight_layout()
    return fig


def fig2(res, scores):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for j, r in enumerate((32, 64)):
        ax = axs[j]
        if r not in scores:
            continue
        fs = fig_seed(r, scores[r])
        lo, hi = np.inf, -np.inf                      # x range: the cross-entropy over which D/D* stays below 1.4
        for x in scores[r]['seeds']:
            if not x.get('obs'):
                continue
            for g in ('0.5', '1.0', '2.0'):
                run = load(res / 'arms' / f"r{r}_s{x['seed']}_{ARM[g]}.json")
                ce, cs = np.array(run['log']['ce']), np.array(run['log']['ce_step'])
                D = np.interp(cs, run['log']['step'], np.array(run['log']['D']) / K.D_STAR)
                bold = x['seed'] == fs
                ax.plot(ce, D, color=COL[g], lw=1.4 if bold else 0.5, alpha=1 if bold else 0.35)
                lo, hi = min(lo, ce[D <= 1.4].min()), max(hi, ce.max())
        ax.set_xlim(hi + 0.01, lo - 0.01)                 # decreasing loss to the right
        ax.axhline(1.0, color=MUTED, lw=0.6, ls=':')
        ax.set(xlabel='held-out cross-entropy (nats)', ylabel=r'$D/D_*$', ylim=(0, 1.4))
        ax.set_title(f'width {r}: bold seed {fs}, thin all others', fontsize=8.5, loc='left')
        for k, g in enumerate(('0.5', '1.0', '2.0')):
            ax.text(0.03, 0.93 - 0.08 * k, LAB[g], color=COL[g], transform=ax.transAxes, fontsize=7.5)
    fig.tight_layout()
    return fig


def fig3(res, scores):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for j, r in enumerate((32, 64)):
        ax = axs[j]
        if r not in scores:
            continue
        for g in ('0.5', '1.0', '2.0'):
            curves = []
            for x in scores[r]['seeds']:
                if not x.get('obs'):
                    continue
                sub = load(res / 'arms' / f"r{r}_s{x['seed']}_{ARM[g]}.json")['subspace']
                curves.append((np.array(sub['step']), np.array(sub['v_frac']), np.array(sub['disp_frac']),
                               np.array(sub['dD_frac'])))
            n = min(len(c[0]) for c in curves)
            st = curves[0][0][:n]
            v, d, q = (np.median([c[i][:n] for c in curves], 0) for i in (1, 2, 3))
            ax.plot(st[1:], v[1:], color=COL[g], lw=1.3)
            ax.plot(st[1:], d[1:], color=COL[g], lw=1.0, ls='--')
            ax.plot(st[1:], q[1:], color=COL[g], lw=1.0, ls=':')
        ax.set(xlabel='SGD updates after the fork', ylim=(0, 1.15))
        ax.set_title(f'width {r} (median over {len(curves)} seeds)', fontsize=8.5, loc='left')
    axs[0].set_ylabel('share inside the frozen subspace')
    fig.set_size_inches(7.2, 3.1)
    axs[0].text(0.97, 0.66, 'dotted: share of $dD/dt$ carried by $UU^\\top v$\n'
                'solid: share of the velocity, $|U^\\top v|^2/|v|^2$\ndashed: share of the displacement',
                transform=axs[0].transAxes,
                ha='right', va='top', fontsize=6.8, color=MUTED)
    for k, g in enumerate(('0.5', '1.0', '2.0')):
        axs[1].text(0.97, 0.75 - 0.09 * k, LAB[g], color=COL[g], transform=axs[1].transAxes, ha='right', va='top',
                    fontsize=7.5)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--res', default=str(HERE / 'held' / 'results'))
    p.add_argument('--out', default=str(FIG))
    a = p.parse_args()
    res, out = Path(a.res), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scores = {r: load(res / f'score_r{r}.json') for r in (32, 64) if (res / f'score_r{r}.json').exists()}
    for name, fn in (('fig1_clones', fig1), ('fig2_matched', fig2), ('fig3_subspace', fig3)):
        f = fn(res, scores)
        f.savefig(out / f'{name}.pdf')
        f.savefig(out / f'{name}.png', dpi=200)
        plt.close(f)
        print('wrote', out / f'{name}.pdf')


if __name__ == '__main__':
    main()
