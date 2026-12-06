"""Figures for BRIEF.md Experiments 2-5 (and 6 when its results exist), from saved results only.
Usage: python -m studies.induction_dynamics.plot [--results DIR --figures DIR] [fig1 fig2 fig3 fig4]
(default: the first round's results/ -> figures/*.pdf and *.png)

ODE forecasts are lines; independently trained raw-prompt GD is drawn as open circles on top.
"""
import sys
from pathlib import Path

import numpy as np

from ctn import io
from ctn.style import C1, C2, C3, INK, MUTED, RAMP, plt

HERE = Path(__file__).parent
RESULTS, FORECASTS, FIGURES = HERE / 'results', HERE / 'results' / 'forecasts', HERE / 'figures'
C4 = '#8e5bd0'
ARM_COL = dict(shared=C1, blocked=C2, unshared=C3, symmetric=C4)


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / f'{name}.pdf')
    fig.savefig(FIGURES / f'{name}.png')
    plt.close(fig)


def dots(ax, t, y, every, color, **kw):
    ax.plot(t[::every], y[::every], 'o', ms=3.2, mfc='none', mew=0.7, color=color, **kw)


def fig1():
    """Single-source copy and induction: the wrong-source peak, and the four arms."""
    f, g = np.load(FORECASTS / 'e2.npz'), np.load(RESULTS / 'e2.npz')
    fj = io.load_json(FORECASTS / 'e2.json')
    t, tg = f['t'], g['t']
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    a = ax[0]
    C, D = f['shared_C'], f['shared_D']
    Cg, Dg = g['shared_eta0.005_C'], g['shared_eta0.005_D']
    for y, yg, col, lab in [(2 * (C + D), 2 * (Cg + Dg), C1, r'$\Delta_+$ (key matches)'),
                            (2 * (C - D), 2 * (Cg - Dg), C2, r'$\Delta_-$ (key mismatches)'),
                            (4 * D, 4 * Dg, C3, r'$I=\Delta_+-\Delta_-$')]:
        a.plot(t, y, color=col, label=lab)
        dots(a, tg, yg, 20, col)
    pk = fj['arms']['shared']
    a.annotate(f"peak {pk['peak_Dminus']:.4f}\nat t = {pk['peak_Dminus_time']:.2f}",
               (pk['peak_Dminus_time'], pk['peak_Dminus']), (55, 1.25), fontsize=8,
               arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.7))
    a.set(xlim=(20, 80), xlabel=r'time $t$', ylabel='swap difference',
          title='Shared model copies the wrong source first')
    a.legend(loc='upper left')
    for a, key, ttl in [(ax[1], 'C', 'Copy coefficient C'), (ax[2], 'D', 'Induction contrast I = 4D')]:
        for arm, col in ARM_COL.items():
            y = f[f'{arm}_{key}'] * (4 if key == 'D' else 1)
            yg = g[f'{arm}_eta0.005_{key}'] * (4 if key == 'D' else 1)
            a.plot(t, y, color=col, label=arm, ls='--' if arm == 'symmetric' else '-')
            dots(a, tg, yg, 80, col)
        a.axhline(0.25 if key == 'C' else 1.0, color=MUTED, lw=0.8, ls=':')
        a.set(xlabel=r'time $t$', title=ttl, xlim=(0, 250))
    ax[1].legend(loc='lower right')
    ax[2].text(0.98, 0.04, 'lines: factor ODE forecast\ncircles: raw-prompt GD, $\\eta=0.005$', transform=ax[2].transAxes,
               ha='right', va='bottom', fontsize=7.5, color=MUTED)
    save(fig, 'fig1_single_source')


def fig2():
    """Functionally identical clones diverge from t = 0."""
    f, g = np.load(FORECASTS / 'e3.npz'), np.load(RESULTS / 'e3.npz')
    fj, gj = io.load_json(FORECASTS / 'e3.json'), io.load_json(RESULTS / 'e3.json')
    t = f['t']
    cols = {0.5: C2, 1.0: C1, 2.0: C3}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, d in zip(ax[:2], [1e-4, 1e-6]):
        for gm, col in cols.items():
            I = f[f'd{d:g}_g{gm:g}_I']
            a.plot(t, I, color=col, label=fr'$\gamma={gm:g}$ forecast')
            dots(a, g['t'], g[f'd{d:g}_g{gm:g}_eta0.001_I'], 50, col)
        a.plot(t, f[f'd{d:g}_g1_I'], color=INK, ls=':', lw=1.0, label='behavioral baseline (same for all)')
        a.axhline(1.0, color=MUTED, lw=0.8, ls=':')
        a.set(yscale='log', xlabel=r'time since cloning $t$', ylabel=r'$I$', ylim=(4 * d * 0.6, 3),
              title=fr'$D(0)={d:g}$: identical outputs, different futures')
    ax[0].legend(loc='lower right', fontsize=7)
    a = ax[2]
    # Relative deviation of the finite-interval GD slope from the exact initial slope (Section 6).
    for c in fj['clones']:
        col = cols[c['gamma']]
        for r in gj['runs']:
            if r['d'] == c['d'] and r['gamma'] == c['gamma']:
                tau = np.array([float(k) for k in r['slopes']])
                dev = (np.array(list(r['slopes'].values())) - c['exact_initial_slope']) / c['exact_initial_slope']
                a.plot(tau, 100 * dev, marker='o' if c['d'] == 1e-4 else 's', ms=3.5, mfc='none', lw=0.8, color=col,
                       ls='-' if r['eta'] == 0.001 else ':')
    a.axhline(0, color=MUTED, lw=0.8)
    a.set(xscale='log', xlabel=r'interval $\tau$', ylabel=r'GD slope vs exact initial slope (%)',
          title=r'Early slope $\log[I(\tau)/I(0)]/\tau$')
    a.text(0.02, 0.03, 'solid $\\eta=0.001$, dotted $\\eta=0.005$\ncircles $D(0)=10^{-4}$, squares $10^{-6}$',
           transform=a.transAxes, va='bottom', fontsize=7.5, color=MUTED)
    save(fig, 'fig2_clones')


def fig3():
    """Predicted versus measured block responses, zero controls visible."""
    fc, ms = io.load_json(FORECASTS / 'e4.json'), io.load_json(RESULTS / 'e4.json')
    h = '0.001'
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
    a = ax[0]
    pred = [fc['checkpoints'][t]['predicted']['u'] for t in ms['checkpoints']]
    for blk, col, mk in [('all', C1, 'o'), ('u', C3, 'x')]:
        a.plot(pred, [ms['checkpoints'][t]['shared'][blk]['J'][h] for t in ms['checkpoints']], mk, color=col, ms=6,
               mfc='none', label=f'shared, pulse on {blk}')
    lo, hi = 1e-6, 2
    a.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8)
    for t, p in zip(ms['checkpoints'], pred):
        a.annotate(f't={t}', (p, p), (4, -10), textcoords='offset points', fontsize=7, color=MUTED)
    a.set(xscale='log', yscale='log', xlim=(lo, hi), ylim=(lo, hi), xlabel=r'predicted $4r_Cb_Cr_Db_D$ (from weights)',
          ylabel=fr'measured $J_b(h={h})$', title='Aligned checkpoints: all of it is in u')
    a.legend(loc='upper left')
    a = ax[1]
    # The unshared clone uses the same block names: 'u' is its two-row value encoder U.
    for model, blk, col, mk, lab in [('shared', 'RB', C2, 'o', 'shared, R,B only'), ('unshared', 'all', C4, 's', 'unshared, all'),
                                     ('unshared', 'u', INK, '^', 'unshared, U only')]:
        vals = [max(abs(ms['checkpoints'][t][model][blk]['J'][h]), 1e-17) for t in ms['checkpoints']]
        a.plot([float(t) for t in ms['checkpoints']], vals, mk, color=col, mfc='none', ms=5, label=lab)
    a.plot([float(t) for t in ms['checkpoints']], [ms['checkpoints'][t]['shared']['u']['J'][h] for t in ms['checkpoints']],
           'x', color=C3, ms=6, label='shared, u only (for scale)')
    a.set(yscale='log', ylim=(1e-17, 3), xlabel='checkpoint time', ylabel=r'$|J_b|$ (0 drawn at $10^{-17}$)',
          title='Controls predicted zero: rounding-level')
    a.legend(loc='center right', fontsize=7)
    a = ax[2]
    for blk, col, mk in [('all', C1, 'o'), ('u', C3, 'x'), ('RB', C2, 's')]:
        a.plot([fc['dense'][s]['predicted'][blk] for s in ms['dense']],
               [ms['dense'][s]['shared'][blk]['J'][h] for s in ms['dense']], mk, color=col, mfc='none', ms=6, label=blk)
    v = max(abs(fc['dense'][s]['predicted']['all']) for s in ms['dense']) * 1.2
    a.plot([-v, v], [-v, v], color=MUTED, lw=0.8)
    a.set(xlabel=r'predicted $4M_{00}M_{11}$ (signed)', ylabel=fr'measured $J_b(h={h})$',
          title='Dense random shared weights (5 seeds)')
    a.legend(loc='upper left')
    save(fig, 'fig3_block_response')


def fig4():
    """Two-source retrieval: independent sources against single-source at 2t, and the data-driven head start."""
    f, g = np.load(FORECASTS / 'e5.npz'), np.load(RESULTS / 'e5.npz')
    f2 = np.load(FORECASTS / 'e2.npz')
    t, tg = f['t'], g['t']
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    a = ax[0]
    ts = f2['t']
    a.plot(ts / 2, f2['shared_C'], color=MUTED, lw=4, alpha=0.35, label='single source at $2t$')
    a.plot(ts / 2, 4 * f2['shared_D'], color=MUTED, lw=4, alpha=0.35)
    a.plot(t, f['indep_C'], color=C1, label='C, two sources')
    a.plot(t, 4 * f['indep_D'], color=C3, label='I = 4D, two sources')
    # the independent arm has its own axis (0-100) in follow-up outputs; the first round's archive has only the shared
    # 0-150 axis, whose first n entries are the same times
    ti = g['independent_t'] if 'independent_t' in g.files else tg[:len(g['independent_C'])]
    dots(a, ti, g['independent_C'], 20, C1)
    dots(a, ti, 4 * g['independent_D'], 20, C3)
    a.set(xlim=(0, 40), xlabel=r'time $t$', title='Independent sources run at twice the single-source clock')
    a.legend(loc='upper left')
    # p = 0.2 and p = 0.8 are exact C <-> D mirror images, so each initial p gets its own panel; constant p solid,
    # switched to p = 0.5 at t = 40 dashed; the p = 0.5 arm (C = D throughout) in grey for reference.
    for a, p in [(ax[1], 0.8), (ax[2], 0.2)]:
        a.plot(t, f['p0.5_const_C'], color=MUTED, lw=1.0, label='C = D, p = 0.5')
        for mode, ls in [('const', '-'), ('switch', '--')]:
            for key, col in [('C', C1), ('D', C3)]:
                a.plot(t, f[f'p{p}_{mode}_{key}'], color=col, ls=ls,
                       label=f"{key}, {'p fixed' if mode == 'const' else 'switch at 40'}")
                dots(a, tg, g[f'p{p}_{mode}_{key}'], 60, col)
        a.axhline(0.25, color=MUTED, lw=0.8, ls=':')
        a.axvline(40, color=MUTED, lw=0.8)
        a.set(xlim=(30, 90), xlabel=r'time $t$', ylabel='coefficient on the p = 0.5 probe',
              title=f'Agreement probability p = {p} ' + ('(copy favored)' if p > 0.5 else '(induction favored)'))
    ax[1].legend(loc='upper left', fontsize=7)
    save(fig, 'fig4_two_source')


def _dev(meas, pred):
    return f'{meas - pred:+.4f} ({100 * (meas - pred) / pred:+.3f}%)'


def tables():
    """Forecast-versus-measured markdown tables for README.md, from saved results only."""
    f2, g2 = io.load_json(FORECASTS / 'e2.json'), io.load_json(RESULTS / 'e2.json')
    print('| Arm | quantity | brief | ODE forecast | GD eta | GD first sampled | deviation from ODE | GD interpolated |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for arm in ['shared', 'blocked', 'unshared', 'symmetric']:
        for qi, q in enumerate(['copy', 'induction']):
            pred = f2['arms'][arm][f'{q}_half_time']
            brief = f2['brief_table'].get(arm, [None, None])[qi]
            for eta in [0.01, 0.005, 0.0025]:
                r = g2['runs'][f'{arm}_eta{eta}'][q]
                print(f"| {arm} | {q} | {brief if brief else '-'} | {pred:.5f} | {eta} | {r['first_sampled']:.4f} | "
                      f"{_dev(r['first_sampled'], pred)} | {r['interp']:.4f} |")
    print()
    pk = f2['arms']['shared']
    print('| wrong-source peak | ODE | GD eta=0.01 | GD eta=0.005 | GD eta=0.0025 |')
    print('|---|---:|---:|---:|---:|')
    print(f"| max Delta_- | {pk['peak_Dminus']:.7f} | " + ' | '.join(
        f"{g2['runs'][f'shared_eta{e}']['peak_Dminus']:.7f}" for e in [0.01, 0.005, 0.0025]) + ' |')
    print(f"| time of max | {pk['peak_Dminus_time']:.5f} | " + ' | '.join(
        f"{g2['runs'][f'shared_eta{e}']['peak_Dminus_time']:.4f} (+-{e})" for e in [0.01, 0.005, 0.0025]) + ' |')
    print(f"| symmetric arm max abs Delta_- | {f2['arms']['symmetric']['max_abs_Dminus_on_grid']:.1e} | " + ' | '.join(
        f"{g2['runs'][f'symmetric_eta{e}']['peak_Dminus']:.1e}" for e in [0.01, 0.005, 0.0025]) + ' |')
    print()
    f3, g3 = io.load_json(FORECASTS / 'e3.json'), io.load_json(RESULTS / 'e3.json')
    print('| D(0) | gamma | exact initial slope | GD slope tau=0.01 (eta=0.001) | ODE time to I=1 | GD eta=0.001 first sampled | '
          'deviation | GD eta=0.005 first sampled | behavioral baseline | baseline error |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for c in f3['clones']:
        r1 = [r for r in g3['runs'] if r['d'] == c['d'] and r['gamma'] == c['gamma'] and r['eta'] == 0.001][0]
        r5 = [r for r in g3['runs'] if r['d'] == c['d'] and r['gamma'] == c['gamma'] and r['eta'] == 0.005][0]
        tp, tb = c['ode_time_to_I1'], c['behavioral_baseline_time_to_I1']
        print(f"| {c['d']:g} | {c['gamma']:g} | {c['exact_initial_slope']:.6f} | {r1['slopes']['0.01']:.6f} | {tp:.5f} | "
              f"{r1['time_to_I1']['first_sampled']:.3f} | {_dev(r1['time_to_I1']['first_sampled'], tp)} | "
              f"{r5['time_to_I1']['first_sampled']:.3f} | {tb:.5f} | {tb - tp:+.3f} ({100 * (tb - tp) / tp:+.1f}%) |")
    print('max |output difference| between clones:', max(r['max_abs_output_diff_vs_gamma1'] for r in g3['runs']))
    print()
    f4, g4 = io.load_json(FORECASTS / 'e4.json'), io.load_json(RESULTS / 'e4.json')
    print('| checkpoint t | I | predicted J (u, all) | J_u h=1e-2 | J_u h=1e-3 | J_u h=1e-4 | abs err h=1e-3 | J_all h=1e-3 | '
          'J_u two-source bank h=1e-3 | max abs J, R,B only | max abs J, unshared (all, U, R,B) |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for t, c in g4['checkpoints'].items():
        pred = f4['checkpoints'][t]['predicted']['u']
        u, a = c['shared']['u'], c['shared']['all']
        rb = max(abs(v) for v in c['shared']['RB']['J'].values())
        un = max(abs(v) for b in c['unshared'].values() for v in b['J'].values())
        print(f"| {t} | {c['I']:.4g} | {pred:.6g} | {u['J']['0.01']:.6g} | {u['J']['0.001']:.6g} | {u['J']['0.0001']:.6g} | "
              f"{abs(u['J']['0.001'] - pred):.1e} | {a['J']['0.001']:.6g} | {u['J_bank2']['0.001']:.6g} | {rb:.1e} | {un:.1e} |")
    print('dense random:')
    for sd, c in g4['dense'].items():
        pred = f4['dense'][sd]['predicted']['all']
        print(f"  seed {sd}: predicted {pred:+.6f}  J_all {c['shared']['all']['J']['0.001']:+.6f}  J_u {c['shared']['u']['J']['0.001']:+.6f}"
              f"  J_RB {c['shared']['RB']['J']['0.001']:+.1e}  errs h: " +
              ' '.join(f"{abs(c['shared']['all']['J'][h] - pred):.1e}" for h in ['0.01', '0.001', '0.0001']))
    print()
    f5, g5 = io.load_json(FORECASTS / 'e5.json'), io.load_json(RESULTS / 'e5.json')
    print('| arm | quantity | brief | ODE forecast | GD eta=0.005 first sampled | deviation | interpolated |')
    print('|---|---|---:|---:|---:|---:|---:|')
    rows = [('independent', i, f5['independent']['brief'][i], [f5['independent']['copy_half_time'],
                                                             f5['independent']['induction_half_time']][i]) for i in (0, 1)]
    for p in ['0.2', '0.5', '0.8']:
        for j, (mode, i) in enumerate([('const', 0), ('const', 1), ('switch', 0), ('switch', 1)]):
            rows.append((f'p{p}_{mode}', i, f5['brief_table'][p][j], f5['p_arms'][p]['constant' if mode == 'const' else 'switched'][i]))
    for name, i, brief, pred in rows:
        r = g5['runs'][name]['copy' if i == 0 else 'induction']
        print(f"| {name} | {'copy' if i == 0 else 'induction'} | {brief} | {pred:.5f} | {r['first_sampled']:.3f} | "
              f"{_dev(r['first_sampled'], pred)} | {r['interp']:.4f} |")


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results')
    ap.add_argument('--figures')
    ap.add_argument('names', nargs='*')
    a = ap.parse_args()
    if a.results:
        RESULTS, FORECASTS = Path(a.results), Path(a.results) / 'forecasts'
    if a.figures:
        FIGURES = Path(a.figures)
        FIGURES.mkdir(parents=True, exist_ok=True)
    for name in a.names or ['fig1', 'fig2', 'fig3', 'fig4']:
        globals()[name]()
        print('saved', name)
