"""The post figure, from saved results only. Usage (repository root):
    PYTHONPATH=. python studies/induction_post/plot.py          -> figures/fig_post.pdf and .png

(a) Identical behaviour, different futures: the function-matched TTN clones of studies/induction_dynamics (experiment 3,
    D(0) = 1e-4): factor-ODE forecasts (lines) over raw-prompt GD at eta = 0.001 (circles).
(b) Where the theory transfers: the bridge's small-seed decade delays T(D0/10) - T(D0) at D0 = 1e-8 (forecast lines,
    GD at eta = 0.005 and its Richardson extrapolation) beside the ordinary two-layer transformer's measured growth rate
    of D relative to the fixed-gain law 2g (pilot 2, development seeds, exchangeable sampler), with the shifted-key
    one-layer control.
(c) The prospective causal test (copy_transfer stage 2b): forecast against observed paired onset delay per held-out seed.
Colours and typography are pilot2/plot.py's.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
FIG = HERE / 'figures'
TTN = ROOT / 'studies' / 'induction_dynamics' / 'results'
ATT = ROOT / 'studies' / 'induction_attention'
CT = ATT / 'copy_transfer'
INK, MUTED = '#0b0b0b', '#52514e'
C_EX, C_OLD, C_SH, C_GR = '#2a78d6', '#eb6834', '#7a7a7a', '#1baf7a'
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'legend.frameon': False, 'lines.linewidth': 1.3})


def load(p):
    return json.load(open(p))


def panel_clones(ax):
    f, g = np.load(TTN / 'forecasts' / 'e3.npz'), np.load(TTN / 'e3.npz')
    fj = load(TTN / 'forecasts' / 'e3.json')
    d = 1e-4
    cols = {0.5: C_OLD, 1.0: INK, 2.0: C_EX}
    t = f['t']
    for c in fj['clones']:
        if c['d'] != d:
            continue
        gm, col = c['gamma'], cols[c['gamma']]
        ax.plot(t, f[f'd{d:g}_g{gm:g}_I'], color=col, lw=1.4)
        tg, Ig = g['t'], g[f'd{d:g}_g{gm:g}_eta0.001_I']
        k = max(1, len(tg) // 28)
        ax.plot(tg[::k], Ig[::k], 'o', ms=3.2, mfc='none', mew=0.8, color=col)
        T = c['ode_time_to_I1']
        ax.plot([T, T], [1.0, 2.6], color=col, lw=1.0)
        lab = {0.5: r'$\gamma=\frac{1}{2}$', 1.0: r'$\gamma=1$', 2.0: r'$\gamma=2$'}[gm]
        ax.text(T, 2.9, f'{lab}\n{T:.1f}', color=col, ha='center', va='bottom', fontsize=7.2, linespacing=1.0)
    ax.plot([0], [4 * d], 'D', ms=5, color=INK, clip_on=False, zorder=5)
    ax.annotate('same output on every prompt', (0.15, 4 * d), (4.5, 3.3e-4), fontsize=6.8, color=MUTED, va='center',
                arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6))
    ax.axhline(1.0, color=MUTED, lw=0.6, ls=':')
    ax.set(yscale='log', xlim=(0, 22), ylim=(2.2e-4, 30), xlabel='time since cloning (gradient-flow units)',
           ylabel=r'selective copying $I = 4D$')
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1])
    ax.text(0.98, 0.17, 'lines: exact forecast\nfrom the weights\ncircles: GD on\nraw prompts',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6.6, color=MUTED)


def panel_bridge(ax, ax2):
    s = load(ATT / 'results' / 'bridge' / 'summary.json')['models']
    names = [('ttn', 'TTN', C_GR), ('head_qk', 'head\n$\\beta=w_Qw_K$', C_EX), ('head_beta', 'head\n$\\beta$ direct', C_SH)]
    for i, (k, lab, col) in enumerate(names):
        lim = s[k]['limit_brief']
        ax.plot([i - 0.32, i + 0.32], [lim, lim], color=col, lw=2.2, solid_capstyle='butt')
        ax.plot(i - 0.1, s[k]['gd_decade_diff']['0.005'][-1], 'o', ms=4.5, mfc='none', mew=1.0, color=INK)
        ax.plot(i + 0.1, s[k]['richardson_decade_diff'][-1], 'x', ms=4.5, mew=1.0, color=INK)
        ax.text(i, lim + 0.12, f'{lim:g}', ha='center', va='bottom', fontsize=7.2, color=col)
    ax.set_xticks(range(3)); ax.set_xticklabels([n[1] for n in names], fontsize=6.8)
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(-0.15, 2.8)
    ax.set_ylabel(r'decade delay $T(D_0/10)-T(D_0)$, $D_0=10^{-8}$')
    ax.plot([], [], color=MUTED, lw=2.2, label='forecast'); ax.plot([], [], 'o', mfc='none', color=INK, label=r'GD, $\eta=0.005$')
    ax.plot([], [], 'x', color=INK, label='Richardson')
    ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.42), fontsize=6.5, handlelength=1.2, borderaxespad=0.2)
    A = load(ATT / 'pilot2' / 'results' / 'analysis.json')['summary']
    for i, (k, lab, col) in enumerate([('attn2_lr0.1_init1_exch', 'two-layer\ntransformer', C_EX),
                                       ('shift1_lr0.1_init0.3_exch', 'shifted-key\ncontrol', C_SH)]):
        y = [v for v in A[k]['slope_over_2g_floor_0.001'] if v is not None]
        ax2.plot(np.full(len(y), i) + np.linspace(-0.18, 0.18, len(y)), y, 'o', ms=3.5, mfc='none', mew=0.9, color=col)
        ax2.text(i, max(y) + 0.15, f'{np.median(y):.2f}', ha='center', fontsize=7.2, color=col)
    ax2.axhline(1, color=MUTED, lw=0.7, ls=':')
    ax2.text(-0.45, 0.62, 'fixed-gain\nlaw $\\lambda=2g$', fontsize=6.4, color=MUTED, ha='left', va='center')
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(['two-layer\nmodel', 'shifted-key\ncontrol'], fontsize=7)
    ax2.set_xlim(-0.5, 1.5); ax2.set_ylim(0, 4.6)
    ax2.set_ylabel(r'measured growth rate of $D$ / $2g$')


def panel_test(ax, axr):
    """Forecast against observed paired onset delay per held-out seed (copy_transfer/fresh_result.json), and the raw
    trajectories of seed 200 (chosen in the preregistration)."""
    R = load(CT / 'fresh_result.json')
    S, rows = R['summary'], R['rows']
    ok = [r for r in rows if not r['missing']]
    cal = load(CT / 'fresh' / 'calibration.json')['calibration']
    const = (cal['R_const'] - 1) * cal['Trem_const']
    x = np.array([r['forecast']['delay_sub'] for r in ok])
    y = np.array([r['delay_sub'] for r in ok])
    cens = np.array(['sub' in r['censored'] for r in ok], bool)
    ys = np.array([r['delay_sham'] for r in ok])
    hi = 1.1 * max(x.max(), y.max())
    lo = -0.08 * hi
    ax.fill_between([0, hi], [0, 0.6 * hi], [0, 1.4 * hi], color=C_EX, alpha=0.08, lw=0)
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.7, ls='--')
    ax.axvline(0, color=MUTED, lw=0.6, ls=':')
    ax.axvline(const, color=MUTED, lw=0.6, ls=':')
    ax.text(const + 0.012 * hi, 0.99 * hi, 'constant baseline', fontsize=6.3, color=MUTED, rotation=90, ha='left', va='top')
    ax.text(0.012 * hi, 0.99 * hi, 'zero-delay baseline', fontsize=6.3, color=MUTED, rotation=90, ha='left', va='top')
    ax.plot(x[~cens], y[~cens], 'o', ms=4.2, mfc='none', mew=1.0, color=C_EX)
    if cens.any():
        ax.plot(x[cens], y[cens], '^', ms=4.5, mfc='none', mew=1.0, color=C_EX)
    ax.plot(np.zeros(len(ys)) + 0.015 * hi, ys, 's', ms=3.2, mfc='none', mew=0.8, color=C_OLD)
    ax.text(0.05 * hi, -0.055 * hi, 'sham (forecast 0)', fontsize=6.5, color=C_OLD, ha='left', va='center')
    FZ = load(ATT / 'pilot2' / 'step4' / 'dev_scores.json')['rows']  # part 1: the layer-1 freeze, development seeds
    fx = [q['delay_pred'] for q in FZ]; fy = [q['delay_obs'] for q in FZ]
    ax.plot(fx, fy, 'x', ms=3.5, mew=0.9, color=C_SH)
    ax.annotate('part 1, layer-1 freeze\n(development seeds; missed)', (max(fx), np.median(fy)), (0.6 * hi, 0.27 * hi),
                fontsize=6.3, color=C_SH, va='center', arrowprops=dict(arrowstyle='-', color=C_SH, lw=0.5))
    ax.text(0.7 * hi, 0.93 * hi, 'copy term removed\n(fresh seeds 200-219)', fontsize=7, color=C_EX, ha='center', va='top')
    ax.text(0.98 * hi, 0.02 * hi, f"{S['n_scored']}/{S['n_seeds']} seeds scored, none censored\n"
            "shaded: within 40% of the forecast", fontsize=6.3, color=MUTED, ha='right', va='bottom')
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel='forecast paired delay (time units)',
           ylabel='observed paired delay (time units)')
    # seed 200's raw trajectories
    import json as _j
    root = CT / 'fresh' / 'results' / 'arms'
    r200 = next((r for r in rows if r['seed'] == 200), None)
    for arm, col, lab in (('ordinary', INK, 'ordinary'), ('sub', C_EX, 'copy term removed'), ('sham', C_OLD, 'sham')):
        f = root / f's200_{arm}' / 'log.jsonl'
        if not f.exists():
            continue
        L = [_j.loads(l) for l in open(f)]
        t = np.array([q['t'] for q in L]); D = np.array([q['eval_fresh_D'] for q in L])
        axr.plot(t, np.clip(D, 1e-5, None), color=col, lw=1.0 if arm != 'sham' else 0.9,
                 ls='-' if arm != 'sham' else (0, (3, 2)), label=lab)
    if r200 and not r200['missing']:
        t0 = r200['t0']
        axr.axvspan(t0, t0 + 20, color=C_EX, alpha=0.25, lw=0)
        axr.text(t0 + 40, 0.42, 'copy term removed\nfor $t_0 \\leq t < t_0 + 20$', fontsize=6.3, color=C_EX, va='top')
        fc = r200['forecast']
        for T, col in ((fc['T_ordinary'], INK), (fc['T_sub'], C_EX)):
            axr.plot([T, T], [0.32, 0.5], color=col, lw=1.2)
        axr.text(fc['T_ordinary'] - 25, 0.4, 'forecast', fontsize=6.3, color=MUTED, ha='right', va='center')
        axr.text(r200['T_obs']['sub'] + 40, 0.05, 'observed\nonset', fontsize=6.3, color=MUTED, ha='left', va='center')
        for k, col in (('ordinary', INK), ('sub', C_EX)):
            axr.plot(r200['T_obs'][k], 0.05, 'o', ms=4, color=col, zorder=5)
    axr.axhline(0.05, color=MUTED, lw=0.6, ls=':')
    axr.set(yscale='log', ylim=(1e-4, 0.9), xlabel='t, seed 200 (gradient-flow units)', ylabel='D (evaluation bank)')
    axr.legend(loc='lower right', fontsize=6.5, handlelength=1.6)
    axr.set_xlim(0, 1900)
    return R


def main():
    fig = plt.figure(figsize=(10.5, 6.6))
    top = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.42)
    g1 = top[0].subgridspec(1, 3, width_ratios=[1.45, 1.0, 0.62], wspace=0.42)
    g2 = top[1].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.3)
    a = fig.add_subplot(g1[0]); b1 = fig.add_subplot(g1[1]); b2 = fig.add_subplot(g1[2])
    c = fig.add_subplot(g2[0]); cr = fig.add_subplot(g2[1])
    panel_clones(a)
    panel_bridge(b1, b2)
    if (CT / 'fresh_result.json').exists():
        panel_test(c, cr)
    for x, l in ((a, 'a'), (b1, 'b'), (c, 'c')):
        x.set_title(l, loc='left', fontweight='bold')
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / 'fig_post.pdf', bbox_inches='tight')
    fig.savefig(FIG / 'fig_post.png', dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
