"""Experiment 6 figures from saved results only (results/*.json; run summarize.py first).

    python -m studies.induction_dynamics.seq.plot    -> ../figures/fig5_*.pdf/.png, fig6_*.pdf/.png

fig5_seq_regen     held-out C and D through the regenerated runs, with D*, the Bayes value and the branch checkpoints;
                   diagnostic accuracy of the regenerated runs over the original runs' curves.
fig6_seq_step3     held-out common-step response J_b (smallest stable alpha) against discovery P_b, every block,
                   each scaled by its checkpoint's largest |value|.
fig6_seq_step4     Delta D(tau) = D_arm - D_ordinary on the same stream after each pulse, per branch checkpoint."""
import json
from pathlib import Path

import numpy as np

from ctn.style import C1, C2, C3, INK, MUTED, plt
from studies.induction_dynamics.seq import pulse as Pu

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / 'results', HERE.parent / 'figures'
ORIG = HERE.parents[2] / 'studies/lang/lang-induction/results/curves.json'
SEED_COL = {0: C1, 1: C2, 2: C3}
ARM_COL = dict(nominated=C1, control=MUTED, secondary=C2)
CAND = {Pu.name(b) for b in Pu.CANDIDATES}


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(FIG / f'{name}.{ext}')
    plt.close(fig)


def load(name):
    f = RES / name
    return json.load(open(f)) if f.exists() else None


def fig5(summ):
    orig = json.load(open(ORIG))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for seed in sorted(summ, key=int):
        rg = load(f'regen_s{seed}.json')
        lg, col = rg['log'], SEED_COL[int(seed)]
        ax[0].plot(lg['step'], lg['D'], color=col, label=f'seed {seed}')
        ax[0].plot(lg['step'], lg['C'], color=col, ls='--', lw=1.0)
        for s in summ[seed].get('branch_points', []):
            ax[0].plot([s], [np.interp(s, lg['step'], lg['D'])], 'v', color=col, ms=5)
        o = orig[f'retrieval_tree32_s{seed}']
        ax[1].plot(o['step'], o['diag_acc'], color=MUTED, lw=0.8)
        ax[1].plot(lg['diag_step'], lg['diag_acc'], color=col, lw=1.2, label=f'regenerated s{seed}')
    ds = next(v['d_star'] for v in summ.values() if 'd_star' in v)
    ax[0].axhline(ds, color=INK, lw=0.7, ls=':')
    ax[0].axhline(2 * ds, color=MUTED, lw=0.7, ls=':')
    ax[0].text(5900, ds, 'D* = D_Bayes / 2', ha='right', va='bottom', fontsize=7)
    ax[0].text(5900, 2 * ds, 'Bayes C = D', ha='right', va='bottom', fontsize=7, color=MUTED)
    ax[0].plot([], [], color=MUTED, label='D (solid)')
    ax[0].plot([], [], color=MUTED, ls='--', lw=1.0, label='C (dashed)')
    ax[0].plot([], [], 'v', color=MUTED, label='branch checkpoints')
    ax[0].set(xlabel='update', ylabel='held-out C, D (nats)', title='Copy first, then selective copying')
    ax[0].legend(fontsize=6.5, ncol=2, loc='lower right', bbox_to_anchor=(1.0, 0.02))
    ax[1].set(xlabel='update', ylabel='diagnostic accuracy', xlim=(0, 6000),
              title='Regenerated runs (colour) over the originals (grey)')
    ax[1].legend(fontsize=7, loc='lower right')
    save(fig, 'fig5_seq_regen')


def fig6_step3(summ):
    """Held-out J_b against discovery P_b, each divided by the checkpoint's largest |value| (signs kept)."""
    seeds = [s for s in sorted(summ, key=int) if 'step3' in summ[s]]
    if not seeds:
        return
    fig, ax = plt.subplots(1, len(seeds), figsize=(3.8 * len(seeds), 3.6), squeeze=False)
    for a, seed in zip(ax[0], seeds):
        for k, (s, r) in enumerate(sorted(summ[seed]['step3'].items(), key=lambda kv: int(kv[0]))):
            col = (C1, C2, C3)[k % 3]
            px, jy = max(abs(v) for v in r['P_disc'].values()), max(abs(v) for v in r['J'].values())
            for b in r['J']:
                cand = b in CAND
                a.plot(r['P_disc'][b] / px, r['J'][b] / jy, 'o', ms=4 if cand else 3, color=col,
                       mfc=col if cand else 'none', mew=0.7, label=f'update {s}' if b == 'C' else None)
            if r['nominated']:
                a.plot(r['P_disc'][r['nominated']] / px, r['J'][r['nominated']] / jy, '*', ms=11, color=col,
                       mec=INK, mew=0.5)
        a.plot([-0.1, 1.05], [-0.1, 1.05], color=MUTED, lw=0.6, ls=':')
        a.axhline(0, color=INK, lw=0.4)
        a.axvline(0, color=INK, lw=0.4)
        a.set(xlabel='discovery P_b / max |P_b|', ylabel='held-out J_b / max |J_b|' if seed == seeds[0] else None,
              title=f'seed {seed}')
        a.legend(fontsize=7, loc='upper left')
    fig.suptitle('Step 3: all 31 blocks; filled = the 11 candidates, star = nominated', fontsize=9)
    save(fig, 'fig6_seq_step3')


def fig6_step4(summ):
    seeds = [s for s in sorted(summ, key=int) if 'step4' in summ[s]]
    if not seeds:
        return
    npts = max(len(summ[s]['branch_points']) for s in seeds)
    fig, ax = plt.subplots(len(seeds), npts, figsize=(3.6 * npts, 2.8 * len(seeds)), squeeze=False)
    for i, seed in enumerate(seeds):
        br = load(f'branch_s{seed}.json')
        runs = br['runs']
        for j, s in enumerate(summ[seed]['branch_points']):
            a = ax[i, j]
            for key, r in runs.items():
                if r['step0'] != s or r['arm'] == 'ordinary':
                    continue
                o = runs[f"{s}_ordinary_stream{r['stream']}"]['log']
                tau = np.array(r['log']['step']) - s
                a.plot(tau, np.array(r['log']['D']) - np.array(o['D']), color=ARM_COL[r['arm']], lw=0.9,
                       label=f"{r['arm']} ({r['block']})" if r['stream'] == 0 else None)
            a.axhline(0, color=INK, lw=0.5)
            a.set(title=f'seed {seed}, branch at {s}', xlabel='updates after the pulse',
                  ylabel='D_arm - D_ordinary' if j == 0 else None)
            a.legend(fontsize=6.5)
    save(fig, 'fig6_seq_step4')


def main():
    summ = load('summary.json')
    fig5(summ)
    fig6_step3(summ)
    fig6_step4(summ)
    print('figures in', FIG)


if __name__ == '__main__':
    main()
