"""Step-3 and step-4 summaries for Experiment 6 (PLAN.md sections 4 and 8.3), from saved results only.

    python -m studies.induction_dynamics.seq.summarize      -> ../followup/results/stage0/summary.json
(The first round wrote results/summary.json, which stays as published.)

Step 3, per (seed, branch checkpoint):
  stable alpha   (no stable alpha -> the measurement is invalid and excluded from success counts; see step3)
                 an alpha is stable when, over the 11 candidates, the common-step central difference J_b(alpha)
                 agrees with the out-of-sample product <grad_b D_held, grad_b C_disc> to relative error < REL_TOL,
                 measured against max(|product|, FLOOR x max_b |product|) so near-zero products don't dominate.
  sign agreement sign(J_b) at the smallest stable alpha against sign(P_b, discovery) over all 31 blocks.
  Spearman       discovery P_b against held-out J_b, over the 11 candidates and over all 31 blocks.
  nominee        whether the nominated block has the largest held-out equal-norm response among the candidates,
                 and whether |control's| equal-norm response is smaller than |nominated's|.
Step 4, per (seed, branch checkpoint, pulsed arm, stream), relative to ordinary training on the same stream:
  jump           Delta D(0) = D_arm(s0) - D_ordinary(s0) (both logged right after the branch; s0 is pre-update)
  persistence    Delta D(tau) at tau = 50, 200, 500, 1000 and the ratio Delta D(tau) / Delta D(0)
  crossing       first logged step with D >= D* (50-update grid) and the linearly interpolated crossing; the
                 shift t*_ordinary - t*_arm; censored when either run has not crossed by the horizon."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from studies.induction_dynamics.seq import pulse as Pu
from studies.induction_dynamics.seq import train as Tr

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
REL_TOL, FLOOR = 0.05, 1e-3
TAUS = (50, 200, 500, 1000)
CAND = [Pu.name(b) for b in Pu.CANDIDATES]
ALL = [Pu.name(b) for b in Pu.all_blocks()]


def stability(rec, alphas, cand=CAND):
    """(rel_err per alpha, stable alphas, reason) for one checkpoint's step-3 record. The error of each alpha is the
    largest over candidates of |J_b(alpha) - product_b| / max(|product_b|, FLOOR x max_b |product_b|). If every
    candidate's held-out product is zero there is no scale to measure against: no alpha is stable."""
    ph = {b: rec[b]['product_held_disc'] for b in cand}
    scale = FLOOR * max(abs(v) for v in ph.values())
    if scale == 0:
        return {a: None for a in alphas}, [], 'zero held-out product for every candidate'
    err = {a: max(abs(rec[b]['common'][a] - ph[b]) / max(abs(ph[b]), scale) for b in cand) for a in alphas}
    stable = [a for a in alphas if err[a] < REL_TOL]
    return err, stable, 'ok' if stable else f'no alpha with relative error < {REL_TOL}'


def step3(nom, pul):
    """Per checkpoint. A measurement without a stable alpha is marked invalid (valid = False): its success fields
    are None and it is left out of success counts, which report the number of invalid measurements beside them.
    (Correction, follow-up audit 2026-12-06: the first version fell back to the smallest alpha and scored it.)"""
    out = {}
    for s, rec in pul['per_ckpt'].items():
        prod = nom['per_ckpt'][s]['products']
        nm = nom['per_ckpt'][s]['nomination']
        alphas = sorted(rec[CAND[0]]['common'], key=float)
        ph = {b: rec[b]['product_held_disc'] for b in ALL}
        err, stable, why = stability(rec, alphas)
        nb, cb = nm['nominated'], nm['control']
        base = dict(alphas=alphas, rel_err=err, stable=stable, valid=bool(stable), invalid_reason=None if stable
                    else why, nominated=nb, control=cb, product_held_disc=ph,
                    P_disc={b: prod[b]['P'] for b in ALL})
        if not stable:
            out[s] = dict(base, alpha_used=None, sign_agree=None, n_blocks=len(ALL), spearman_cand=None,
                          spearman_all=None, nominee_top_equal_norm=None, top_equal_norm=None, control_smaller=None)
            continue
        a0 = stable[0]  # smallest stable alpha (alphas sorted ascending)
        J = {b: rec[b]['common'][a0] for b in ALL}
        EN = {b: rec[b]['equal_norm'][a0] for b in ALL}
        agree = [np.sign(J[b]) == np.sign(prod[b]['P']) for b in ALL]
        rc = spearmanr([prod[b]['P'] for b in CAND], [J[b] for b in CAND])[0]
        ra = spearmanr([prod[b]['P'] for b in ALL], [J[b] for b in ALL])[0]
        out[s] = dict(base, alpha_used=a0, sign_agree=int(sum(agree)), n_blocks=len(ALL), spearman_cand=rc,
                      spearman_all=ra,
                      nominee_top_equal_norm=(nb is not None and max(CAND, key=lambda b: EN[b]) == nb),
                      top_equal_norm=max(CAND, key=lambda b: EN[b]),
                      top_equal_norm_all=max(ALL, key=lambda b: EN[b]),
                      control_smaller=(nb is not None and abs(EN[cb]) < abs(EN[nb])),
                      J=J, equal_norm=EN)
    return out


def counts(s3):
    """Success counts over valid measurements, with the number of invalid ones (and the denominators) beside them."""
    v = [r for r in s3 if r['valid']]
    return dict(n=len(s3), n_valid=len(v), n_invalid=len(s3) - len(v),
                nominee_top_equal_norm=sum(bool(r['nominee_top_equal_norm']) for r in v),
                control_smaller=sum(bool(r['control_smaller']) for r in v),
                sign_agree=sum(r['sign_agree'] for r in v), sign_n=sum(r['n_blocks'] for r in v))


def crossing(steps, D, ds):
    for i, (s, d) in enumerate(zip(steps, D)):
        if d >= ds:
            if i == 0:
                return s, float(s)
            s0, d0 = steps[i - 1], D[i - 1]
            return s, s0 + (ds - d0) / (d - d0) * (s - s0)
    return None, None


def fallback_threshold(seed, regen_logs):
    """PLAN.md section 3's declared fallback when the ordinary arm never crosses D* by the horizon: crossings at D* are
    all reported as censored, and half of D at update 6,000 of a different seed's regenerated run (seed 1 for seed 0,
    seed 0 otherwise) is used as a secondary, descriptive threshold. regen_logs: {seed: regen log}."""
    other = 1 if seed == 0 else 0
    lg = regen_logs[other]
    return dict(threshold=dict(zip(lg['step'], lg['D']))[6000] / 2, from_seed=other, descriptive_only=True)


def crossing_outcome(steps, D, ds, fallback=None):
    """First upward crossing of ds with explicit censoring; if censored and a fallback threshold is given, the
    descriptive crossing of that threshold beside it."""
    t, ti = crossing(steps, D, ds)
    out = dict(t=t, t_interp=ti, censored=t is None, horizon=steps[-1])
    if t is None and fallback is not None:
        out['fallback'] = dict(fallback, **dict(zip(('t', 't_interp'), crossing(steps, D, fallback['threshold']))))
    return out


def step4(br):
    ds = br['d_star']
    runs = br['runs']
    out = {}
    for key, r in runs.items():
        if r['arm'] == 'ordinary':
            continue
        o = runs[f"{r['step0']}_ordinary_stream{r['stream']}"]
        st, Da, Do = r['log']['step'], r['log']['D'], o['log']['D']
        assert st == o['log']['step']
        dD = {st[i] - st[0]: Da[i] - Do[i] for i in range(len(st))}
        dC = r['log']['C'][0] - o['log']['C'][0]
        ta, tai = crossing(st, Da, ds)
        to, toi = crossing(st, Do, ds)
        cens = ta is None or to is None
        out[key] = dict(step0=r['step0'], arm=r['arm'], stream=r['stream'], block=r['block'], eps=r['eps'],
                        jump_D=dD[0], jump_C=dC, dD={t: dD[t] for t in TAUS if t in dD},
                        ratio={t: dD[t] / dD[0] for t in TAUS if t in dD and dD[0] != 0},
                        t_arm=ta, t_ord=to, t_arm_interp=tai, t_ord_interp=toi, censored=cens,
                        shift=None if cens else to - ta, shift_interp=None if cens else toi - tai)
    # aliased arms (secondary == control block) share the control arm's numbers
    for s, a in br.get('arms', {}).items():
        for arm, src in a.get('alias', {}).items():
            for key in [k for k in list(out) if k.startswith(f'{s}_{src}_')]:
                out[key.replace(f'_{src}_', f'_{arm}_')] = dict(out[key], arm=arm, alias_of=src)
    return out


def table(s4):
    """Median and range over streams per (checkpoint, arm)."""
    groups = {}
    for v in s4.values():
        groups.setdefault((v['step0'], v['arm']), []).append(v)
    out = {}
    for (s, arm), vs in sorted(groups.items()):
        def mr(xs):
            xs = [x for x in xs if x is not None]
            return dict(median=float(np.median(xs)), min=float(min(xs)), max=float(max(xs)), n=len(xs)) if xs else None
        out[f'{s}_{arm}'] = dict(step0=s, arm=arm, block=vs[0]['block'], n=len(vs),
                                 jump_D=mr([v['jump_D'] for v in vs]), jump_C=mr([v['jump_C'] for v in vs]),
                                 ratio={t: mr([v['ratio'].get(t) for v in vs]) for t in TAUS},
                                 dD={t: mr([v['dD'].get(t) for v in vs]) for t in TAUS},
                                 shift=mr([v['shift'] for v in vs]), shift_interp=mr([v['shift_interp'] for v in vs]),
                                 censored=sum(v['censored'] for v in vs),
                                 t_ord=mr([v['t_ord'] for v in vs]), t_arm=mr([v['t_arm'] for v in vs]))
    return out


def main():
    out = {}
    for seed in (0, 1, 2):
        f = {k: RES / f'{k}_s{seed}.json' for k in ('regen', 'nomination', 'pulse', 'branch')}
        if not f['regen'].exists():
            continue
        rg = json.load(open(f['regen']))
        cmp = Tr.compare(rg['log'], seed)  # recomputed with the seed's own Bayes reference (audit item 1)
        rec = dict(gate=Tr.gate(cmp), compare=cmp, gate_published=rg.get('gate'), compare_published=rg['compare'])
        if f['nomination'].exists():
            nom = json.load(open(f['nomination']))
            rec.update(d_star=nom['d_star'], branch_points=nom['branch_points'],
                       nominations={s: dict(primary=nom['per_ckpt'][str(s)]['nomination'],
                                            secondary=nom['per_ckpt'][str(s)]['nomination_perp'],
                                            C=nom['per_ckpt'][str(s)]['C'], D=nom['per_ckpt'][str(s)]['D'])
                                    for s in nom['branch_points']})
            if f['pulse'].exists():
                rec['step3'] = step3(nom, json.load(open(f['pulse'])))
                rec['step3_counts'] = counts(list(rec['step3'].values()))
        if f['branch'].exists():
            s4 = step4(json.load(open(f['branch'])))
            rec['step4'], rec['step4_table'] = s4, table(s4)
        out[seed] = rec
    dest = HERE.parent / 'followup' / 'results' / 'stage0' / 'summary.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, 'w') as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f'wrote {dest} for seeds {list(out)}')


if __name__ == '__main__':
    main()
