"""Summaries for the follow-up's sequence runs (PLAN.md sections 1-2), from saved run files only.

    python -m studies.induction_dynamics.followup.analyze power     # pilot_2a: null spread, power, resolution
    python -m studies.induction_dynamics.followup.analyze seeds     # seeds 3-7: gates, nominations, step-3 rules
    python -m studies.induction_dynamics.followup.analyze rerun     # rerun_2a: paired shifts, jumps, growth, decision

Outputs go to followup/results/stage2a/*.json. Conventions:
  crossing   first logged update with held-out D >= D*; "exact" when the previous logged update is t - 1 (inside a
             dense window), otherwise flagged; interpolated linearly between the straddling logged updates.
  shift      t*_ordinary - t*_arm on the same (seed, checkpoint, stream): positive = the pulsed arm crosses earlier.
  grid       the same quantities from the 50-update grid only (the first round's analysis), beside the per-update.
  jump       Delta D(0) = D_arm(step0) - D_ordinary(step0), logged right after the pulse, before any update.
  growth     Delta D(tau) / Delta D(0) at tau = 1..50 (dense) and 200, 500, 1000 (grid).
  seed level per seed and arm, the mean over its checkpoints x streams; across seeds, mean, range and a two-sided
             90% t-interval; the decision rule of PLAN.md section 2 with delta_min = 10 updates.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
OUT = HERE / 'results' / 'stage2a'
D_STAR = 1.2575999
DELTA_MIN = 10.0
TAUS_GRID = (200, 500, 1000)


def proto_runs(name, res=None):
    """Run files of a protocol: from `res`, else from the first of FOLLOWUP_RESULTS, worker/results and
    worker-mech/results that holds it."""
    from studies.induction_dynamics.followup import seqrun as S
    roots = [Path(res)] if res else [S.RES, HERE / 'worker' / 'results', HERE / 'worker-mech' / 'results']
    for root in roots:
        d = root / 'protocols' / name / 'runs'
        if d.exists():
            return {p.stem: json.load(open(p)) for p in sorted(d.glob('*.json'))}
    return {}


def crossing(steps, D, ds=D_STAR):
    """(t, t_interp, exact) for the first logged step with D >= ds; (None, None, None) if never (censored)."""
    for i, (s, d) in enumerate(zip(steps, D)):
        if d >= ds:
            if i == 0:
                return s, float(s), True
            s0, d0 = steps[i - 1], D[i - 1]
            return s, s0 + (ds - d0) / (d - d0) * (s - s0), s0 == s - 1
    return None, None, None


def grid(log, every=50):
    keep = [i for i, s in enumerate(log['step']) if s % every == 0]
    return [log['step'][i] for i in keep], [log['D'][i] for i in keep]


def bank_log(log, bank):
    """The (step, C, D) series of one probe bank: the held-out bank by default, or an extra bank (stage 3)."""
    if bank in (None, 'held'):
        return dict(step=log['step'], C=log['C'], D=log['D'])
    return dict(step=log[f'{bank}_step'], C=log[f'{bank}_C'], D=log[f'{bank}_D'])


def pairs(runs, bank=None):
    """Paired records (arm vs ordinary on the same seed, checkpoint, optimizer, stream), on one probe bank."""
    idx = {(r['run_spec']['seed'], r['run_spec']['step0'], r['run_spec']['optimizer'], r['run_spec']['stream'],
            r['run_spec']['arm']): r for r in runs.values()}
    out = []
    for (seed, s0, opt, j, arm), r in sorted(idx.items()):
        if arm == 'ordinary':
            continue
        o = idx.get((seed, s0, opt, j, 'ordinary'))
        if o is None:
            out.append(dict(seed=seed, step0=s0, optimizer=opt, stream=j, arm=arm, missing_ordinary=True))
            continue
        la, lo = bank_log(r['log'], bank), bank_log(o['log'], bank)
        # each run refines its own first crossing, so the two logs share every scheduled step but not the refined
        # ones: crossings come from each run's own log, differences in D from the shared steps
        da, do = dict(zip(la['step'], la['D'])), dict(zip(lo['step'], lo['D']))
        st = sorted(set(da) & set(do))
        ta, tai, ea = crossing(la['step'], la['D'])
        to, toi, eo = crossing(lo['step'], lo['D'])
        cens = ta is None or to is None
        ga, gai, _ = crossing(*grid(la))
        go, goi, _ = crossing(*grid(lo))
        dD = {t: da[t] - do[t] for t in st}
        j0 = dD[s0]
        # the shift a pure translation along the ordinary curve would give: jump / ordinary dD/dt at the branch
        s1 = next((t for t in st if t >= s0 + 10), None)
        slope = (do[s1] - do[s0]) / (s1 - s0) if s1 is not None else None
        trans = j0 / slope if slope else None
        growth = {t: dD[s0 + t] / j0 for t in list(range(1, 51)) + list(TAUS_GRID) if s0 + t in dD and j0 != 0}
        out.append(dict(seed=seed, step0=s0, optimizer=opt, stream=j, arm=arm, bank=bank or 'held',
                        block=r['run_spec']['recipe']['block'],
                        eps=r['run_spec']['eps'], pre_D=r['pre']['D'] if bank in (None, 'held') else None, jump_D=j0,
                        jump_C=la['C'][0] - lo['C'][0], dD={t: dD[s0 + t] for t in (1, 10, 50) + TAUS_GRID
                                                             if s0 + t in dD},
                        growth=growth, translation_shift=trans, t_arm=ta, t_ord=to, t_arm_interp=tai, t_ord_interp=toi,
                        exact=bool(ea and eo) if not cens else None, censored=cens,
                        shift=None if cens else to - ta, shift_interp=None if cens else toi - tai,
                        grid_shift=None if ga is None or go is None else go - ga,
                        grid_shift_interp=None if ga is None or go is None else goi - gai))
    return out


def tint(xs, level=0.90):
    xs = np.asarray(xs, float)
    n = len(xs)
    m = float(xs.mean())
    if n < 2:
        return dict(mean=m, n=n, lo=None, hi=None, sd=None)
    sd = float(xs.std(ddof=1))
    h = stats.t.ppf(0.5 + level / 2, n - 1) * sd / math.sqrt(n)
    return dict(mean=m, n=n, lo=m - h, hi=m + h, sd=sd, min=float(xs.min()), max=float(xs.max()))


def decide(seed_means, dmin=DELTA_MIN):
    """PLAN.md section 2's decision rule on per-seed mean shifts (positive = earlier)."""
    ci = tint(seed_means)
    if ci['lo'] is None:
        return dict(ci, verdict='inconclusive (one seed)', seed_means=list(map(float, seed_means)))
    if ci['mean'] >= dmin and ci['lo'] > 0:
        v = 'meaningful acceleration'
    elif ci['mean'] <= -dmin and ci['hi'] < 0:
        v = 'meaningful delay'
    elif all(-dmin < m < dmin for m in seed_means) and -dmin < ci['lo'] and ci['hi'] < dmin:
        v = 'no meaningful timing change'
    else:
        v = 'inconclusive'
    return dict(ci, verdict=v, seed_means=list(map(float, seed_means)))


def seed_level(ps, arm, key='shift_interp'):
    """Per-seed mean of `key` over that seed's uncensored pairs for `arm`, and the decision across seeds.
    Censored pairs (either run never crosses D* by the horizon) are left out of the mean and counted. Pairs whose
    crossing falls outside a dense window (exact = False) stay in, with the crossing interpolated between the
    straddling logged updates (up to 50 apart), and are counted as flagged. A seed with every pair censored has no
    mean and is counted; the decision uses the seeds that have one."""
    by = {}
    for p in ps:
        if p['arm'] == arm and not p.get('missing_ordinary'):
            by.setdefault(p['seed'], []).append(p)
    means, per = [], {}
    for seed, xs in sorted(by.items()):
        vals = [x[key] for x in xs if x[key] is not None]
        per[seed] = dict(n_pairs=len(xs), n_censored=sum(x['censored'] for x in xs),
                         n_flagged=sum(x['exact'] is False for x in xs),
                         mean=float(np.mean(vals)) if vals else None, values=vals)
        if vals:
            means.append(float(np.mean(vals)))
    return dict(per_seed=per, decision=decide(means) if means else None)


# ---------------------------------------------------------------------------------------------- power (pilot)
def power(n_draws=10_000, rng_seed=0):
    ps = pairs(proto_runs('pilot_2a'))
    sham = [p for p in ps if p['arm'] == 'sham']
    by = {}
    for p in sham:
        if p['shift_interp'] is not None:
            by.setdefault(p['seed'], []).append(p['shift_interp'])
    allv = np.concatenate([np.array(v) for v in by.values()])
    centre = float(allv.mean())
    rng = np.random.default_rng(rng_seed)
    res = {}
    for label, delta in (('true_shift_0', 0.0), ('true_shift_delta_min', DELTA_MIN)):
        verdicts = {}
        for _ in range(n_draws):
            means = [float(np.mean(rng.choice(np.array(v) - centre, len(v)) + delta)) for v in by.values()]
            vd = decide(means)['verdict']
            verdicts[vd] = verdicts.get(vd, 0) + 1
        res[label] = {k: v / n_draws for k, v in sorted(verdicts.items())}
    # smallest shift detected as 'meaningful acceleration'-or-better with probability 0.8 is not defined when the rule
    # needs mean >= delta_min; report instead the detection probability of a positive interval (lo > 0) by shift size
    detect = {}
    for delta in (2, 5, 10, 15, 20):
        hit = 0
        for _ in range(2000):
            means = [float(np.mean(rng.choice(np.array(v) - centre, len(v)) + delta)) for v in by.values()]
            ci = tint(means)
            hit += ci['lo'] is not None and ci['lo'] > 0
        detect[delta] = hit / 2000
    # probability that the rule says 'meaningful acceleration' as the true shift passes delta_min (a mean >= delta_min
    # is required, so at exactly delta_min it is about one half whatever the noise), and the smallest shift on a
    # 0.25-update grid where it reaches 0.8 (PLAN.md section 2)
    accel = {}
    for delta in np.arange(9.0, 12.01, 0.25):
        hit = 0
        for _ in range(2000):
            means = [float(np.mean(rng.choice(np.array(v) - centre, len(v)) + delta)) for v in by.values()]
            hit += decide(means)['verdict'] == 'meaningful acceleration'
        accel[float(delta)] = hit / 2000
    smallest80 = min((d for d, p in accel.items() if p >= 0.8), default=None)
    ords = [r for r in proto_runs('pilot_2a').values() if r['run_spec']['arm'] == 'ordinary']
    reso = []
    for r in ords:
        t, ti, ex = crossing(r['log']['step'], r['log']['D'])
        g, gi, _ = crossing(*grid(r['log']))
        reso.append(dict(seed=r['run_spec']['seed'], step0=r['run_spec']['step0'], stream=r['run_spec']['stream'],
                         t=t, t_interp=ti, exact=ex, grid_t=g, grid_interp=gi,
                         grid_interp_error=None if gi is None else gi - ti))
    errs = [abs(x['grid_interp_error']) for x in reso if x['grid_interp_error'] is not None]
    out = dict(n_sham_pairs=len(sham), n_censored=sum(p['censored'] for p in sham),
               n_not_exact=sum(p['exact'] is False for p in sham),
               sham_shift_interp=tint(allv), sham_shift_by_seed={s: tint(v) for s, v in by.items()},
               sham_jump_D=tint([p['jump_D'] for p in sham]), sham_jump_C=tint([p['jump_C'] for p in sham]),
               centre_subtracted=centre, decision_probabilities=res, p_interval_above_0_by_shift=detect,
               p_meaningful_acceleration_by_shift=accel, smallest_shift_power_08=smallest80,
               resolution=dict(runs=reso, max_abs_grid_interp_error=max(errs) if errs else None,
                               median_abs_grid_interp_error=float(np.median(errs)) if errs else None),
               pairs=sham)
    return out


# ---------------------------------------------------------------------------------------------- rerun
def vs_saved(runs):
    """Seeds 0-2: each rerun against the first round's saved 50-update log of the same (checkpoint, arm, stream)."""
    out = []
    saved = {s: json.load(open(STUDY / 'seq' / 'results' / f'branch_s{s}.json'))['runs'] for s in (0, 1, 2)}
    for r in runs.values():
        rs = r['run_spec']
        if rs['seed'] not in saved:
            continue
        o = saved[rs['seed']].get(f"{rs['step0']}_{rs['arm']}_stream{rs['stream']}")
        if o is None:
            continue
        mine = dict(zip(r['log']['step'], r['log']['D']))
        diffs = [abs(mine[s] - d) for s, d in zip(o['log']['step'], o['log']['D']) if s in mine]
        g_new, gi_new, _ = crossing(*grid(r['log']))
        g_old, gi_old, _ = crossing(o['log']['step'], o['log']['D'])
        out.append(dict(seed=rs['seed'], step0=rs['step0'], arm=rs['arm'], stream=rs['stream'],
                        max_abs_D_diff=max(diffs), D_diff_at_step0=abs(mine[rs['step0']] - o['log']['D'][0]),
                        grid_t_new=g_new, grid_t_saved=g_old, grid_interp_new=gi_new, grid_interp_saved=gi_old,
                        grid_interp_diff=None if gi_new is None or gi_old is None else gi_new - gi_old))
    return out


def rerun():
    runs = proto_runs('rerun_2a')
    ps = pairs(runs)
    groups = {'seeds 0-2': (0, 1, 2), 'seeds 3-7': (3, 4, 5, 6, 7)}
    out = dict(n_runs=len(runs), pairs=ps, groups={})
    for g, seeds in groups.items():
        gp = [p for p in ps if p['seed'] in seeds]
        if not gp:
            continue
        arms = sorted({p['arm'] for p in gp})
        rec = {}
        for arm in arms:
            ap = [p for p in gp if p['arm'] == arm]
            rec[arm] = dict(n_pairs=len(ap), n_censored=sum(p['censored'] for p in ap),
                            n_not_exact=sum(p['exact'] is False for p in ap),
                            shift=seed_level(gp, arm, 'shift'), shift_interp=seed_level(gp, arm, 'shift_interp'),
                            grid_shift=seed_level(gp, arm, 'grid_shift'),
                            grid_shift_zero=f"{sum(p['grid_shift'] == 0 for p in ap)}/{len(ap)}",
                            jump_D=tint([p['jump_D'] for p in ap]),
                            growth={t: tint([p['growth'][t] for p in ap if t in p['growth']])
                                    for t in (1, 10, 50) + TAUS_GRID})
        out['groups'][g] = rec
    out['vs_saved'] = vs_saved(runs)
    return out


# ---------------------------------------------------------------------------------------------- new seeds
def seeds():
    from studies.induction_dynamics.followup import seqrun as S
    from studies.induction_dynamics.seq import summarize as Su
    out = {}
    for s in S.NEW:
        p = S.INPUTS / 'regen' / f'regen_s{s}.json'
        if not p.exists():
            out[s] = dict(status='no regeneration record')
            continue
        rg = json.load(open(p))
        rec = dict(gate=rg['gate'], t90=rg['compare']['t90_regen'], bayes_acc=rg['compare']['bayes_ref']['acc'],
                   t50=S.t50(s), device=rg.get('device'), threads=rg.get('threads'))
        nf = S.nom_file(s)
        if nf.exists():
            nom = json.load(open(nf))
            rec['branch_rule'], rec['branch_points'] = nom['branch_rule'], nom['branch_points']
            rec['nominations'] = {k: dict(registered=v['nomination']['nominated'], control=v['nomination']['control'],
                                          secondary=v['nomination_perp']['nominated'],
                                          all_blocks=v['nomination_all_blocks']['nominated'], D=v['D'], C=v['C'])
                                  for k, v in nom['per_ckpt'].items() if 'nomination' in v}
            pf = S.INPUTS / 'step3' / f'pulse_s{s}.json'
            if pf.exists():
                s3 = Su.step3(nom, json.load(open(pf)))
                cases = {}
                for k, r in s3.items():
                    allb = nom['per_ckpt'][k]['nomination_all_blocks']['nominated']
                    prod = nom['per_ckpt'][k]['products']
                    maxP = max(prod, key=lambda b: prod[b]['P'])  # baseline: largest raw P_b over all 31 blocks
                    w = r.get('top_equal_norm_all')
                    cases[k] = dict(valid=r['valid'], all_block_nominee=allb, heldout_winner_31=w,
                                    all_block_correct=None if not r['valid'] else allb == w,
                                    baseline_root_correct=None if not r['valid'] else w == 'C',
                                    baseline_maxP31=maxP, baseline_maxP31_correct=None if not r['valid'] else maxP == w,
                                    registered_correct_11=r['nominee_top_equal_norm'],
                                    sign_agree=r['sign_agree'], spearman_all=r['spearman_all'])
                rec['step3'] = cases
                rec['step3_counts'] = Su.counts(list(s3.values()))
        out[s] = rec
    tested = [r for r in out.values() if 'step3' in r]
    cs = [c for r in tested for c in r['step3'].values() if c['valid']]
    k = sum(bool(c['all_block_correct']) for c in cs)
    k_root = sum(bool(c['baseline_root_correct']) for c in cs)
    k_maxP = sum(bool(c['baseline_maxP31_correct']) for c in cs)
    n = len(cs)
    # PLAN.md section 1 amendment: supported if k >= 0.8 n and k exceeds both baselines; chance is 1/31 per case
    verdict = None if n == 0 else ('supported' if k >= 0.8 * n and k > max(k_root, k_maxP) else 'not supported')
    tally = dict(all_block=f'{k}/{n}', baseline_root=f'{k_root}/{n}', baseline_maxP31=f'{k_maxP}/{n}',
                 chance_per_case=1 / 31, all_block_verdict=verdict,
        all_block_cases=f"{sum(bool(c['all_block_correct']) for r in tested for c in r['step3'].values())}/"
                        f"{sum(c['valid'] for r in tested for c in r['step3'].values())}",
        all_block_seeds_all_correct=f"{sum(all(c['all_block_correct'] for c in r['step3'].values()) for r in tested)}"
                                    f"/{len(tested)}",
        registered_cases=f"{sum(bool(c['registered_correct_11']) for r in tested for c in r['step3'].values())}/"
                         f"{sum(c['valid'] for r in tested for c in r['step3'].values())}")
    return dict(seeds=out, tally=tally)


# ---------------------------------------------------------------------------------------------- stage 3
EXPLANATIONS = {  # PLAN.md section 3: which arm and bank answer which explanation (verdicts: mech(), amendment 3)
    'optimizer': [('nominated', 'held')],
    'source position and fillers': [('nominated', 'pos1_held'), ('nominated', 'fresh')],
    'added supervision (new condition)': [('sustained', 'held')],
    'dose (new condition)': [('dose4', 'held')],
    'controls': [('sham', 'held'), ('control', 'held'), ('gain', 'held'), ('all_blocks', 'held')],
}


def mech():
    """Stage 3 summaries: for each optimizer, checkpoint type (plateau, rise), seed group, arm and bank, the paired
    shifts against the same optimizer's ordinary arm, the jump and later growth, and the decision rule. delta_min is 10
    updates under Adam; under SGD it is scaled by the ratio of the median ordinary time from branch to D* (SGD over
    Adam) at that checkpoint type, from ordinary runs only."""
    from studies.induction_dynamics.followup import seqrun as S
    ckind = {}
    for seed in S.OLD + S.NEW:
        pts = S.checkpoints('mech_adam', seed, S.nom_record(seed))
        for kind, st in zip(('plateau', 'rise'), pts):
            ckind[(seed, st)] = kind
    allp, delays = [], {}
    for proto in ('mech_adam', 'mech_sgd'):
        runs = proto_runs(proto)
        if not runs:
            continue
        for r in runs.values():
            rs = r['run_spec']
            if rs['arm'] == 'ordinary':
                t, ti, _ = crossing(r['log']['step'], r['log']['D'])
                if ti is not None:
                    delays.setdefault((rs['optimizer'], ckind[(rs['seed'], rs['step0'])]), []).append(ti - rs['step0'])
        for bank in ('held', 'fresh', 'pos1_held') if proto == 'mech_adam' else ('held',):
            for p in pairs(runs, None if bank == 'held' else bank):
                p['kind'] = ckind[(p['seed'], p['step0'])]
                p['group'] = 'seeds 0-2' if p['seed'] in S.OLD else 'seeds 3-7'
                allp.append(p)
    dmin = {}
    for kind in ('plateau', 'rise'):
        a, g = delays.get(('adam', kind)), delays.get(('sgd', kind))
        dmin[('adam', kind)] = DELTA_MIN
        if a and g:
            dmin[('sgd', kind)] = DELTA_MIN * float(np.median(g)) / float(np.median(a))
    for p in list(allp):
        allp.append(dict(p, group='all seeds'))  # the primary cell pools all 8 model seeds (PLAN.md amendment 3)
    table, rows = [], []
    keys = sorted({(p['optimizer'], p['kind'], p['group'], p['arm'], p['bank']) for p in allp})
    cell = {}
    for opt, kind, grp, arm, bank in keys:
        ps = [p for p in allp if (p['optimizer'], p['kind'], p['group'], p['arm'], p['bank']) == (opt, kind, grp, arm, bank)]
        sl = seed_level(ps, arm, 'shift_interp')
        d = dmin.get((opt, kind), DELTA_MIN)
        means = [v['mean'] for v in sl['per_seed'].values() if v['mean'] is not None]
        dec = decide(means, d) if means else None
        tr = [p['translation_shift'] for p in ps if p['translation_shift'] is not None]
        rec = dict(optimizer=opt, checkpoint=kind, group=grp, arm=arm, bank=bank, delta_min=d, n_pairs=len(ps),
                   n_censored=sum(p['censored'] for p in ps), decision=dec, per_seed=sl['per_seed'],
                   jump_D=tint([p['jump_D'] for p in ps]), translation_shift=tint(tr) if tr else None,
                   growth={t: tint([p['growth'][t] for p in ps if t in p['growth']]) for t in (50, 200, 500, 1000)})
        table.append(rec)
        cell[(opt, kind, grp, arm, bank)] = rec
        if dec and bank in ('held', 'pos1_held') and arm in ('nominated', 'sham', 'control', 'dose4', 'sustained', 'gain'):
            rows.append(dict(label=f'{opt} {kind} {grp} {arm}' + ('' if bank == 'held' else f' [{bank}]'),
                             optimizer=opt, checkpoint=kind, group=grp, seed_means=dec['seed_means'],
                             mean=dec['mean'], lo=dec['lo'], hi=dec['hi']))
    # arm minus sham, paired on (seed, checkpoint, stream), per seed mean, decision (held-out bank)
    minus_sham = {}
    for opt, kind, grp, arm, bank in keys:
        if bank != 'held' or arm in ('sham',):
            continue
        sh = {(p['seed'], p['step0'], p['stream']): p for p in allp if (p['optimizer'], p['kind'], p['group'], p['arm'],
                                                                       p['bank']) == (opt, kind, grp, 'sham', 'held')}
        by = {}
        for p in allp:
            if (p['optimizer'], p['kind'], p['group'], p['arm'], p['bank']) != (opt, kind, grp, arm, 'held'):
                continue
            q = sh.get((p['seed'], p['step0'], p['stream']))
            if q and p['shift_interp'] is not None and q['shift_interp'] is not None:
                by.setdefault(p['seed'], []).append(p['shift_interp'] - q['shift_interp'])
        if by:
            minus_sham[(opt, kind, grp, arm)] = decide([float(np.mean(v)) for v in by.values()],
                                                       dmin.get((opt, kind), DELTA_MIN))

    def verdict(opt, kind, arm):
        """PLAN.md amendment 3, on the primary cell (all seeds, held-out bank)."""
        c = cell.get((opt, kind, 'all seeds', arm, 'held'))
        if c is None or c['decision'] is None:
            return dict(verdict='not run')
        v = c['decision']['verdict']
        sham = cell.get((opt, kind, 'all seeds', 'sham', 'held'))
        ctrl = cell.get((opt, kind, 'all seeds', 'control', 'held'))
        null = lambda x: x is not None and x['decision'] is not None and x['decision']['verdict'] == \
            'no meaningful timing change'
        ms = minus_sham.get((opt, kind, 'all seeds', arm))
        if (v == 'meaningful acceleration' and null(sham) and null(ctrl)) or \
                (ms is not None and ms['verdict'] == 'meaningful acceleration'):
            out = 'supported'
        elif v == 'no meaningful timing change':
            out = 'against'
        else:
            out = 'inconclusive'
        return dict(verdict=out, arm_decision=v, sham=sham and sham['decision']['verdict'],
                    control=ctrl and ctrl['decision']['verdict'], arm_minus_sham=ms and ms['verdict'],
                    mean=c['decision']['mean'], lo=c['decision']['lo'], hi=c['decision']['hi'],
                    translation_shift=c['translation_shift'])

    expl = {}
    for kind in ('plateau', 'rise'):
        expl[f'optimizer ({kind})'] = dict(sgd=verdict('sgd', kind, 'nominated'), adam=verdict('adam', kind, 'nominated'))
        expl[f'dose, new condition ({kind})'] = verdict('adam', kind, 'dose4')
        expl[f'added supervision, new condition ({kind})'] = verdict('adam', kind, 'sustained')
        held = cell.get(('adam', kind, 'all seeds', 'nominated', 'held'))
        pos = {b: cell.get(('adam', kind, 'all seeds', 'nominated', b)) for b in ('fresh', 'pos1_held')}
        hv = held['decision']['verdict'] if held and held['decision'] else None
        pv = {b: (c['decision']['verdict'] if c and c['decision'] else None) for b, c in pos.items()}
        sup = hv == 'no meaningful timing change' and 'meaningful acceleration' in pv.values()
        expl[f'source position and fillers, robustness ({kind})'] = dict(
            verdict='not run' if hv is None else 'supported' if sup else 'against', held=hv, **pv)
    return dict(pos1=pos1(ckind), delta_min={f'{k[0]} {k[1]}': v for k, v in dmin.items()},
                ordinary_delay={f'{k[0]} {k[1]}': tint(v) for k, v in delays.items()},
                table=table, explanations=expl, minus_sham={' '.join(k): v for k, v in minus_sham.items()},
                figure_rows=rows, pairs=[p for p in allp if p['group'] != 'all seeds'])


def pos1(ckind):
    """Descriptive: at each stage-3 checkpoint, the block the frozen all-block rule (max P_b/||grad_b C|| over 31
    blocks) and the largest-P_b rule pick on the position-1 selection bank, and the rank by s_b of the m* = 3
    registered nominee there (seqrun nominate_pos1)."""
    from studies.induction_dynamics.followup import seqrun as S
    out = []
    for root in (S.RES, HERE / 'worker-mech' / 'results'):
        fs = sorted((root / 'pos1').glob('nomination_pos1_s*.json'))
        if fs:
            break
    for f in fs:
        d = json.load(open(f))
        for st, c in d['per_ckpt'].items():
            pr = c['products']
            out.append(dict(seed=d['seed'], step=int(st), kind=ckind[(d['seed'], int(st))], C=c['C'], D=c['D'],
                            all_blocks=c['all_blocks']['nominated'], max_P=max(pr, key=lambda k: pr[k]['P']),
                            registered_m3=c['registered_m3'], registered_m3_rank_s=c['registered_m3_rank_s']))
    return out


# ---------------------------------------------------------------------------------------------- SGD LR pilot
def sgd_lr(tol=0.05):
    """PLAN.md section 3a: the largest LR stable and learning in all three seeds, else the largest stable one."""
    per = {}
    for r in proto_runs('sgd_pilot').values():
        rs, lg = r['run_spec'], r['log']
        assert lg['diag_step'][0] == rs['step0'], 'the diagnostic loss must be logged at the branch'
        loss = lg['diag_loss']
        stable = all(math.isfinite(x) for x in loss) and max(loss[1:]) <= loss[0] + tol
        t, ti, _ = crossing(lg['step'], lg['D'])
        per.setdefault(rs['lr'], {})[rs['seed']] = dict(stable=stable, learns=t is not None, t_cross=t,
                                                        delay=None if t is None else t - rs['step0'],
                                                        loss0=loss[0], max_loss_after=max(loss[1:]),
                                                        final_D=lg['D'][-1], final_C=lg['C'][-1])
    lrs = sorted(per)
    full = [lr for lr in lrs if len(per[lr]) == 3]
    ok = [lr for lr in full if all(v['stable'] and v['learns'] for v in per[lr].values())]
    st = [lr for lr in full if all(v['stable'] for v in per[lr].values())]
    choice = max(ok) if ok else (max(st) if st else None)
    why = ('largest LR stable and learning in all three seeds' if ok else
           'no LR learns in all three seeds: largest stable LR' if st else 'no stable LR: SGD dropped')
    return dict(per_lr=per, chosen_lr=choice, why=why, tol=tol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('power', 'seeds', 'rerun', 'sgd_lr', 'mech'))
    a = ap.parse_args()
    res = dict(power=power, seeds=seeds, rerun=rerun, sgd_lr=sgd_lr, mech=mech)[a.what]()
    out = OUT.parent / 'stage3' if a.what == 'mech' else OUT
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f'{a.what}.json', 'w') as f:
        json.dump(res, f, indent=1, default=float)
    brief = {k: v for k, v in res.items() if k not in ('pairs', 'resolution', 'vs_saved', 'table', 'figure_rows')}
    print(json.dumps(brief, indent=1, default=float)[:6000])


if __name__ == '__main__':
    main()
